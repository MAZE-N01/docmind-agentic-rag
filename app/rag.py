"""DocMind agentic RAG.

Router: small talk -> language/rewrite requests on the previous answer -> whole-document questions ->
hybrid retrieval (dense + BM25, RRF) + cross-encoder rerank -> grounded numbered-citation answer that says
"I don't know" when the passages lack it -> one multi-query retry.
If the documents can't answer, optionally give a clearly-labelled general-knowledge answer.
"""
import contextvars
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import chromadb
from openai import OpenAI, RateLimitError
from rank_bm25 import BM25Okapi

from . import config, embed
from .utils import (answer_lang, collection_name, clean_question, extract_json, has_arabic, is_broad,  # noqa: F401
                    is_idk, parse_retry_after, is_quiz_request, is_summary_request, quiz_count, topic_query, has_refine_cue, is_answer_request, is_lang_only, is_library_question, is_rewrite, is_smalltalk, needs_followup, refers_back, rrf, sample_evenly,
                    strip_latex, tokenize, wants_detail)

IDK = "I don't know based on the documents."
IDK_AR = "لا أعرف بناءً على المستندات."

ANSWER_PROMPT = (
    "You answer questions using ONLY the provided context passages. "
    "State only facts that appear in the passages: do not add details from memory, and never claim "
    "something is absent or not used unless a passage says so. "
    "Cite using passage numbers in square brackets, like [1] or [2], never file names in the citation "
    "(you may name a document inside a sentence when comparing documents). "
    "Be concise. Write in plain text only: no LaTeX, no math markup, no backslashes. "
    "Write formulas in simple text, e.g. FFN(x) = max(0, x*W1 + b1)*W2 + b2, and put every exponent that "
    "contains an operator in parentheses, e.g. 10000^(2i/d_model). "
    f"If the context does not contain the answer, reply exactly: {IDK}"
)
BROAD_NOTE = (
    " The passages are excerpts sampled from across the document(s). Give a clear overview "
    "of the main ideas (4-6 sentences) and, if asked, why they matter. "
    "If there are several documents, cover each one briefly."
)
DETAIL_NOTE = (
    " The user wants a detailed, thorough answer: cover all relevant points in several short "
    "paragraphs (still using only the passages)."
)
SUMMARY_NOTE = (
    " The user wants a summary of a specific topic: explain in your own words what the passages say about it "
    "(key ideas, how it works, formulas if present) in 3-6 sentences, instead of only saying where it is mentioned."
)
QUIZ_PROMPT = (
    "You write study quiz questions using ONLY the provided passages. Write exactly {n} distinct, specific "
    "questions that the passages can answer, mixing easy and harder ones and covering different parts. "
    "Output ONLY a numbered list, one question per line like '1. ...'. No answers, no hints, no title, no "
    "introduction, no closing remarks. Plain text only: no LaTeX, no math markup."
)
AR_STYLE = (
    " IMPORTANT: write the whole answer in clear, correct Modern Standard Arabic with simple sentences "
    "and proofread the spelling. Keep technical terms in English (e.g. Transformer, self-attention, BLEU) "
    "instead of transliterating them. Keep formulas and [numbers] as they are."
)
GUESS_NOTE = {
    "en": "⚠️ Not 100% sure: this isn't from your documents, it's general knowledge.",
    "ar": "⚠️ غير متأكد 100%: هذه المعلومة ليست في مستنداتك، إنها معرفة عامة.",
}


# ---------------------------------------------------------------- infrastructure
_LOCK = threading.Lock()
_ABOUT_DOCS = re.compile(r"\b(?:pdfs?|files?|documents?|docs)\b|ملف|ملفات|مستند", re.I)


@lru_cache(maxsize=1)
def _make_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    # one collection per embedding model; vectors are computed by app/embed.py, not by Chroma
    return client.get_or_create_collection(collection_name(config.EMBED_MODEL), embedding_function=None,
                                           metadata={"hnsw:space": "cosine"})


def get_collection():
    """Open the Chroma collection once (thread-safe). Vectors come from app/embed.py, which the UI warms up in the background."""
    with _LOCK:
        return _make_collection()


@lru_cache(maxsize=1)
def _client():
    return OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY or "none")


# per-question timing log (shown under "Agent trace" in the UI). A ContextVar so parallel sessions never mix.
_TIMINGS: contextvars.ContextVar = contextvars.ContextVar("docmind_timings", default=None)


def _note(step: str, seconds: float, **info) -> None:
    log = _TIMINGS.get()
    if log is not None:
        log.append({"step": step, "s": round(seconds, 2), **info})


def llm(system: str, user: str, temperature: float = 0.0, model: str | None = None) -> str:
    model = model or config.LLM_MODEL
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
    # A rate-limited stronger model should fail FAST so we can fall back to LLM_MODEL, instead of the SDK
    # silently sleeping and retrying (that was the hidden multi-second wait).
    fast_fail = config.MODEL_FALLBACK and model != config.LLM_MODEL
    client = _client().with_options(max_retries=0) if fast_fail else _client()
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                extra_body=extra,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            break
        except RateLimitError as e:
            _note("llm_rate_limited", time.perf_counter() - t0, model=model)
            if fast_fail:  # e.g. daily token limit of the big model: use the small one instead
                print(f"[rate limit] {model} is rate-limited, falling back to {config.LLM_MODEL}")
                return llm(system, user, temperature, model=config.LLM_MODEL)
            wait = parse_retry_after(str(e))
            if attempt < 2 and wait is not None and wait <= config.RATE_LIMIT_MAX_WAIT:
                time.sleep(wait + 0.3)  # per-minute token limits clear in seconds: wait instead of failing
                continue
            raise  # long wait (daily limit) or unknown: let the caller show a clear message
    _note("llm", time.perf_counter() - t0, model=model)
    return (resp.choices[0].message.content or "").strip()


# ---------------------------------------------------------------- retrieval
def _all_chunks(source: str | None = None) -> list[dict]:
    """All chunks (optionally of one file), cached until the index changes. Treat the result as read-only."""
    return _all_chunks_cached(source, get_collection().count(), _VERSION[0])


@lru_cache(maxsize=16)
def _all_chunks_cached(source: str | None, count: int, version: int) -> list[dict]:
    where = {"source": source} if source else None
    res = get_collection().get(where=where, include=["documents", "metadatas"])
    items = [
        {"id": i, "text": t, "source": m["source"], "page": m["page"]}
        for i, t, m in zip(res["ids"], res["documents"], res["metadatas"])
    ]
    items.sort(key=lambda c: (c["source"], c["page"], int(c["id"].rsplit("-", 1)[1])))
    return items


_VERSION = [0]


def bump_index() -> None:
    """Call after the index changes so the keyword index is rebuilt."""
    _VERSION[0] += 1


@lru_cache(maxsize=4)
def _arabic_docs(count: int, version: int) -> bool:
    return any(has_arabic(t) for t in get_collection().get(include=["documents"])["documents"])


def has_arabic_docs() -> bool:
    """True if any indexed chunk contains Arabic (cached until the index changes)."""
    return _arabic_docs(get_collection().count(), _VERSION[0])


@lru_cache(maxsize=8)
def _bm25(source: str | None, count: int, version: int = 0):
    """count is part of the cache key so the index refreshes after new uploads."""
    chunks = _all_chunks(source)
    if not chunks:
        return chunks, None
    return chunks, BM25Okapi([tokenize(c["text"]) for c in chunks])


def retrieve(queries, k: int | None = None, source: str | None = None, per_query: bool = False) -> list[dict]:
    """Hybrid search (dense + BM25, fused with RRF), then an optional cross-encoder rerank.

    per_query=True is for several DIFFERENT questions at once ("now answer them"): every question gets its own
    best passages (reranked against that question) and the results are interleaved. Otherwise the queries are
    paraphrases of one question and are fused and reranked once (cheap).
    """
    t_start = time.perf_counter()
    queries = [queries] if isinstance(queries, str) else list(queries)
    k = k or config.TOP_K
    per_query = per_query and len(queries) > 1
    col = get_collection()
    chunks, bm = _bm25(source, col.count(), _VERSION[0])
    if not chunks:
        return []
    pool = 6  # passages kept per question in per_query mode
    n = min(max((pool if per_query else k) * 3, 12), len(chunks))
    where = {"source": source} if source else None
    by_id = {c["id"]: c for c in chunks}
    rankings, by_query = [], []
    for q in queries:
        mine = []
        res = col.query(query_embeddings=[embed.embed_query(q)], n_results=n, where=where)
        mine.append(res["ids"][0])
        if config.HYBRID and bm is not None:
            scores = bm.get_scores(tokenize(q))
            order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:n]
            mine.append([chunks[i]["id"] for i in order if scores[i] > 0])
        rankings += mine
        by_query.append([i for i in rrf(mine) if i in by_id])

    t_rerank = 0.0
    if per_query:
        lists = []
        for q, ids_q in zip(queries, by_query):
            cand = ids_q[:pool]
            if config.RERANK and len(cand) > 1:
                t1 = time.perf_counter()
                scores = embed.rerank(q, [by_id[i]["text"] for i in cand])
                t_rerank += time.perf_counter() - t1
                cand = [i for _, i in sorted(zip(scores, cand), key=lambda t: t[0], reverse=True)]
            lists.append(cand)
        ids, seen = [], set()
        for rank in range(max(len(x) for x in lists)):  # round-robin: one passage per question at a time
            for x in lists:
                if rank < len(x) and x[rank] not in seen:
                    seen.add(x[rank])
                    ids.append(x[rank])
    else:
        ids = [i for i in rrf(rankings) if i in by_id]
        if config.RERANK and len(ids) > 1:
            cand = ids[:max(k * 3, 12)]
            t1 = time.perf_counter()
            scores = embed.rerank(queries[0], [by_id[i]["text"] for i in cand])
            t_rerank = time.perf_counter() - t1
            ids = [i for _, i in sorted(zip(scores, cand), key=lambda t: t[0], reverse=True)]
    _note("retrieve", time.perf_counter() - t_start, queries=len(queries), rerank_s=round(t_rerank, 2))
    return [by_id[i] for i in ids[:k]]


def _context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] (document: {c['source']}) {c['text']}" for i, c in enumerate(chunks, 1))


# ---------------------------------------------------------------- query understanding
def to_search_query(question: str) -> str:
    """Arabic (or transliterated) question -> clean English search query."""
    if not has_arabic(question):
        return question
    return llm(
        "Convert the user's message into one concise English search query for finding the answer "
        "in English technical documents. Arabic text may be transliterated English technical "
        "terms (e.g. 'فييد فوروورد' = 'feed forward'): translate them back to English. "
        "Output only the query.",
        question,
    )


def condense(q: str, history: list[dict]) -> str:
    chat = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:])
    return llm(
        "Rewrite the user's latest message as one standalone English question, using the chat "
        "history to resolve references like 'it' or 'that'. If it is already standalone, just "
        "translate it to English if needed. Output only the question.",
        f"Chat history:\n{chat}\n\nLatest message: {q}",
    )


def expand(q: str) -> list[str]:
    """Used when the first search fails: 3 differently-worded queries (synonyms, related terms)."""
    out = llm(
        "Write 3 different short search queries (different wording, synonyms, related concepts) "
        "that would find the answer to the user's question inside a document. One per line, no numbering.",
        q,
    )
    alts = [re.sub(r"^[\s\-•\d.)]+", "", ln).strip() for ln in out.splitlines() if ln.strip()]
    return [q] + [a for a in alts if a][:3]


ROUTER_PROMPT = (
    "You route messages for a document Q&A assistant. Given the chat history and the user's latest message, "
    'decide: "rewrite" = the user wants the previous assistant answer changed WITHOUT new information '
    "(shorter, simpler, one sentence per item, bullets, different language, or a complaint about its length "
    'or format); "ask" = anything that needs searching the documents (new question, follow-up, asking for '
    "MORE detail). Reply ONLY with JSON: "
    '{"intent": "rewrite" or "ask", "instruction": "what to change (rewrite only)", '
    '"question": "standalone English question (ask only)"}'
)


def _route(q: str, history: list[dict]) -> dict:
    """One cheap call: rewrite the last answer, or search? (replaces the old condense call)"""
    chat = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:])
    data = extract_json(llm(ROUTER_PROMPT, f"Chat history:\n{chat}\n\nLatest message: {q}"))
    if not isinstance(data, dict) or data.get("intent") not in ("rewrite", "ask"):
        return {"intent": "ask", "question": condense(q, history)}
    if data["intent"] == "ask" and not data.get("question"):
        data["question"] = condense(q, history)
    return data


def _first_sentence(text: str, limit: int = 220) -> str:
    m = re.match(r"(.+?[.!?])(?:\s|$)", text.strip(), re.S)
    first = m.group(1) if m else text.strip()
    return first if len(first) <= limit else first[:limit].rsplit(" ", 1)[0] + "…"


def grade(question: str, chunks: list[dict]) -> bool:
    """Optional relevance grader. Not used by ask() (the answer prompt already says "I don't know")."""
    out = llm(
        "You are a grader. Reply with only YES or NO. Reply YES if the passages contain information "
        "that answers the question fully or even partially. Reply NO only if they are unrelated.",
        f"Question: {question}\n\nPassages:\n{_context(chunks)}",
    )
    return out.upper().startswith("YES")


# ---------------------------------------------------------------- answering
def _result(answer, sources, trace, refused=False, low=False) -> dict:
    return {"answer": answer, "sources": sources, "trace": trace, "refused": refused, "low_confidence": low}


_is_idk = is_idk  # kept as an alias; the logic lives in utils (handles curly apostrophes)


def _guess(ask_text: str, al: str, trace: list, history: list | None = None) -> dict:
    """Documents can't answer: general-knowledge answer, clearly labelled as unreliable."""
    system = ("Answer the question briefly (2-4 sentences) from your general knowledge. "
              "Do not mention documents or passages. If you are unsure, say so. "
              "Plain text only: no LaTeX, no math markup.")
    system += AR_STYLE if al == "ar" else (" Answer in English." if al == "en" else "")
    chat = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in (history or [])[-4:])
    user = f"Conversation so far:\n{chat}\n\nQuestion: {ask_text}" if chat else ask_text
    text = strip_latex(llm(system + " Use the conversation so far if the question refers to it.", user,
                           model=config.ARABIC_MODEL if al == "ar" else None))
    note = GUESS_NOTE["ar" if al == "ar" else "en"]
    return _result(f"{note}\n\n{text}", [], trace + [{"mode": "guess"}], low=True)


def _fallback(ask_text: str, al: str, trace: list, allow_guess: bool, history: list | None = None) -> dict:
    """Documents can't answer. Questions about the user's own files never get a general-knowledge guess."""
    if allow_guess and not _ABOUT_DOCS.search(ask_text):
        return _guess(ask_text, al, trace, history)
    return _result(IDK_AR if al == "ar" else IDK, [], trace, refused=True)


def _answer(ask_text: str, chunks: list[dict], al: str, trace: list, broad: bool = False,
            allow_guess: bool = True, detail: bool = False, history: list | None = None,
            summary: bool = False) -> dict:
    answer = ""
    if chunks:
        system = ANSWER_PROMPT + (BROAD_NOTE if broad else "") + (DETAIL_NOTE if detail else "")
        system += SUMMARY_NOTE if summary and not broad else ""
        if al == "ar":
            system += AR_STYLE
        elif al == "en":
            system += " IMPORTANT: write the whole answer in English."
        answer = strip_latex(llm(
            system,
            f"Context:\n{_context(chunks)}\n\nQuestion: {ask_text}",
            model=(config.ARABIC_MODEL or config.ANSWER_MODEL) if al == "ar" else config.ANSWER_MODEL,
        ))
    if not chunks or _is_idk(answer):
        return _fallback(ask_text, al, trace, allow_guess, history)

    cited = {int(n) for grp in re.findall(r"\[([\d,\s]+)\]", answer) for n in re.findall(r"\d+", grp)}
    sources = [
        {"id": i, "source": c["source"], "page": c["page"],
         "text": c["text"][:400] + ("…" if len(c["text"]) > 400 else "")}
        for i, c in enumerate(chunks, 1) if not cited or i in cited
    ]
    return _result(answer, sources, trace)


def library_status() -> dict[str, int]:
    """{file name: chunks indexed} for every file on disk or in the index."""
    counts: dict[str, int] = {}
    for c in _all_chunks():
        counts[c["source"]] = counts.get(c["source"], 0) + 1
    on_disk = [p.name for p in Path(config.DOCS_DIR).glob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"}]
    return {n: counts.get(n, 0) for n in sorted(set(on_disk) | set(counts))}


def _library_answer(al: str) -> dict:
    """'How many files do I have?' -> answered straight from the index, no LLM."""
    status = library_status()
    weak = [n for n, c in status.items() if c == 0]
    total = sum(status.values())
    if not status:
        text = "لا توجد ملفات بعد." if al == "ar" else "No files yet. Use the + in the chat bar to add some."
    elif al == "ar":
        lines = [f"عندك {len(status)} ملف ({total} مقطع مفهرس):", ""] + [f"- {n} — {c} مقطع" for n, c in status.items()]
        if weak:
            lines += ["", "⚠️ هذه الملفات فيها نص قليل أو معدوم (ممكن تكون صور أو ممسوحة ضوئيًا): " + "، ".join(weak)]
        text = "\n".join(lines)
    else:
        lines = [f"You have {len(status)} file(s) ({total} chunks indexed):", ""] + \
                [f"- {n}: {c} chunks" for n, c in status.items()]
        if weak:
            lines += ["", "⚠️ Little or no readable text (maybe scanned or image-based): " + ", ".join(weak)]
        text = "\n".join(lines)
    return _result(text, [], [{"mode": "library"}])


def _safe_overview(name: str) -> str:
    try:
        return overview(name)["summary"]
    except Exception:
        return ""


def _broad(ask_text: str, al: str, source: str | None, allow_guess: bool, detail: bool = False) -> dict:
    """Whole-document question. One file: sample passages across it. Several files: short per-file summaries
    (or, if the user wants detail, one detailed section per file)."""
    by_doc: dict[str, list[dict]] = {}
    for c in _all_chunks(source):
        by_doc.setdefault(c["source"], []).append(c)
    if not by_doc:  # nothing indexed: say so instead of "I don't know"
        return _library_answer(al)
    unreadable = [] if source else [n for n, c in library_status().items() if c == 0]

    if len(by_doc) > 1 and detail:
        names = sorted(by_doc)[:6]
        per = max(2, min(6, 18 // len(names)))
        chunks = [c for n in names for c in sample_evenly(by_doc[n], per)]
        trace = [{"mode": "broad", "documents": len(names), "passages": len(chunks)}]
        res = _answer(ask_text + " (Write one section per document, titled with the document name, "
                      "with 3-6 specific bullet points each.)", chunks, al, trace, allow_guess=allow_guess, detail=True)
        if unreadable and not res["refused"]:
            res["answer"] += "\n\n⚠️ No readable text (scanned/image-based?): " + ", ".join(unreadable)
        return res

    if len(by_doc) > 1:
        names = sorted(by_doc)
        shown = names[:10]
        ctxs = [contextvars.copy_context() for _ in shown]  # keep the timing log visible inside the workers
        with ThreadPoolExecutor(max_workers=4) as pool:  # summaries are independent: run them in parallel
            summaries = list(pool.map(lambda a: a[0].run(_safe_overview, a[1]), zip(ctxs, shown)))
        parts, sources = [], []
        for i, (n, summ) in enumerate(zip(shown, summaries), 1):
            if not summ:
                summ = (summ + " " if summ else "") + "(very little readable text found: it may be scanned or image-based)"
            else:
                summ = _first_sentence(summ)
            parts.append(f"**{i}. {n}**\n{summ}")
            mid = by_doc[n][len(by_doc[n]) // 2]
            sources.append({"id": i, "source": n, "page": mid["page"], "text": mid["text"][:400]})
        text = "\n\n".join(parts)
        if len(names) > len(shown):
            text += f"\n\n(+{len(names) - len(shown)} more files: pick one in the search menu to see it.)"
        if unreadable:
            text += "\n\n⚠️ No readable text (scanned/image-based?): " + ", ".join(unreadable)
        text += "\n\n_Say “more details” to get a longer section for each file._"
        if al == "ar":
            text = strip_latex(llm(
                "Translate into clear Modern Standard Arabic. Keep file names, numbering, markdown and "
                "technical terms (in English) unchanged. Output only the translation.",
                text, model=config.ARABIC_MODEL))
        return _result(text, sources, [{"mode": "broad", "documents": len(shown), "overview": True}])

    budget, cap = (16, 12) if detail else (12, 8)
    chunks = sample_evenly(next(iter(by_doc.values()), []), min(cap, budget))
    trace = [{"mode": "broad", "documents": len(by_doc), "passages": len(chunks)}]
    return _answer(ask_text, chunks, al, trace, broad=True, allow_guess=allow_guess, detail=detail)


def _quiz(question: str, al: str, source: str | None) -> dict:
    """'make 5 quiz questions from my files': write NEW questions from passages sampled across the documents."""
    by_doc: dict[str, list[dict]] = {}
    for c in _all_chunks(source):
        by_doc.setdefault(c["source"], []).append(c)
    if not by_doc:
        return _library_answer(al)
    n = quiz_count(question)
    names = sorted(by_doc)[:8]
    per = max(2, min(8, 16 // len(names)))
    chunks = [c for nme in names for c in sample_evenly(by_doc[nme], per)]
    system = QUIZ_PROMPT.format(n=n)
    if al == "ar":
        system += AR_STYLE
    else:
        system += " Write the questions in English."
    text = llm(system, f"Passages:\n{_context(chunks)}\n\nRequest: {question}", temperature=0.3,
               model=(config.ARABIC_MODEL or config.ANSWER_MODEL) if al == "ar" else config.ANSWER_MODEL)
    numbered = [ln.rstrip() for ln in text.splitlines() if re.match(r"^\s*\d+[.)]\s", ln)]
    if len(numbered) >= 2:  # drop any intro/outro line the model added despite the instructions
        text = "\n".join(numbered)
    trace = [{"mode": "quiz", "documents": len(names), "passages": len(chunks), "questions": n}]
    return _result(strip_latex(text), [], trace)


def _chitchat(question: str) -> dict:
    text = llm(
        "You are DocMind, a friendly assistant that answers questions about the user's documents. "
        "The user is making small talk or sharing a feeling. Reply in 1-3 short, warm sentences in the "
        "same language as the user (simple friendly Arabic if they write Arabic). Be kind if they feel bad. "
        "Do not claim anything about their documents. Finish by inviting them to ask about their documents. "
        "If they seem to be in serious distress, respond with care and encourage them to talk to someone they trust.",
        question, temperature=0.3, model=config.ARABIC_MODEL if has_arabic(question) else None,
    )
    return _result(text, [], [{"mode": "chat"}])


def _rewrite_previous(question: str, last: dict, want: str | None) -> dict:
    lang_note = {"ar": AR_STYLE, "en": " Write in English."}.get(want, " Keep the same language as the text.")
    text = llm(
        f"Rewrite the text exactly as the user asks: '{question}'. Use only the information in the text; "
        "do not add new facts. Keep [numbers], formulas, technical terms and any line starting with ⚠️ "
        "unchanged." + lang_note,
        last["content"], model=config.ARABIC_MODEL if want == "ar" else None,
    )
    return _result(strip_latex(text), last.get("sources", []), [{"mode": "rewrite"}])


def _stem(name: str) -> str:
    return re.sub(r"\s*\(\d+\)$", "", Path(name).stem).strip().lower()


_STOP = {"what", "whats", "is", "are", "the", "a", "an", "of", "for", "at", "in", "on", "to", "and", "or", "my",
         "me", "pdf", "file", "files", "txt", "md", "document", "documents", "about", "tell", "give", "how",
         "do", "does", "can", "you", "it", "this", "that", "with"}


def _tokens(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"\w+", text.lower()):
        if w not in _STOP:
            out.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)
    return out


def _mentioned_file(question: str, status: dict[str, int]) -> str | None:
    """File named in the question: exact name first, then fuzzy ('assignment 4' ~ 'Sheet 4 Answers.pdf')."""
    q = question.lower()
    for name in status:
        if len(_stem(name)) >= 4 and (_stem(name) in q or name.lower() in q):
            return name
    qt = _tokens(question)
    scored = sorted(((len(qt & _tokens(_stem(n))), n) for n in status), reverse=True)
    if scored and scored[0][0] >= 2 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
        return scored[0][1]
    return None


def ask(question: str, k: int | None = None, lang: str = "auto",
        history: list[dict] | None = None, source: str | None = None,
        allow_guess: bool = True, on_status=None) -> dict:
    """Answer one message. The result also carries "timings" (seconds per LLM call / retrieval) for debugging."""
    log: list = []
    token = _TIMINGS.set(log)
    t0 = time.perf_counter()
    try:
        res = _ask(question, k, lang, history, source, allow_guess, on_status)
    finally:
        _TIMINGS.reset(token)
    res["timings"] = {"total_s": round(time.perf_counter() - t0, 2), "steps": log}
    return res


def _ask(question: str, k: int | None = None, lang: str = "auto",
         history: list[dict] | None = None, source: str | None = None,
         allow_guess: bool = True, on_status=None) -> dict:
    say = on_status or (lambda _msg: None)
    k = k or config.TOP_K
    history = history or []
    last = next((m for m in reversed(history) if m["role"] == "assistant"), None)
    target = answer_lang(question, "auto")

    # 0) small talk / feelings: friendly reply, no search, no warning
    if is_smalltalk(question) and not is_broad(question):
        return _chitchat(question)

    # 0b) questions about the library itself ("how many files do I have?")
    if is_library_question(question):
        return _library_answer(answer_lang(question, lang))

    # 1) "and in english?" -> translate the previous answer (1 call, no search)
    if last and target in ("ar", "en") and is_lang_only(question):
        say("Translating…")
        text = llm(
            f"Translate the text into {'Arabic' if target == 'ar' else 'English'}. "
            "Keep [numbers], formulas, technical terms, names and any line starting with ⚠️ unchanged. "
            "Output only the translation.",
            last["content"], model=config.ARABIC_MODEL if target == "ar" else None,
        )
        return _result(strip_latex(text), last.get("sources", []), [{"mode": "translate"}])

    # 2) "simpler / shorter / bullets" -> rewrite the previous answer (1 call, no search)
    if last and is_rewrite(question):
        say("Rewriting…")
        want = target if target in ("ar", "en") else (lang if lang in ("ar", "en") else None)
        return _rewrite_previous(question, last, want)

    # 2a) "now answer them": answer the questions listed in the previous reply, using the documents
    if last and is_answer_request(question):
        say("Searching your documents…")
        lines = [re.sub(r"^[\s\-•*]*(?:\d+[.)]\s*)?", "", ln).strip()
                 for ln in last["content"].splitlines() if len(ln.strip()) > 20]
        qs = ([ln for ln in lines if ln.endswith(("?", "؟"))] or lines)[:10]  # real questions first, skip intro lines
        qs = qs or [last["content"][:500]]
        chunks = retrieve(qs, min(14, max(k + 4, 2 * len(qs))), source, per_query=True)
        say("Writing the answers…")
        return _answer("Answer each of these questions, numbering your answers:\n" + "\n".join(qs), chunks,
                       answer_lang(question, lang), [{"mode": "answer"}], allow_guess=allow_guess, history=history)

    al = answer_lang(question, lang)
    q0 = clean_question(question)
    followup = needs_followup(q0, history)
    detail = wants_detail(q0)

    # 2b) the question names one of the files: scan only that file (or explain if it is unreadable)
    if source is None:
        status = library_status()
        named = _mentioned_file(q0, status)
        if named:
            if status[named] == 0:
                msg = (f"⚠️ الملف {named} لا يحتوي على نص مقروء (غالبًا صور أو ممسوح ضوئيًا) فلا أستطيع الإجابة منه."
                       if al == "ar" else
                       f"⚠️ {named} has no readable text (it's probably scanned or image-based), so I can't answer from it.")
                return _result(msg, [], [{"mode": "library"}], refused=True)
            source = named
            leftover = re.sub(re.escape(_stem(named)), " ", q0, flags=re.I)
            words = [w for w in re.findall(r"\w+", leftover.lower())
                     if w not in {"pdf", "what", "about", "is", "the", "in", "of", "a", "txt", "md", "ملف", "ايه"}]
            if not words:
                return _broad(q0, al, source, allow_guess, detail)

    # 2c) "make 5 quiz questions from my files": generate questions (never fall through to the overview)
    if is_quiz_request(q0):
        say("Writing quiz questions…")
        return _quiz(q0, al, source)

    # 3) whole-library / whole-document questions (also "more details" after an overview)
    if detail and followup and last and last.get("mode") == "broad":
        say("Reading your documents in more detail…")
        return _broad("Give a detailed overview of the document(s). User request: " + q0, al, source, allow_guess, True)
    if is_broad(q0) and not refers_back(q0):
        say("Reading your documents…")
        return _broad(q0, al, source, allow_guess, detail)

    # 4) understand follow-ups: rewrite the last answer, or search?
    if last and (followup or has_refine_cue(q0)):
        say("Understanding your message…")
        route = _route(q0, history)
        if route["intent"] == "rewrite" and not detail:
            say("Rewriting…")
            want = target if target in ("ar", "en") else (lang if lang in ("ar", "en") else None)
            return _rewrite_previous(route.get("instruction") or question, last, want)
        search_q = route.get("question") or condense(q0, history)
    else:
        search_q = to_search_query(q0)
    if is_broad(search_q) or is_broad(q0):
        say("Reading your documents…")
        return _broad(search_q, al, source, allow_guess, detail)

    # 5) normal question: hybrid search -> answer (the answer step itself says "I don't know" if the
    #    passages don't contain it) -> one retry with differently-worded queries -> fallback
    # Arabic question + Arabic documents: search with the original wording too, not only the English translation
    extra = [q0] if has_arabic(q0) and q0 != search_q and has_arabic_docs() else []
    summ = is_summary_request(search_q) or is_summary_request(q0)
    rq = topic_query(search_q) if summ else search_q  # search for the topic, not for the word "summarize"
    queries, trace = [rq] + extra, []
    for attempt in range(config.MAX_RETRIES + 1):
        say("Searching your documents…")
        chunks = retrieve(queries, k + (2 if (detail or summ) else 0), source)
        if not chunks:
            trace.append({"attempt": attempt + 1, "queries": queries, "answered": False})
            break
        say("Writing the answer…")
        res = _answer(search_q, chunks, al, [], allow_guess=False, detail=detail, summary=summ)
        trace.append({"attempt": attempt + 1, "queries": queries, "answered": not res["refused"]})
        if not res["refused"]:
            res["trace"] = trace
            return res
        if attempt < config.MAX_RETRIES:
            say("Trying different search words…")
            queries = expand(rq) + extra

    if _ABOUT_DOCS.search(search_q):  # about the files themselves: give an overview, not "I don't know"
        return _broad(search_q, al, source, allow_guess, detail)
    return _fallback(search_q, al, trace, allow_guess, history)


# ---------------------------------------------------------------- overview (cached)
def overview(source: str) -> dict:
    """Summary + suggested questions for one file. One LLM call, then cached on disk."""
    allc = _all_chunks(source)
    path = Path(config.CACHE_DIR) / f"{source}.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("n") == len(allc) and cached.get("chars") == sum(len(c["text"]) for c in allc):
            return cached
    if not allc:
        return {"summary": "", "questions": [], "n": 0}
    text = "\n\n".join(c["text"] for c in sample_evenly(allc, 10))
    out = llm(
        'You summarize documents. Return ONLY JSON like {"summary": "4-6 sentence plain-text summary", '
        '"questions": ["4 specific questions a reader could ask about this document"]}. '
        "Plain text only, no LaTeX.",
        f"Excerpts spread across the document:\n{text}",
    )
    data = extract_json(out) or {"summary": out, "questions": []}
    data = {"summary": strip_latex(str(data.get("summary", ""))),
            "questions": list(data.get("questions", []))[:4], "n": len(allc),
            "chars": sum(len(c["text"]) for c in allc)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data
