"""Pure-python helpers (no heavy imports) so they are fast to unit-test in CI."""
import json
import re
import threading
from datetime import date

_AR = re.compile(r"[\u0600-\u06FF]")
_LANG = r"(?:arabic|english)"
_AR_LANG = r"(?:ال)?(?:عربي(?:ة)?|[اإ]نجليزي(?:ة)?)"
# A language word only counts as a request when it is phrased like one ("in english", "answer in arabic",
# "translate it to arabic", "بالعربي"), never when it is part of the topic ("English-to-German BLEU").
_LANG_PHRASES = re.compile(
    r"\(?\b(?:(?:answer|reply|respond|explain|say|translate)\s+)?(?:in|into)\s+" + _LANG +
    r"\b(?![\s-]*(?:to|translation)\b)\)?"
    r"|\b(?:translate|answer|reply|respond|say|explain)\s+(?:(?:it|that|this)\s+)?to\s+" + _LANG + r"\b"
    r"|^\W*(?:and\s+)?(?:(?:in|into|to)\s+)?" + _LANG + r"(?:\s+(?:please|pls|plz))?\W*$"
    r"|(?:(?:جاوب|اجب|أجب|رد|اشرح)\s+)?(?:ب|باللغة\s+)" + _AR_LANG +
    r"|(?:جاوب|اجب|أجب|رد|اشرح)\s+" + _AR_LANG +
    r"|^\W*(?:و)?" + _AR_LANG + r"\W*$",
    re.I,
)
_EN_REQ = re.compile(
    r"\b(?:in|into)\s+english\b(?![\s-]*(?:to|translation)\b)"
    r"|\b(?:translate|answer|reply|respond|say|explain)\s+(?:(?:it|that|this)\s+)?to\s+english\b"
    r"|^\W*(?:and\s+)?(?:(?:in|into|to)\s+)?english(?:\s+(?:please|pls|plz))?\W*$"
    r"|(?:ب|باللغة\s+)(?:ال)?[اإ]نجليزي(?:ة)?"
    r"|^\W*(?:و)?(?:ال)?[اإ]نجليزي(?:ة)?\W*$",
    re.I,
)
_FILLER = re.compile(
    r"\b(?:and|what|whats|is|are|it|this|that|the|please|now|again|can|you|say|tell|me|give|"
    r"answer|how|about|و|ايه|إيه|ده|دي|هو|هي|معني|معنى)\b|[؟?.!,،()]",
    re.I,
)
_BROAD = re.compile(
    r"summar|overview|tl;?dr|main (?:point|idea|topic|contribution|takeaway)s?"
    r"|key (?:point|idea|takeaway|finding)s?|most important"
    r"|what(?:'s| is| does) (?:this|the) (?:pdf|document|paper|file|doc|book|article|text)(?: about| say| cover| contain)?\W*$"
    r"|(?:about|explain|describe) (?:this|the) (?:pdf|document|paper|file|doc|book|article|text)"
    r"|\b(?:all|each|every|my|these|the)\b (?:of )?(?:my |the |these )?(?:pdfs?|files?|documents?|docs)\b.{0,15}\b(?:about|cover|topics?)\W*$"
    r"|\bwhat(?:'s| is) this about\b"
    r"|\bwhat(?:'s| is| are)? (?:in |inside )?(?:my|these|our|the) (?:pdfs?|files?|documents?|docs)\b"
    r"|\b(?:about|explain|describe) (?:all )?(?:my|these|our|the|this) (?:pdfs?|files?|documents?|docs)\b"
    r"|\bwhat(?:'s| is| are)? (?:is |are )?(?:in|inside) (?:all |each )?(?:of )?(?:my |the |these )?(?:pdfs?|files?|documents?|docs)\b"
    r"|ملخص|لخص|تلخيص|نبذة|عن (?:ا|إ)يه|بيتكلم عن|يتحدث عن|الفكرة الرئيسية"
    r"|اهم النقاط|أهم النقاط|\b(?:أهم|اهم)\b",
    re.I,
)
_FOLLOWUP = re.compile(
    r"\b(?:it|its|this|that|these|those|they|them|he|she|more|again|same)\b"
    r"|\b(?:هو|هي|ده|دي|دا|هذا|هذه|ذلك|عنه|عنها|كمان|برضو)\b",
    re.I,
)


def chunk_words(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """Split text into overlapping word windows."""
    words = text.split()
    if not words:
        return []
    step = max(size - overlap, 1)
    chunks = []
    for i in range(0, len(words), step):
        window = words[i:i + size]
        if window:
            chunks.append(" ".join(window))
        if i + size >= len(words):
            break
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def has_arabic(text: str) -> bool:
    return bool(_AR.search(text))


def answer_lang(question: str, lang: str = "auto") -> str:
    """'ar', 'en' or 'auto'. Sidebar choice wins; otherwise detect from the question."""
    if lang in ("ar", "en"):
        return lang
    if _EN_REQ.search(question):
        return "en"
    if has_arabic(question) or re.search(r"\barabic\b", question, re.I):
        return "ar"
    return "auto"


def clean_question(q: str) -> str:
    """Remove 'answer in arabic' style instructions so they don't pollute the search."""
    c = _LANG_PHRASES.sub(" ", q)
    c = re.sub(r"\s+", " ", c).strip(" ()[]-:،,")
    return c or q


def is_lang_only(q: str) -> bool:
    """'and in english?' / 'what is it in arabic' -> just a language request, no new topic."""
    if not _LANG_PHRASES.search(q):
        return False
    rest = _FILLER.sub(" ", _LANG_PHRASES.sub(" ", q))
    return not rest.strip()


_BROAD_STOP = frozenset("""
summarize summarise summarizing summary summaries overview tldr tl dr key point points main idea ideas topic
topics takeaway takeaways finding findings contribution contributions most important what whats is are was were
this that these those the a an of in on about my our your all each every any file files pdf pdfs document
documents doc docs paper papers book books article articles text give me tell please can you could would explain
describe say cover covers contain contains one sentence sentences short brief briefly quickly simple simply
words word list make it its and or to for with from do does i s detail details detailed
""".split())
_BROAD_STOP_AR = frozenset("""
ملخص لخص تلخيص نبذة عن ايه إيه بيتكلم يتحدث الفكرة الرئيسية اهم أهم النقاط ملف الملف ملفات الملفات ملفاتي
مستند مستندات مستنداتي الكتاب الورقة كل في من لي ده دي هذا هذه
""".split())


def is_broad(q: str) -> bool:
    """Whole-document questions: summary, overview, 'what is this pdf about', ...

    A trigger word alone is not enough: 'summarize the section about positional encoding' names a topic,
    so it must go through normal retrieval instead of the whole-document overview.
    """
    if not _BROAD.search(q):
        return False
    words = [w for w in tokenize(clean_question(q))
             if len(w) > 1 and not w.isdigit() and w not in _BROAD_STOP and w not in _BROAD_STOP_AR]
    return len(words) < 2


def needs_followup(q: str, history: list | None) -> bool:
    """Only spend an extra LLM call when the question looks like a follow-up."""
    return bool(history) and (len(q.split()) <= 6 or bool(_FOLLOWUP.search(q)))


def sample_evenly(items: list, n: int) -> list:
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: merge several ranked id lists into one."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, _id in enumerate(ranking):
            scores[_id] = scores.get(_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def extract_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def strip_latex(text: str) -> str:
    """Turn LaTeX-ish math into readable plain text (LLMs love to emit it)."""
    if "\\" not in text and "$" not in text:
        return text
    t = text
    t = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", t)
    t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", t)
    t = t.replace("\\cdot", "*").replace("\\times", "×").replace("\\leq", "<=").replace("\\geq", ">=")
    t = re.sub(r"\\[,;:!]", " ", t)
    t = re.sub(r"\\[()\[\]]", "", t)
    t = re.sub(r"\$([^$\n]+)\$", r"\1", t)
    # keep the grouping when the script holds an operator: 10000^{2i/d_model} -> 10000^(2i/d_model), not 10000^2i/d_model
    # (repeat, so nested braces like ^{2i/d_{model}} are resolved from the inside out)
    def _script(m):
        return m.group(1) + (f"({m.group(2)})" if re.search(r"[/+*()\s]", m.group(2)) else m.group(2))

    for _ in range(4):
        t2 = re.sub(r"([_^])\{([^{}]*)\}", _script, t)
        if t2 == t:
            break
        t = t2
    t = re.sub(r"\\([a-zA-Z]+)", r"\1", t)
    return t.replace("{", "").replace("}", "")


_REWRITE = re.compile(
    r"\b(?:simpler|simplify|simplified|simple (?:words|terms|english|way)|keep it simple|make it simple|"
    r"shorter|shorten|short version|briefly|brief|eli5|like i'?m (?:5|five|12|twelve)|"
    r"bullets?|bullet points|rephrase|reword|summari[sz]e (?:it|that|this|your answer|the answer))\b"
    r"|ا?بسط|أبسط|بسّط|اختصر|اختصار|مختصر|ببساطة|بشكل مبسط",
    re.I,
)
_REWRITE_FILLER = re.compile(
    r"\b(?:pls|plz|please|answer|answers|explanation|version|way|make|give|me|a|an|the|one|that|it|this|"
    r"to|be|more|really|very|much|little|bit|can|you|could|would|now|again|and|but|explain|say|tell|put|write|"
    r"ممكن|لو|سمحت|من|فضلك|ارجوك|اجابة|الاجابة|الإجابة|اجابه|الاجابه|جواب|الجواب|شرح|اشرح|اشرحها|لي|"
    r"عايز|عاوز|اكتر|أكثر|شوية|قليل|ده|دي)\b|[؟?.!,،()]",
    re.I,
)
_SMALLTALK = re.compile(
    r"^(?:hi|hello|hey|hiya|yo|thanks|thank you|thx|ok|okay|cool|nice|great|good (?:morning|evening|night)|"
    r"how are you|how'?s it going|what'?s up|bye|goodbye|see you|lol|haha|"
    r"مرحبا|اهلا|أهلا|هاي|هلا|السلام عليكم|صباح الخير|مساء الخير|شكرا|شكراً|متشكر|تسلم|ميرسي|تمام|حلو|باي|"
    r"مع السلامة|(?:انت|إنت|أنت) عامل (?:ايه|إيه)|عامل (?:ايه|إيه)|ازيك|إزيك|كيف حالك|شلونك)"
    r"(?:\s+\S+){0,2}$",
    re.I,
)
_FEELING = re.compile(r"^(?:i(?:'m| am| feel)|im|انا|أنا)\s+\S+(?:\s+\S+)?$", re.I)
_DETAIL = re.compile(
    r"detail|detal|very long|long answer|elaborat|expand|in[- ]depth|deeper|thorough|comprehensive"
    r"|\bm+o+r+e+\b|same (?:answer|thing)"
    r"|بالتفصيل|تفصيل|تفاصيل|مفصل|مفصّل|طويل|اكتر|أكثر|زيادة|نفس الاجابة|نفس الإجابة",
    re.I,
)


def is_rewrite(q: str) -> bool:
    """'make it shorter' / 'simpler answer in arabic pls': rewrite the previous answer, no new topic."""
    if not _REWRITE.search(q):
        return False
    rest = _REWRITE.sub(" ", _LANG_PHRASES.sub(" ", q))
    rest = _REWRITE_FILLER.sub(" ", _FILLER.sub(" ", rest))
    return not rest.strip()


_QWORD = re.compile(r"\b(?:what|whats|how|why|who|when|where|which|explain|define|tell|give|list|show|"
                    r"summari[sz]e|is|are|does|do|can)\b", re.I)
_GREETING_Q = re.compile(r"how are you|how'?s it going|what'?s up", re.I)


def is_smalltalk(q: str) -> bool:
    """Greetings, thanks and feelings. 'hey what's BLEU' is a question, not small talk."""
    t = re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", q.lower())).strip()
    if not t or not (_SMALLTALK.match(t) or _FEELING.match(t)):
        return False
    return bool(_GREETING_Q.search(t)) or not _QWORD.search(re.sub(r"[^\w\s]", " ", t))


def wants_detail(q: str) -> bool:
    return bool(_DETAIL.search(q))


_LIBRARY = re.compile(
    r"\b(?:how many|list|show|which|what)\b.{0,25}\b(?:files?|pdfs?|documents?|docs)\b.{0,25}"
    r"\b(?:do i have|have i|are there|are indexed|are loaded|uploaded|indexed)\b"
    r"|\b(?:list|names?) (?:of )?(?:all )?(?:my |the )?(?:files?|pdfs?|documents?)\b"
    r"|\bshow (?:me )?(?:all )?(?:my |the )?(?:files?|pdfs?|documents?)\b"
    r"|\bi have \d+ (?:files?|pdfs?|documents?)\b"
    r"|\bnot all (?:of )?(?:my |the )?(?:files?|pdfs?|documents?)\b"
    r"|كام ملف|عندي \d+ ملف|قائمة الملفات",
    re.I,
)


def is_library_question(q: str) -> bool:
    """Questions about the file library itself ('how many files do I have?'), not about file contents."""
    return bool(_LIBRARY.search(q))


_REFINE = re.compile(
    r"\b(?:too|much|long|longer|short|shorter|brief|briefly|sentences?|sentense|each|every|sum|summari[sz]e|"
    r"simple|simpler|again|still|told|said|asked|wrong|bullets?|list|table|translate|less|reading)\b"
    r"|كتير|طويل|مختصر|اختصر|جملة|جمل|كل ملف|تاني|قلت|قولت|ملخص|لخص|بسط|ابسط",
    re.I,
)


def has_refine_cue(q: str) -> bool:
    """Message sounds like feedback/instructions about the previous answer ('too long', 'one sentence each')."""
    return bool(_REFINE.search(q))


_BACKREF = re.compile(r"\b(?:it|its|that|they|them|he|she)\b|\b(?:عنه|عنها|ذلك)\b", re.I)


def refers_back(q: str) -> bool:
    """Message points at the previous answer ('why is that important?'), not at the documents."""
    return bool(_BACKREF.search(q))


_ANSWER_REQ = re.compile(
    r"^(?:now |ok |then |please )*(?:answer|solve|reply to|respond to)(?: all| each| every| the)?(?: of)?"
    r"(?: them| these| those| it| questions?)?\W*$"
    r"|^(?:جاوب|اجب|حل)(?: عليهم| عنهم| عليها| عنها| كلهم| الاسئلة| الأسئلة)?\W*$",
    re.I,
)


def is_answer_request(q: str) -> bool:
    """'now answer them' after the assistant listed questions (e.g. a quiz)."""
    return bool(_ANSWER_REQ.match(q.strip()))


def with_prefix(model: str, text: str, kind: str) -> str:
    """E5 embedding models expect 'query: ' / 'passage: ' prefixes; other models need none."""
    if "e5" in model.lower():
        return ("query: " if kind == "query" else "passage: ") + text
    return text


def collection_name(model: str) -> str:
    """One vector collection per embedding model, so switching models never clashes with an old index."""
    return "docs_" + re.sub(r"\W+", "_", model.split("/")[-1].lower()).strip("_")


class DailyLimiter:
    """Allow at most `limit` calls per calendar day (used by the public demo)."""

    def __init__(self, limit: int):
        self.limit, self.day, self.n = limit, None, 0
        self._lock = threading.Lock()

    def allow(self, today: str | None = None) -> bool:
        today = today or date.today().isoformat()
        with self._lock:
            if self.day != today:
                self.day, self.n = today, 0
            if self.n >= self.limit:
                return False
            self.n += 1
            return True


def normalize_numbers(text: str) -> str:
    """'37 000' / '37,000' (also thin or no-break spaces) -> '37000', so keyword checks ignore thousands separators."""
    return re.sub(r"(?<=\d)[ \u00a0\u202f\u2009,](?=\d{3}\b)", "", text)


def arabic_ratio(text: str) -> float:
    """Share of letters that are Arabic (0..1). Used to decide whether a message should be shown right-to-left."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _AR.match(c)) / len(letters)


def is_idk(answer: str) -> bool:
    """True when the model answered 'I don't know' (also with a curly apostrophe)."""
    a = answer.lower().replace("\u2019", "'").replace("`", "'")
    return len(answer) < 120 and ("don't know" in a or "do not know" in a or "لا أعرف" in a or "لا اعرف" in a)


class KeyedDailyLimiter:
    """Allow at most `limit` calls per key (e.g. visitor IP) per calendar day."""

    def __init__(self, limit: int):
        self.limit, self.day, self.counts = limit, None, {}
        self._lock = threading.Lock()

    def allow(self, key: str, today: str | None = None) -> bool:
        today = today or date.today().isoformat()
        with self._lock:
            if self.day != today:
                self.day, self.counts = today, {}
            n = self.counts.get(key, 0)
            if n >= self.limit:
                return False
            self.counts[key] = n + 1
            return True


# ---- quiz requests ("make 5 quiz questions from my files") and topic summaries
_QUIZ = re.compile(
    r"\b(?:quiz me|test me|quiz(?:zes)?)\b"
    r"|\b(?:make|create|generate|write|give me|prepare|build|come up with|draft|produce|need|want)\b"
    r"(?!\s*(?:the|these|those|all|each|every|existing)\b).{0,30}?\b(?:questions|mcqs?|flashcards?|exam|practice test)\b"
    r"|(?:اعمل|اعملي|سوي|اكتب|جهز|ولد|اعطني|أعطني|اطلع|عايز|عاوز|اريد|أريد)\b.{0,30}(?:اسئلة|أسئلة|كويز|اختبار|امتحان)"
    r"|اختبرني|كويز",
    re.I,
)
_NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "twelve": 12, "fifteen": 15}


def is_quiz_request(q: str) -> bool:
    """'make 5 quiz questions from my files': generate NEW questions, do not search for an answer."""
    return bool(_QUIZ.search(q))


def quiz_count(q: str, default: int = 5, cap: int = 15) -> int:
    m = re.search(r"\b(\d{1,2})\b", q)
    n = int(m.group(1)) if m else next((v for w, v in _NUMWORDS.items() if re.search(rf"\b{w}\b", q, re.I)), default)
    return max(1, min(n, cap))


_SUMMARY = re.compile(r"summar|overview|ملخص|لخص|تلخيص|اختصر", re.I)
_SUMMARY_WRAP = re.compile(
    r"^\W*(?:please\s+)?(?:(?:can|could) you\s+)?(?:(?:give me|write|provide)\s+(?:an?\s+|the\s+)?)?"
    r"(?:what(?:'s| is)\s+)?(?:the\s+)?(?:summar(?:y|ize|ise)|overview)\s*(?:of|on|about)?\s*(?:the\s+)?"
    r"(?:(?:section|part|chapter)s?\s*(?:about|on|of|called|titled)?\s*)?",
    re.I,
)


def is_summary_request(q: str) -> bool:
    return bool(_SUMMARY.search(q))


def topic_query(q: str) -> str:
    """'summarize the section about positional encoding' -> 'positional encoding' (a better search query)."""
    t = _SUMMARY_WRAP.sub("", q).strip(" ?.!؟")
    return t if len(t) >= 3 else q


_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def parse_retry_after(text: str) -> float | None:
    """Seconds to wait from a provider's rate-limit message ('try again in 389ms', '2m3.5s', '1h2m3s'), else None."""
    m = re.search(r"try again in\s+([0-9hms.\s]+)", text, re.I)
    if not m:
        return None
    parts = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", m.group(1), re.I)
    if not parts:
        return None
    return sum(float(n) * _UNIT_SECONDS[u.lower()] for n, u in parts)

