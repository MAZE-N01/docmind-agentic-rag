<div align="center">

# 📚 DocMind

### Agentic RAG for your documents — hybrid search, cited answers, English & Arabic

Chat with your PDFs in a ChatGPT-style interface. Every answer is grounded in your files, shows clickable sources,
and says so clearly when it is *not* sure.

![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/vector%20DB-ChromaDB-5A67D8)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2?logo=mlflow&logoColor=white)
![CI](https://github.com/MAZE-N01/docmind-agentic-rag/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="docs/screenshots/chat.png" alt="DocMind chat" width="85%">

</div>

---

**Quick links:** [Features](#-why-docmind) · [How it works](#-how-it-works) · [Quick start](#-quick-start) · [API](#-rest-api) · [Evaluation](#-evaluation) · [Design decisions](#-design-decisions) · [Roadmap](#%EF%B8%8F-limitations--roadmap)

---

## ✨ Why DocMind?

Most RAG demos stop at *"embed → search → answer"*. DocMind adds the parts that make a document assistant
trustworthy and pleasant to use:

| | |
|---|---|
| 🎯 **Hybrid retrieval** | Dense embeddings + BM25 keyword search, merged with Reciprocal Rank Fusion |
| 🧭 **Smart router** | Understands small talk, "make it shorter", "in Arabic", follow-ups, library questions and whole-document questions |
| 🔁 **Self-correcting** | If the first search fails, it retries with differently-worded queries before giving up |
| 🛡️ **Honest answers** | Strict "answer only from the passages" prompt, numbered citations, and a clearly marked ⚠️ general-knowledge fallback (toggleable) |
| 🌍 **Bilingual** | Ask in English or Arabic (even Egyptian-style transliterated terms); answers in either language |
| 📎 **Source preview** | Click a citation to open the exact PDF page in a side panel |
| 🗂️ **Multi-document** | One summary per file, fuzzy file-name matching ("assignment 4" → *Sheet 4 Answers.pdf*) |
| 💬 **Real chat app** | Multiple saved chats, pin / rename / delete / download, drag-and-drop upload in the chat bar |
| 📊 **Measured** | Evaluation pipeline with MLflow tracking and a hybrid-vs-dense ablation |
| ⚡ **Quota-aware** | Cheap heuristics decide when an extra LLM call is needed; most questions cost 1 call |

## 🧠 How it works

```mermaid
flowchart TD
    Q[User message] --> R{Router}
    R -->|small talk| C[Friendly reply]
    R -->|how many files?| L[Answer from the index]
    R -->|shorter / in Arabic| W[Rewrite or translate the last answer]
    R -->|what are my PDFs about?| B[Per-file overview]
    R -->|question| S[Hybrid search: dense + BM25 with RRF]
    S --> A[LLM answer with numbered citations]
    A -->|I don't know| X[Retry with expanded queries]
    X -->|still nothing| G[General-knowledge fallback, clearly marked]
    A --> OUT[Answer + clickable sources]
    X --> OUT
    G --> OUT
```

## 🛠️ Tech stack

**Python** · **Streamlit** (UI) · **ChromaDB** (vector store) · **sentence-transformers** (`all-MiniLM-L6-v2`) ·
**rank-bm25** · **pypdf / PyMuPDF** · any **OpenAI-compatible LLM** (Groq free tier by default) ·
**FastAPI** · **MLflow** · **Docker** · **GitHub Actions**

## 🚀 Quick start

```bash
git clone https://github.com/MAZE-N01/docmind-agentic-rag.git
cd docmind-agentic-rag

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env                 # Windows: copy .env.example .env
# open .env and paste your API key (free key: https://console.groq.com/keys)

streamlit run ui.py
```

Then drop PDFs / TXT / MD files in with the **+** button in the chat bar and start asking.
Prefer the terminal? Put files in `data/docs/` and run `python -m app.ingest --reset`.

### Try these

- `what are all my files about?`
- `summarize each file in one sentence` → `more details`
- `what does Sheet 4 Answers say about NAND gates?`
- `لخص ملفاتي بالعربي`
- `make it shorter` / `and in Arabic?`

## 🔌 REST API

```bash
uvicorn app.main:app --reload        # docs at http://localhost:8000/docs
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What is multi-head attention?"}'
```

## ⚙️ Configuration

All settings are environment variables (see `.env.example`).

| Variable | Default | Description |
|---|---|---|
| `LLM_BASE_URL` | Groq OpenAI endpoint | Any OpenAI-compatible API (Groq, OpenAI, Ollama, ...) |
| `LLM_API_KEY` | – | Your API key |
| `LLM_MODEL` | `llama-3.1-8b-instant` | Chat model — set one your provider offers |
| `ARABIC_MODEL` | *(same as LLM_MODEL)* | Optional stronger model used only for Arabic answers |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Embedding model (use a multilingual one for Arabic documents) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `200` / `40` | Words per chunk / overlap |
| `TOP_K` | `4` | Passages retrieved per question |
| `MAX_RETRIES` | `1` | Query-expansion retries |
| `HYBRID` | `1` | `0` = dense only, `1` = dense + BM25 |

## 📊 Evaluation

A small benchmark (`evaluation/qa.json`) checks retrieval hit-rate, answer accuracy, refusal on unanswerable
questions and latency — and logs every run to MLflow.

```bash
python -m evaluation.evaluate --k 4                      # one run
HYBRID=0 python -m evaluation.evaluate --k 4             # dense only   (PowerShell: $env:HYBRID="0")
HYBRID=1 python -m evaluation.evaluate --k 4             # hybrid
mlflow ui                                                # compare runs
```

| Retrieval | Hit rate | Answer accuracy | Refusal accuracy | Avg latency |
|---|---|---|---|---|
| Dense only | 88.9% (8/9) | 88.9% (8/9) | 100% (2/2) | 8.4 s |
| Hybrid (dense + BM25) | 88.9% (8/9) | 88.9% (8/9) | 100% (2/2) | 7.3 s |

> The benchmark is intentionally small (a few questions on the *Attention Is All You Need* paper), so treat
> differences between runs as indicative, not conclusive. Contributions of larger test sets are welcome.
> On the latest run both modes scored the same (the single miss was the same question in both), so hybrid search showed no measurable gain on this benchmark. It is kept because it adds no extra LLM calls and keyword matching helps with exact terms like numbers and acronyms.

## 🐳 Docker (API)

```bash
python -m app.ingest             # build the index first
docker compose up --build        # API on http://localhost:8000
```

## 📁 Project structure

```
├── ui.py                  # Streamlit app (ChatGPT-style UI)
├── app/
│   ├── rag.py             # router, hybrid retrieval, answering, overviews
│   ├── utils.py           # pure helpers (chunking, language, intent detection, RRF)
│   ├── ingest.py          # indexing + delete
│   ├── config.py          # environment-based settings
│   └── main.py            # FastAPI service
├── evaluation/            # benchmark + MLflow logging
├── tests/                 # unit tests (run in CI)
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml
```

## 🧩 Design decisions

- **Hybrid search (dense + BM25 + RRF).** Embeddings catch meaning, BM25 catches exact terms like `28.4 BLEU` or `Vcc`.
  Fusing ranks (RRF) avoids tuning score weights. The evaluation script lets you verify the gain on your own data.
- **One LLM call per normal question.** The answer prompt itself replies "I don't know" when the passages lack the
  answer, so a separate relevance-grading call is unnecessary. Only a failed first search triggers a retry.
- **Heuristics before LLM calls.** Regex routers handle small talk, "shorter/translate" requests, library questions and
  file names for free; the LLM router only runs for ambiguous follow-ups. This keeps free-tier quota usable.
- **Honest failure modes.** Unreadable files are reported instead of silently skipped, questions about your own files
  never get a made-up general-knowledge answer, and any fallback answer is labelled ⚠️.
- **Cached per-file summaries.** "What are all my files about?" summarizes each file once (in parallel), then reuses the cache.

## ⚠️ Limitations & roadmap

- Scanned / image-only PDFs have no extractable text (OCR is not included yet).
- The ⚠️ general-knowledge fallback comes from the LLM itself and can be wrong — switch it off in **Settings**.
- Free LLM tiers have rate limits.

**Roadmap:** OCR for scanned files · streaming answers · claim-level answer verification · larger evaluation set ·
multi-user mode.

## 🤝 Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Fork → branch → pull request.

## 📄 License

MIT — see [LICENSE](LICENSE).

## 👤 Author

**Mazen Emad Fawzy** — AI Engineer · Cairo, Egypt
[GitHub](https://github.com/MAZE-N01)

⭐ If you found this useful, consider starring the repo!
