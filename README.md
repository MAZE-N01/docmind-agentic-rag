<div align="center">

# 📚 DocMind

### Agentic RAG for your documents — hybrid search, reranking, cited answers, English & Arabic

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

**Quick links:** [Features](#-why-docmind) · [How it works](#-how-it-works) · [Quick start](#-quick-start) · [Live demo](#-public-demo-mode) · [API](#-rest-api) · [Evaluation](#-evaluation) · [Design decisions](#-design-decisions) · [Roadmap](#%EF%B8%8F-limitations--roadmap)

---

## ✨ Why DocMind?

Most RAG demos stop at *"embed → search → answer"*. DocMind adds the parts that make a document assistant
trustworthy and pleasant to use:

| | |
|---|---|
| 🎯 **Hybrid retrieval + reranking** | Multilingual dense embeddings + BM25 keyword search, merged with Reciprocal Rank Fusion, then re-scored by a cross-encoder |
| 🧭 **Smart router** | Understands small talk, "make it shorter", "in Arabic", "now answer them", follow-ups, library questions and whole-document questions |
| 🔁 **Self-correcting** | If the first search fails, it retries with differently-worded queries before giving up |
| 🛡️ **Honest answers** | Strict "answer only from the passages" prompt, numbered citations, and a clearly marked ⚠️ general-knowledge fallback (toggleable) |
| 🌍 **Bilingual** | Ask in English or Arabic (even Egyptian-style transliterated terms); answers in either language |
| 📎 **Source preview** | Click a citation to open the exact PDF page in a side panel |
| 🗂️ **Multi-document** | One summary per file, fuzzy file-name matching ("assignment 4" → *Sheet 4 Answers.pdf*) |
| 💬 **Real chat app** | Multiple saved chats, pin / rename / delete / download, drag-and-drop upload in the chat bar |
| 🧪 **Public demo mode** | Sample documents, per-session and daily question limits, no shared state between visitors |
| 📊 **Measured** | 43-question benchmark with MLflow tracking and a one-command ablation (embeddings → reranker → answer model) |
| ⚡ **Quota-aware** | A small model routes and rewrites; an optional stronger model writes the final answer; most questions cost 1 call |

## 🧠 How it works

```mermaid
flowchart TD
    Q[User message] --> R{Router}
    R -->|small talk| C[Friendly reply]
    R -->|how many files?| L[Answer from the index]
    R -->|shorter / in Arabic| W[Rewrite or translate the last answer]
    R -->|what are my PDFs about?| B[Per-file overview]
    R -->|question| S[Hybrid search: dense + BM25 with RRF]
    S --> RR[Cross-encoder rerank]
    RR --> A[LLM answer with numbered citations]
    A -->|I don't know| X[Retry with expanded queries]
    X -->|still nothing| G[General-knowledge fallback, clearly marked]
    A --> OUT[Answer + clickable sources]
    X --> OUT
    G --> OUT
```

## 🛠️ Tech stack

**Python** · **Streamlit** (UI) · **ChromaDB** (vector store) · **sentence-transformers**
(`intfloat/multilingual-e5-small` embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker) · **rank-bm25** ·
**pypdf / PyMuPDF** · any **OpenAI-compatible LLM** (Groq free tier by default) · **FastAPI** · **MLflow** ·
**Docker** · **GitHub Actions**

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

The first start downloads the retrieval models (about 600 MB, once). Then drop PDFs / TXT / MD files in with the
**+** button in the chat bar and start asking. Prefer the terminal? Put files in `data/docs/` and run
`python -m app.ingest --reset`.

### Try these

- `what are all my files about?`
- `summarize each file in one sentence` → `more details`
- `what does Sheet 4 Answers say about NAND gates?`
- `make 5 quiz questions from my files` → `now answer them`
- `لخص ملفاتي بالعربي`
- `make it shorter` / `and in Arabic?`

## 🌐 Public demo mode

Set `DEMO_MODE=1` to run a safe public version: bundled sample documents (`sample_docs/`), no uploads or deletes,
chats that are never saved or shared, and question limits per session and per day. Step-by-step deployment to the
free Streamlit Community Cloud is in [`docs/DEPLOY.md`](docs/DEPLOY.md).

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
| `LLM_MODEL` | `openai/gpt-oss-20b` | Small model for routing, rewriting and summaries |
| `ANSWER_MODEL` | *(same as LLM_MODEL)* | Optional stronger model for final answers, e.g. `openai/gpt-oss-120b` |
| `ARABIC_MODEL` | *(same as ANSWER_MODEL)* | Optional model for Arabic answers |
| `EMBED_MODEL` | `intfloat/multilingual-e5-small` | Embedding model (`BAAI/bge-m3` is stronger but heavy) |
| `RERANK` / `RERANK_MODEL` | `1` / `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranking on/off and model |
| `HYBRID` | `1` | `0` = dense only, `1` = dense + BM25 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `200` / `40` | Words per chunk / overlap |
| `TOP_K` / `MAX_RETRIES` | `4` / `1` | Passages per question / query-expansion retries |
| `DEMO_MODE` | `0` | `1` = public demo mode |
| `DEMO_SESSION_LIMIT` / `DEMO_DAILY_LIMIT` | `15` / `300` | Demo question limits |

Each embedding model gets its own vector collection, so changing `EMBED_MODEL` never conflicts with an old index
(the app builds a new one automatically).

## 📊 Evaluation

A 43-question benchmark (`evaluation/qa.json`: 32 English and 3 Arabic answerable questions plus 8 that the paper
cannot answer) on the *Attention Is All You Need* paper measures retrieval hit-rate, answer accuracy, refusal
accuracy and latency, and logs every run to MLflow. Put the paper in `data/docs/` first.

```powershell
.\evaluation\run_ablation.ps1     # 4 runs: baseline -> +multilingual embeddings -> +reranker -> +stronger answer model
mlflow ui                         # compare the runs
```

| Configuration | Hit rate | Answer accuracy | Refusal accuracy | Avg latency |
|---|---|---|---|---|
| 1. Baseline (MiniLM, no reranker, small model) | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| 2. + multilingual-e5 embeddings | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| 3. + cross-encoder reranker | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| 4. + stronger answer model | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

> Keyword matching is a coarse metric and 43 questions is still a small benchmark, so treat small differences as
> indicative, not conclusive. Contributions of larger test sets are welcome.

## 🐳 Docker (API)

```bash
python -m app.ingest             # build the index first
docker compose up --build        # API on http://localhost:8000
```

## 📁 Project structure

```
├── ui.py                  # Streamlit app (ChatGPT-style UI, demo mode)
├── app/
│   ├── rag.py             # router, hybrid retrieval + rerank, answering, overviews
│   ├── embed.py           # embedding model + cross-encoder (lazy loaded)
│   ├── utils.py           # pure helpers (chunking, language, intent detection, RRF, limiter)
│   ├── ingest.py          # indexing + delete
│   ├── demo.py            # demo-mode helpers
│   ├── config.py          # environment-based settings
│   └── main.py            # FastAPI service
├── evaluation/            # benchmark, MLflow logging, ablation script
├── sample_docs/           # documents used by the public demo
├── docs/                  # screenshots, deployment guide
├── tests/                 # unit tests (run in CI)
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml
```

## 🧩 Design decisions

- **Hybrid search + rerank.** Embeddings catch meaning, BM25 catches exact terms like `28.4 BLEU` or `Vcc`; RRF merges
  the rankings without tuning weights, and a cross-encoder re-scores the top candidates with the question in view.
- **Two model tiers.** A small model handles routing, rewriting and summaries; an optional stronger model writes the
  final answer. This keeps free-tier quota usable while improving the part users read.
- **One LLM call per normal question.** The answer prompt itself replies "I don't know" when the passages lack the
  answer, so a separate relevance-grading call is unnecessary. Only a failed first search triggers a retry.
- **Heuristics before LLM calls.** Regex routers handle small talk, "shorter/translate" requests, library questions and
  file names for free; the LLM router only runs for ambiguous follow-ups.
- **Honest failure modes.** Unreadable files are reported instead of silently skipped, questions about your own files
  never get a made-up general-knowledge answer, and any fallback answer is labelled ⚠️.
- **Safe public demo.** Demo mode isolates visitors (no shared chats or files) and caps usage so an API key cannot be drained.

## ⚠️ Limitations & roadmap

- Scanned / image-only PDFs have no extractable text (OCR is not included yet).
- The ⚠️ general-knowledge fallback comes from the LLM itself and can be wrong — switch it off in **Settings**.
- Free LLM tiers have rate limits.

**Roadmap:** OCR for scanned files · streaming answers · claim-level answer verification · per-user storage for a
multi-user deployment.

## 🤝 Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Fork → branch → pull request.

## 📄 License

MIT — see [LICENSE](LICENSE).

## 👤 Author

**Mazen Emad Fawzy** — AI Engineer · Cairo, Egypt · [GitHub](https://github.com/MAZE-N01)

⭐ If you found this useful, consider starring the repo!
