<div align="center">

# 📚 DocMind

**Chat with your documents. Every answer is cited, and DocMind says so when it doesn't know.**

Hybrid search · reranking · cited answers · English & Arabic

![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/vector%20DB-ChromaDB-5A67D8)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![CI](https://github.com/MAZE-N01/docmind-agentic-rag/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="docs/screenshots/chat.png" alt="DocMind chat" width="85%">

</div>

## What it does

Drop in PDFs, TXT or Markdown files and ask questions in a ChatGPT-style app.

- **Finds the right passage** with multilingual embeddings + BM25 keyword search, merged with Reciprocal Rank Fusion and re-scored by a cross-encoder.
- **Cites its sources.** Click a citation to open the exact PDF page next to the chat.
- **Stays honest.** It answers only from your files, retries with reworded queries, and clearly marks any general-knowledge guess (you can switch guesses off).
- **Understands the conversation.** Small talk, "make it shorter", "and in Arabic?", follow-ups, "what are my files about?" and "make 5 quiz questions" are handled by cheap rules first, so most questions cost one LLM call.
- **Speaks English and Arabic**, including Arabic answers rendered right-to-left.
- **Is a real app:** multiple saved chats, upload by drag and drop, per-file summaries, a safe public demo mode, a REST API, Docker and CI with 70+ unit tests.

## Results

43 questions about the *Attention Is All You Need* paper: 35 it can answer (32 English, 3 Arabic) and 8 it cannot. Every run is logged to MLflow.

| Setup | Right passage found | Correct answer | Refused the unanswerable |
|---|---|---|---|
| Multilingual-e5 + BM25 | 97.1% (34/35) | 94.3% (33/35) | 100% (8/8) |
| + cross-encoder reranker | 100% (35/35) | 97.1% (34/35) | 100% (8/8) |
| + stronger answer model (`gpt-oss-120b`) | 100% (35/35) | 100% (35/35) | 100% (8/8) |

<!-- add the MiniLM baseline row here after re-running run_ablation.ps1 -->

Each step helped: the reranker fixed the one retrieval miss, and the larger answer model fixed the last wrong answer. These are keyword-matched scores on a single paper, so treat them as a sanity check rather than a leaderboard. Reproduce them with `.\evaluation\run_ablation.ps1` (needs the paper in `data/docs/`).

## How it works

<img src="docs/architecture.png" alt="DocMind architecture: a router sends each message to a quick reply or to the search pipeline" width="100%">

## Quick start

```bash
git clone https://github.com/MAZE-N01/docmind-agentic-rag.git
cd docmind-agentic-rag
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                  # Windows: copy .env.example .env
# paste your API key into .env (free key: https://console.groq.com/keys)
streamlit run ui.py
```

The first start downloads the retrieval models (about 600 MB, once). Then add files with the sidebar's **Upload files** button, or put them in `data/docs/` and run `python -m app.ingest --reset`.

**Try:** `what are all my files about?` · `make 5 quiz questions from my files` → `now answer them` · `لخص ملفاتي بالعربي` · `make it shorter`

## Settings

Everything is an environment variable (see `.env.example`).

| Variable | Default | What it does |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY` | Groq | Any OpenAI-compatible provider (Groq, OpenAI, Ollama, ...) |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Small model for routing, rewriting and summaries |
| `ANSWER_MODEL` | same as `LLM_MODEL` | Optional stronger model for the final answer |
| `EMBED_MODEL` | `intfloat/multilingual-e5-small` | Embedding model |
| `RERANK` / `HYBRID` | `1` / `1` | Cross-encoder reranking, BM25 + dense search |
| `TOP_K` | `4` | Passages given to the model per question |
| `DEMO_MODE` | `0` | `1` = public demo with sample files and usage limits ([deploy guide](docs/DEPLOY.md)) |

## API and Docker

```bash
uvicorn app.main:app --reload       # interactive docs at http://localhost:8000/docs
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "What is multi-head attention?"}'

python -m app.ingest && docker compose up --build    # or run the API in Docker
```

Set `API_KEY` to require an `X-API-Key` header, and `API_DAILY_LIMIT` to cap daily questions.

## Project layout

```
ui.py            Streamlit app
app/rag.py       router, retrieval, reranking, answering, quiz, overviews
app/utils.py     pure helpers: chunking, language and intent detection, RRF, limits
app/embed.py     embedding model and cross-encoder (loaded lazily)
app/ingest.py    indexing and deleting files
app/main.py      FastAPI service
evaluation/      benchmark, MLflow logging, ablation script
tests/           unit tests (run in CI)
```

## Limitations

- Scanned or image-only PDFs have no text to read (OCR is on the roadmap).
- A general-knowledge guess comes from the LLM itself and can be wrong. It is always marked, and you can turn it off in **Settings**.
- Free LLM tiers have rate limits; DocMind waits out short ones and tells you when a daily limit is hit.
- The built-in benchmark covers one paper. Larger and harder test sets are welcome.

**Roadmap:** OCR · streaming answers · claim-level answer checking · multi-user storage.

## Contributing and license

Pull requests are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md). MIT licensed, see [LICENSE](LICENSE).

Built by **Mazen Emad Fawzy**, AI engineer in Cairo, Egypt · [GitHub](https://github.com/MAZE-N01)
