<div align="center">

# DocMind

A chat app for your own documents. Ask a question about your PDFs and it answers from their text, shows the pages it used, and says so when the documents don't contain the answer.

![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/vector%20DB-ChromaDB-5A67D8)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![CI](https://github.com/MAZE-N01/docmind-agentic-rag/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="docs/screenshots/chat.png" alt="DocMind chat" width="85%">

</div>

## Features

- Upload PDF, TXT or Markdown files and chat with them in English or Arabic.
- Search mixes embeddings with BM25 keyword search (merged with Reciprocal Rank Fusion), then a cross-encoder reranks the results.
- Answers have numbered citations. Click one to open the exact PDF page.
- If the first search finds nothing, it retries with reworded queries. Any general-knowledge guess is clearly marked, and you can turn guesses off.
- Understands follow-ups such as "make it shorter" or "and in Arabic?", and can summarize each file or write quiz questions from your files.
- Keeps several saved chats, and has a demo mode with usage limits, a REST API, Docker support and unit tests that run in CI.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.png">
  <img src="docs/architecture.png" alt="How DocMind handles a message" width="560">
</picture>

Simple messages (small talk, rewriting the last answer, listing files) are handled by rules, without searching. A question goes through hybrid search, reranking and an LLM answer. If the answer is "I don't know", the question is reworded and searched once more.

## Quick start

```bash
git clone https://github.com/MAZE-N01/docmind-agentic-rag.git
cd docmind-agentic-rag
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                  # Windows: copy .env.example .env
# put your API key in .env (a free one: https://console.groq.com/keys)
streamlit run ui.py
```

The first start downloads the search models (about 600 MB, once). Add files with **Upload files** in the sidebar, or put them in `data/docs/` and run `python -m app.ingest --reset`.

Things to try: `what are all my files about?`, `make 5 quiz questions from my files` then `now answer them`, `لخص ملفاتي بالعربي`, `make it shorter`.

## Benchmark

Retrieval quality on 35 answerable questions about the "Attention Is All You Need" paper (the 15 unanswerable questions are not part of this test). Measured with `k=4`, no answer model involved.

| Setup | Right passage in top 4 | MRR | Median time per question |
|---|---|---|---|
| MiniLM, dense only | 94.3% (33/35) | 0.81 | 0.0 s |
| multilingual-e5, dense only | 97.1% (34/35) | 0.81 | 0.0 s |
| multilingual-e5 + BM25 | 97.1% (34/35) | 0.79 | 0.0 s |
| multilingual-e5 + BM25 + reranker (default) | 97.1% (34/35) | **0.87** | 0.6 s |

MRR is the average of 1 / (position of the first correct passage), so higher means the right passage is ranked nearer the top. All setups found the right passage for the 3 Arabic questions.

Answer quality for the default setup (multilingual-e5 + BM25 + reranker), using the answer model `gpt-oss-20b` on the same paper:

| Metric | Result |
|---|---|
| Correct answers (35 answerable questions) | 97.1% (34/35), 95% CI 85-99% |
| Said "I don't know" on unanswerable questions | 100% (10/10) |
| English / Arabic answers correct | 31/32 and 3/3 |
| Median time per question | 11.1 s (includes the answer model) |

The free API's daily limit stopped this run after 45 of the 50 questions, so only 10 of the 15 unanswerable questions are counted.

What this shows: the multilingual model and the reranker put the right passage higher in the list, at a cost of about half a second per question. What it does not show: the hit-rate differences are one question each, and 35 questions is a small test, so they are within noise.

Reproduce it with `.\evaluation\run_retrieval_ablation.ps1` (needs the paper PDF in `data/docs`). Full reports are in [`evaluation/results/`](evaluation/results/).

## Settings

Set these as environment variables or in `.env` (see `.env.example` for all of them).

| Variable | Default | Description |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY` | Groq | Any OpenAI-compatible provider (Groq, OpenAI, Ollama, ...) |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Model for routing, rewriting and summaries |
| `ANSWER_MODEL` | same as `LLM_MODEL` | Optional stronger model for the final answer |
| `EMBED_MODEL` | `intfloat/multilingual-e5-small` | Embedding model |
| `RERANK`, `HYBRID` | `1`, `1` | Turn the reranker and BM25 search on or off |
| `TOP_K` | `4` | Passages given to the model per question |
| `DEMO_MODE` | `0` | `1` runs a public demo with sample files and limits ([deploy guide](docs/DEPLOY.md)) |

## REST API and Docker

```bash
uvicorn app.main:app --reload      # docs at http://localhost:8000/docs
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "What is multi-head attention?"}'

python -m app.ingest && docker compose up --build
```

Set `API_KEY` to require an `X-API-Key` header, and `API_DAILY_LIMIT` to cap questions per day.

## Project layout

```
ui.py            Streamlit app
app/rag.py       router, search, reranking, answering, quiz, overviews
app/utils.py     helpers: chunking, language and intent detection, RRF, limits
app/embed.py     embedding model and cross-encoder
app/ingest.py    indexing and deleting files
app/main.py      FastAPI service
evaluation/      benchmark and ablation scripts
tests/           unit tests
```

## License

MIT, see [LICENSE](LICENSE). Made by Mazen Emad Fawzy ([GitHub](https://github.com/MAZE-N01)).
