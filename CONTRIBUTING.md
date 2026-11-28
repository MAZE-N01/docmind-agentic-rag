# Contributing to DocMind

Thanks for your interest! Here is the short version.

## Setup
```bash
git clone https://github.com/<you>/docmind-agentic-rag.git     # your fork
cd docmind-agentic-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                                           # add your API key
pytest -q
```

## Workflow
1. **Fork** the repo and create a branch: `git switch -c feat/short-description`
2. Make your change and add/adjust tests in `tests/` when it touches `app/utils.py` or routing logic.
3. Run `pytest -q` — CI runs the same command.
4. Commit using [Conventional Commits](https://www.conventionalcommits.org): `feat:`, `fix:`, `docs:`, `refactor:`, `test:`.
5. Push and open a **Pull Request** against `main` describing *what* and *why*.

## Ideas that would help
OCR for scanned PDFs · streaming answers · a bigger evaluation set · more languages · UI polish.

Please never commit API keys, `.env`, personal documents or `chroma_db/`.
