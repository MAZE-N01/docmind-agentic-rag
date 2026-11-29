# Deploying the public demo (Streamlit Community Cloud)

The demo runs DocMind in **demo mode** (`DEMO_MODE=1`): bundled sample documents, no uploads or deletes,
chats are never saved or shared between visitors, and every visitor has a question limit.

## Steps

1. **Create a dedicated API key** for the demo at https://console.groq.com/keys (never reuse your personal key).
2. Open https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Fill in: **Repository** `MAZE-N01/docmind-agentic-rag` · **Branch** `main` · **Main file path** `ui.py`.
5. Open **Advanced settings**, choose **Python 3.11**, and paste this into **Secrets**:
   ```toml
   LLM_API_KEY = "paste-the-demo-key-here"
   LLM_MODEL = "openai/gpt-oss-20b"
   DEMO_MODE = "1"
   DEMO_SESSION_LIMIT = "15"
   DEMO_DAILY_LIMIT = "300"
   ```
6. Click **Deploy**. The first start takes several minutes (it installs dependencies and downloads the models).

## If the app runs out of memory
Add these two lines to **Secrets** (smaller, faster models) and reboot the app:
```toml
RERANK = "0"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

## Notes
- The free tier can put idle apps to sleep; the first visitor after a sleep waits for a restart.
- Limits are per visitor session and per day across all visitors, so one person cannot use up your API quota.
- Change the limits with `DEMO_SESSION_LIMIT` and `DEMO_DAILY_LIMIT`.
