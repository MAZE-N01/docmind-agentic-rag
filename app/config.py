import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM (any OpenAI-compatible API) ---
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")            # routing, rewriting, summaries
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "") or None                 # optional stronger model for final answers
ARABIC_MODEL = os.getenv("ARABIC_MODEL", "") or None                 # optional model for Arabic answers

# --- retrieval models ---
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
RERANK = os.getenv("RERANK", "1") == "1"                             # cross-encoder reranking
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
HYBRID = os.getenv("HYBRID", "1") == "1"                             # BM25 + dense retrieval

# --- data ---
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
DOCS_DIR = os.getenv("DOCS_DIR", "data/docs")
CACHE_DIR = os.getenv("CACHE_DIR", "data/cache")                     # cached document overviews

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "200"))                     # words per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "1"))                     # query-expansion retries

# --- public demo mode (see docs/DEPLOY.md) ---
DEMO_MODE = os.getenv("DEMO_MODE", "0") == "1"
DEMO_SESSION_LIMIT = int(os.getenv("DEMO_SESSION_LIMIT", "15"))      # questions per visitor session
DEMO_DAILY_LIMIT = int(os.getenv("DEMO_DAILY_LIMIT", "300"))         # questions per day, all visitors
DEMO_VISITOR_LIMIT = int(os.getenv("DEMO_VISITOR_LIMIT", "40"))      # questions per day per visitor IP (a page refresh cannot reset it)

# --- REST API (app/main.py) ---
API_KEY = os.getenv("API_KEY", "")                                   # if set, clients must send it as the X-API-Key header
API_DAILY_LIMIT = int(os.getenv("API_DAILY_LIMIT", "0"))             # questions per day for the API (0 = unlimited)

RATE_LIMIT_MAX_WAIT = float(os.getenv("RATE_LIMIT_MAX_WAIT", "20"))  # wait this long (s) for a short rate limit, then give up
MODEL_FALLBACK = os.getenv("MODEL_FALLBACK", "1") == "1"             # use LLM_MODEL if another model is rate-limited
