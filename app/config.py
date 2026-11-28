import os
from dotenv import load_dotenv

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
DOCS_DIR = os.getenv("DOCS_DIR", "data/docs")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "200"))      # words per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "1"))      # query-rewrite retries

HYBRID = os.getenv("HYBRID", "1") == "1"              # BM25 + dense retrieval
CACHE_DIR = os.getenv("CACHE_DIR", "data/cache")      # cached document overviews
ARABIC_MODEL = os.getenv("ARABIC_MODEL", "") or None   # optional: separate model for Arabic answers
