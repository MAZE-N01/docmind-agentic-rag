import logging
import secrets

from fastapi import Depends, FastAPI, Header, HTTPException
from openai import RateLimitError
from pydantic import BaseModel, Field

from . import config
from .rag import ask
from .utils import DailyLimiter

log = logging.getLogger("docmind.api")
app = FastAPI(title="DocMind - Agentic RAG API", version="1.1.0")
_limiter = DailyLimiter(config.API_DAILY_LIMIT) if config.API_DAILY_LIMIT > 0 else None


class Question(BaseModel):
    question: str = Field(..., min_length=3)
    k: int | None = Field(None, ge=1, le=20)


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    """If API_KEY is set, every /ask call must send it as the X-API-Key header."""
    if config.API_KEY and not secrets.compare_digest(x_api_key or "", config.API_KEY):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", dependencies=[Depends(require_key)])
def ask_endpoint(body: Question):
    if _limiter is not None and not _limiter.allow():
        raise HTTPException(status_code=429, detail="Daily question limit reached")
    try:
        return ask(body.question, body.k)
    except RateLimitError:
        raise HTTPException(status_code=429, detail="The language model is rate-limited right now. Try again in a minute.")
    except Exception:
        log.exception("ask() failed")  # details go to the server log, not to the client
        raise HTTPException(status_code=500, detail="Internal error while answering. Check the server logs.")
