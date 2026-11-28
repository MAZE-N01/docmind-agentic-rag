from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .rag import ask

app = FastAPI(title="DocMind - Agentic RAG API", version="1.0.0")


class Question(BaseModel):
    question: str = Field(..., min_length=3)
    k: int | None = Field(None, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask_endpoint(body: Question):
    try:
        return ask(body.question, body.k)
    except Exception as e:  # surface LLM / index errors clearly
        raise HTTPException(status_code=500, detail=str(e))
