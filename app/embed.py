"""Embedding model + cross-encoder reranker, loaded lazily (once) so the UI starts fast."""
import threading
from functools import lru_cache

from . import config
from .utils import with_prefix

_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL, max_length=512)


def _encode(texts: list[str], kind: str) -> list[list[float]]:
    with _LOCK:
        model = _embedder()
    vecs = model.encode([with_prefix(config.EMBED_MODEL, t, kind) for t in texts],
                        normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    return vecs.tolist()


def embed_passages(texts: list[str]) -> list[list[float]]:
    return _encode(texts, "passage")


def embed_query(text: str) -> list[float]:
    return _encode([text], "query")[0]


def rerank(query: str, texts: list[str]) -> list[float]:
    """Relevance score for each passage (higher = better)."""
    if not texts:
        return []
    with _LOCK:
        model = _reranker()
    return [float(s) for s in model.predict([(query, t) for t in texts], show_progress_bar=False)]


def warm() -> None:
    """Preload the models (called from a background thread at app start)."""
    with _LOCK:
        _embedder()
        if config.RERANK:
            _reranker()
