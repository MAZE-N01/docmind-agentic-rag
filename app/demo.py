"""Public-demo helpers (DEMO_MODE=1): sample documents and a daily question budget."""
import shutil
from pathlib import Path

from . import config
from .utils import DailyLimiter

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"
_limiter = DailyLimiter(config.DEMO_DAILY_LIMIT)


def allow_global() -> bool:
    """True while today's shared question budget is not used up."""
    return _limiter.allow()


def ensure_demo_docs() -> None:
    """Copy the bundled sample documents in if the document folder is empty."""
    docs = Path(config.DOCS_DIR)
    docs.mkdir(parents=True, exist_ok=True)
    if any(p.suffix.lower() in {".pdf", ".txt", ".md"} for p in docs.glob("*")):
        return
    for src in SAMPLE_DIR.glob("*.md"):
        shutil.copy(src, docs / src.name)
