"""Index documents:  python -m app.ingest [--reset]"""
import shutil
import sys
from pathlib import Path

from pypdf import PdfReader

from . import config
from .utils import chunk_words


def read_units(path: Path):
    if path.suffix.lower() == ".pdf":
        for n, page in enumerate(PdfReader(str(path)).pages, 1):
            yield n, page.extract_text() or ""
    else:
        yield 1, path.read_text(encoding="utf-8", errors="ignore")


def index_documents() -> dict[str, int]:
    """Index every file in DOCS_DIR. Returns {file name: number of chunks}."""
    from .rag import get_collection

    ids, docs, metas, counts = [], [], [], {}
    for path in sorted(Path(config.DOCS_DIR).glob("**/*")):
        if path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        before = len(ids)
        for page, text in read_units(path):
            for i, chunk in enumerate(chunk_words(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
                ids.append(f"{path.name}-{page}-{i}")
                docs.append(chunk)
                metas.append({"source": path.name, "page": page})
        counts[path.name] = len(ids) - before
    if ids:
        col = get_collection()
        for s in range(0, len(ids), 256):
            col.upsert(ids=ids[s:s + 256], documents=docs[s:s + 256], metadatas=metas[s:s + 256])
    return counts

def delete_document(name: str) -> None:
    """Remove a file from disk, from the search index, and its cached summary."""
    from .rag import get_collection

    name = Path(name).name
    get_collection().delete(where={"source": name})
    (Path(config.DOCS_DIR) / name).unlink(missing_ok=True)
    (Path(config.CACHE_DIR) / f"{name}.json").unlink(missing_ok=True)

def main():
    if "--reset" in sys.argv:
        shutil.rmtree(config.CHROMA_DIR, ignore_errors=True)
    counts = index_documents()
    if not counts:
        print(f"No documents found in {config.DOCS_DIR}.")
        return
    print(f"Indexed {sum(counts.values())} chunks from {len(counts)} file(s):")
    for name, n in counts.items():
        print(f"  {name}: {n} chunks" + ("   <-- little/no readable text (scanned?)" if n < 3 else ""))


if __name__ == "__main__":
    main()
