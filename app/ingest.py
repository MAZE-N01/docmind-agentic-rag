"""Index documents:  python -m app.ingest [--reset]"""
import shutil
import sys
from pathlib import Path

from pypdf import PdfReader

from . import config, embed
from .utils import chunk_words


def read_units(path: Path):
    if path.suffix.lower() == ".pdf":
        for n, page in enumerate(PdfReader(str(path)).pages, 1):
            yield n, page.extract_text() or ""
    else:
        yield 1, path.read_text(encoding="utf-8", errors="ignore")


def index_documents(only: list[str] | None = None) -> dict[str, int]:
    """Index every file in DOCS_DIR (or just the names in `only`). Returns {file name: number of chunks}."""
    from .rag import bump_index, get_collection

    ids, docs, metas, counts = [], [], [], {}
    for path in sorted(Path(config.DOCS_DIR).glob("*")):  # same (non-recursive) view as the library list in the UI
        if path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        if only is not None and path.name not in only:
            continue
        before = len(ids)
        for page, text in read_units(path):
            for i, chunk in enumerate(chunk_words(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
                ids.append(f"{path.name}-{page}-{i}")
                docs.append(chunk)
                metas.append({"source": path.name, "page": page})
        counts[path.name] = len(ids) - before
    col = get_collection()
    for name in counts:  # re-indexing a file replaces its old chunks (no stale leftovers)
        col.delete(where={"source": name})
    if ids:
        for s in range(0, len(ids), 64):
            batch = docs[s:s + 64]
            col.upsert(ids=ids[s:s + 64], documents=batch, metadatas=metas[s:s + 64],
                       embeddings=embed.embed_passages(batch))
    bump_index()
    return counts


def remove_from_index(name: str) -> None:
    """Forget a file's chunks and cached summary (the file itself stays on disk)."""
    from .rag import bump_index, get_collection

    name = Path(name).name
    get_collection().delete(where={"source": name})
    (Path(config.CACHE_DIR) / f"{name}.json").unlink(missing_ok=True)
    bump_index()


def delete_document(name: str) -> None:
    """Remove a file from disk, from the search index, and its cached summary."""
    name = Path(name).name
    remove_from_index(name)
    (Path(config.DOCS_DIR) / name).unlink(missing_ok=True)


def add_uploaded(files) -> dict:
    """Save uploaded files (objects with .name and .getvalue()); index only what is new or changed."""
    docs_dir = Path(config.DOCS_DIR)
    docs_dir.mkdir(parents=True, exist_ok=True)
    new, replaced, same = [], [], []
    for f in files:
        name = Path(f.name).name
        dest, data = docs_dir / name, f.getvalue()
        if dest.exists():
            if dest.read_bytes() == data:
                same.append(name)
                continue
            remove_from_index(name)
            replaced.append(name)
        else:
            new.append(name)
        dest.write_bytes(data)
    counts = index_documents(only=new + replaced) if (new or replaced) else {}
    return {"new": new, "replaced": replaced, "same": same, "counts": counts}


def main():
    if "--reset" in sys.argv:
        shutil.rmtree(config.CHROMA_DIR, ignore_errors=True)
    counts = index_documents()
    if not counts:
        print(f"No documents found in {config.DOCS_DIR}.")
        return
    print(f"Indexed {sum(counts.values())} chunks from {len(counts)} file(s):")
    for name, n in counts.items():
        print(f"  {name}: {n} chunks" + ("   <-- little/no readable text (scanned?)" if n == 0 else ""))


if __name__ == "__main__":
    main()
