"""Evaluate the RAG pipeline and log to MLflow:
   python -m evaluation.evaluate --k 4
"""
import argparse
import json
import time

import mlflow

from app import config
from app.ingest import index_documents
from app.rag import ask, get_collection, retrieve, to_search_query
from app.utils import normalize_numbers


def has_any(text: str, keywords: list[str]) -> bool:
    t = normalize_numbers(text).lower()
    return any(normalize_numbers(k).lower() in t for k in keywords)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--qa", default="evaluation/qa.json")
    args = p.parse_args()

    if not get_collection().count():  # e.g. first run with a different embedding model
        print("Building the index...")
        index_documents()

    with open(args.qa, encoding="utf-8") as f:
        qa = json.load(f)

    rows, lat = [], []
    hits = correct = refused = n_ans = n_unans = 0

    for item in qa:
        t0 = time.time()
        res = ask(item["question"], args.k, allow_guess=False)  # grounded pipeline only
        lat.append(time.time() - t0)

        if item.get("unanswerable"):
            n_unans += 1
            ok = bool(res.get("refused"))
            refused += ok
            rows.append({"q": item["question"], "refused_correctly": ok, "answer": res["answer"]})
        else:
            n_ans += 1
            chunks = retrieve(to_search_query(item["question"]), args.k)  # same query translation the app does
            hit = any(has_any(c["text"], item.get("retrieval_keywords", item["keywords"])) for c in chunks)
            ok = has_any(res["answer"], item["keywords"])
            hits += hit
            correct += ok
            rows.append({"q": item["question"], "retrieval_hit": hit, "answer_correct": ok,
                         "attempts": len(res["trace"]), "answer": res["answer"]})

    metrics = {
        "retrieval_hit_rate": hits / max(n_ans, 1),
        "answer_accuracy": correct / max(n_ans, 1),
        "refusal_accuracy": refused / max(n_unans, 1),
        "avg_latency_s": sum(lat) / len(lat),
    }

    mlflow.set_experiment("docmind-rag")
    with mlflow.start_run(run_name=f"k={args.k}-hybrid={int(config.HYBRID)}-rerank={int(config.RERANK)}"):
        mlflow.log_params({"k": args.k, "chunk_size": config.CHUNK_SIZE,
                           "chunk_overlap": config.CHUNK_OVERLAP, "llm": config.LLM_MODEL,
                           "embedder": config.EMBED_MODEL, "max_retries": config.MAX_RETRIES, "hybrid": config.HYBRID, "rerank": config.RERANK,
                           "answer_model": config.ANSWER_MODEL or config.LLM_MODEL})
        mlflow.log_metrics(metrics)
        mlflow.log_dict(rows, "results.json")

    for r in rows:
        if r.get("retrieval_hit") is False or r.get("answer_correct") is False or r.get("refused_correctly") is False:
            kind = "retrieval" if r.get("retrieval_hit") is False else "answer"
            print("FAILED (" + kind + "):", r["q"], "->", r["answer"][:100].replace("\n", " ").encode("ascii", "replace").decode())
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
