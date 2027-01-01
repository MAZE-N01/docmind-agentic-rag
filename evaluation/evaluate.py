"""Evaluate the RAG pipeline, log to MLflow and write a markdown report.

    python -m evaluation.evaluate --k 4
    python -m evaluation.evaluate --retrieval-only     # skips the answer LLM, so it uses almost no API quota
    python -m evaluation.evaluate --resume             # continue a run that stopped on a rate limit

Results go to evaluation/results/<run name>.json and .md (and latest.md).
"""
import argparse
import json
import re
import time
from pathlib import Path

import mlflow
from openai import RateLimitError

from app import config
from app.ingest import index_documents
from app.rag import ask, get_collection, retrieve, to_search_query
from app.utils import parse_retry_after

from evaluation.metrics import group_of, markdown_report, matches, summarize


def first_rank(chunks: list[dict], keywords: list[str]) -> int:
    """1-based position of the first retrieved chunk that contains the answer, 0 if none does."""
    for i, c in enumerate(chunks, 1):
        if matches(c["text"], keywords):
            return i
    return 0


def evaluate_one(item: dict, k: int, retrieval_only: bool) -> dict:
    row = {"q": item["question"], "group": group_of(item)}
    res = None
    t0 = time.time()
    if item.get("unanswerable"):
        if retrieval_only:
            return {**row, "skipped": True}
        res = ask(item["question"], k, allow_guess=False)  # grounded pipeline only
        row.update(refused_correctly=bool(res.get("refused")), answer=res["answer"])
    else:
        chunks = retrieve(to_search_query(item["question"]), k)  # same query translation the app does
        rank = first_rank(chunks, item.get("retrieval_keywords", item["keywords"]))
        row.update(retrieval_hit=rank > 0, rank=rank)
        if retrieval_only:
            row["answer"] = ""
        else:
            res = ask(item["question"], k, allow_guess=False)
            row.update(answer_correct=matches(res["answer"], item["keywords"]),
                       attempts=len(res["trace"]), answer=res["answer"])
    row["latency_s"] = round(time.time() - t0, 2)
    steps = ((res or {}).get("timings") or {}).get("steps", [])
    row["wait_s"] = round(sum(s["s"] for s in steps if s["step"] == "llm_rate_limited"), 2)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--qa", default="evaluation/qa.json")
    p.add_argument("--out", default="evaluation/results")
    p.add_argument("--retrieval-only", action="store_true", help="only measure retrieval (no answer LLM calls)")
    p.add_argument("--resume", action="store_true", help="skip questions already stored for this run")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (quick check)")
    args = p.parse_args()

    if not get_collection().count():  # e.g. first run with a different embedding model
        print("Building the index...")
        index_documents()

    qa = json.loads(Path(args.qa).read_text(encoding="utf-8"))
    if args.limit:
        qa = qa[:args.limit]

    run_name = (f"k={args.k}-{config.EMBED_MODEL.split('/')[-1]}-hybrid={int(config.HYBRID)}-rerank={int(config.RERANK)}"
                f"-answer={(config.ANSWER_MODEL or config.LLM_MODEL).split('/')[-1]}"
                + ("-retrieval-only" if args.retrieval_only else ""))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w.=-]+", "_", run_name)
    rows_path = out_dir / f"{stem}.json"

    rows = json.loads(rows_path.read_text(encoding="utf-8")) if args.resume and rows_path.exists() else []
    done = {r["q"] for r in rows if not r.get("error")}
    rows = [r for r in rows if r["q"] in done]

    stopped = False
    for i, item in enumerate(qa, 1):
        if item["question"] in done:
            continue
        for attempt in range(3):
            try:
                row = evaluate_one(item, args.k, args.retrieval_only)
                break
            except RateLimitError as e:
                wait = parse_retry_after(str(e))
                if wait is not None and wait <= 120 and attempt < 2:
                    print(f"  rate limited, waiting {wait:.0f}s ...")
                    time.sleep(wait + 1)
                    continue
                row = {"q": item["question"], "group": group_of(item), "error": "rate_limited"}
                stopped = wait is None or wait > 120  # daily limit: more questions would only fail too
                break
        if row.get("skipped"):
            continue
        rows.append(row)
        rows_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")  # keep partial work
        print(f"[{i}/{len(qa)}] {'ERR' if row.get('error') else 'ok '} {item['question'][:70].encode('ascii', 'replace').decode()}")
        if stopped:
            print("Stopped: the API's daily limit is reached. Run again later with --resume.")
            break

    summary = summarize(rows)
    settings = {"k": args.k, "embedder": config.EMBED_MODEL.split("/")[-1], "hybrid": int(config.HYBRID),
                "rerank": int(config.RERANK), "llm": config.LLM_MODEL.split("/")[-1],
                "answer_model": (config.ANSWER_MODEL or config.LLM_MODEL).split("/")[-1],
                "questions": len(qa)}
    report = markdown_report(summary, rows, settings, qa)
    (out_dir / f"{stem}.md").write_text(report, encoding="utf-8")
    (out_dir / "latest.md").write_text(report, encoding="utf-8")

    metrics = {"retrieval_hit_rate": summary["retrieval"]["rate"] or 0.0,
               "retrieval_ci_low": summary["retrieval"]["lo"], "retrieval_ci_high": summary["retrieval"]["hi"],
               "avg_latency_s": summary["latency"]["mean"], "latency_p50_s": summary["latency"]["p50"],
               "latency_p90_s": summary["latency"]["p90"], "failed_questions": float(summary["errors"])}
    if summary["mrr"] is not None:
        metrics["mrr"] = summary["mrr"]
    if summary["answer"]["n"]:
        metrics.update(answer_accuracy=summary["answer"]["rate"], answer_ci_low=summary["answer"]["lo"],
                       answer_ci_high=summary["answer"]["hi"])
    if summary["refusal"]["n"]:
        metrics["refusal_accuracy"] = summary["refusal"]["rate"]

    mlflow.set_experiment("docmind-rag")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({"k": args.k, "chunk_size": config.CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP,
                           "llm": config.LLM_MODEL, "embedder": config.EMBED_MODEL, "max_retries": config.MAX_RETRIES,
                           "hybrid": config.HYBRID, "rerank": config.RERANK,
                           "answer_model": config.ANSWER_MODEL or config.LLM_MODEL,
                           "retrieval_only": args.retrieval_only, "matcher": "whole-number-v2"})
        mlflow.log_metrics(metrics)
        mlflow.log_dict(rows, "results.json")
        mlflow.log_text(report, "report.md")

    print()
    print(report)
    print(f"Saved: {out_dir / (stem + '.md')}  (also {out_dir / 'latest.md'})")


if __name__ == "__main__":
    main()
