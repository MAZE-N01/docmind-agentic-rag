"""Pure helpers for the evaluation: answer matching, confidence intervals, summary and report.

No heavy imports, so they are unit-tested in CI (tests/test_evaluation.py).
"""
import math
import re

from app.utils import has_arabic, normalize_numbers

_BARE_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def matches(text: str, keywords: list[str]) -> bool:
    """True if any keyword occurs in `text`.

    A bare number such as "4" only counts when it is a whole number in the text. "4" must not match
    "4.5", "2048" or "28.4", which is what a plain substring test would accept.
    """
    t = normalize_numbers(text).lower()
    for kw in keywords:
        k = normalize_numbers(kw).lower()
        if _BARE_NUMBER.fullmatch(k):
            if re.search(rf"(?<![\d.]){re.escape(k)}(?!\d|\.\d)", t):
                return True
        elif k in t:
            return True
    return False


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n (sensible for small n, unlike mean +- sd)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def group_of(item: dict) -> str:
    if item.get("unanswerable"):
        return "unanswerable"
    return "arabic" if has_arabic(item["question"]) else "english"


def rate(rows: list[dict], key: str) -> dict:
    """Success rate of a boolean field over the rows that have it, with its 95% interval."""
    vals = [bool(r[key]) for r in rows if r.get(key) is not None]
    k, n = sum(vals), len(vals)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "lo": lo, "hi": hi}


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error")]
    ans = [r for r in ok if r["group"] != "unanswerable"]
    unans = [r for r in ok if r["group"] == "unanswerable"]
    ranks = [r["rank"] for r in ans if r.get("rank") is not None]
    lat = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
    wait = [r.get("wait_s", 0.0) for r in ok if r.get("latency_s") is not None]
    return {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "retrieval": rate(ans, "retrieval_hit"),
        "answer": rate(ans, "answer_correct"),
        "refusal": rate(unans, "refused_correctly"),
        "mrr": (sum(1 / r if r else 0.0 for r in ranks) / len(ranks)) if ranks else None,
        "by_group": {g: {"retrieval": rate([r for r in ans if r["group"] == g], "retrieval_hit"),
                         "answer": rate([r for r in ans if r["group"] == g], "answer_correct")}
                     for g in ("english", "arabic")},
        "latency": {"mean": sum(lat) / len(lat) if lat else 0.0, "p50": percentile(lat, 0.5),
                    "p90": percentile(lat, 0.9),
                    "mean_without_rate_limit_waits": (sum(lat) - sum(wait)) / len(lat) if lat else 0.0},
    }


def _pct(r: dict) -> str:
    if r["rate"] is None:
        return "n/a"
    return f"{r['rate'] * 100:.1f}% ({r['k']}/{r['n']}), 95% CI {r['lo'] * 100:.0f}-{r['hi'] * 100:.0f}%"


def markdown_report(summary: dict, rows: list[dict], settings: dict, qa: list[dict]) -> str:
    """A short results page that can be pasted into the README or kept in evaluation/results/."""
    by_q = {item["question"]: item for item in qa}
    s = summary
    lines = ["# Evaluation results", "",
             "Settings: " + ", ".join(f"`{k}={v}`" for k, v in settings.items()), "",
             "| Metric | Result |", "|---|---|",
             f"| Right passage in the top-k | {_pct(s['retrieval'])} |"]
    if s["mrr"] is not None:
        lines.append(f"| Mean reciprocal rank of the right passage | {s['mrr']:.2f} |")
    if s["answer"]["n"]:
        lines.append(f"| Correct answer | {_pct(s['answer'])} |")
    if s["refusal"]["n"]:
        lines.append(f"| Refused an unanswerable question | {_pct(s['refusal'])} |")
    g = s["by_group"]
    for name in ("english", "arabic"):
        if g[name]["retrieval"]["n"]:
            ans = f", answer {_pct(g[name]['answer'])}" if g[name]["answer"]["n"] else ""
            lines.append(f"| {name.capitalize()} questions | retrieval {_pct(g[name]['retrieval'])}{ans} |")
    lat = s["latency"]
    if lat["p50"]:
        lines.append(f"| Time per question | median {lat['p50']:.1f}s, 90th percentile {lat['p90']:.1f}s "
                     f"(mean {lat['mean_without_rate_limit_waits']:.1f}s without rate-limit waits) |")
    if s["errors"]:
        lines.append(f"| Questions that failed (rate limit), excluded above | {s['errors']} |")
    fails = [r for r in rows if not r.get("error") and (r.get("retrieval_hit") is False
                                                          or r.get("answer_correct") is False
                                                          or r.get("refused_correctly") is False)]
    lines += ["", f"## Failed questions ({len(fails)})", ""]
    if not fails:
        lines.append("None.")
    for r in fails:
        item = by_q.get(r["q"], {})
        kind = ("did not retrieve the passage" if r.get("retrieval_hit") is False
                else "answered wrongly" if r.get("answer_correct") is False else "should have refused")
        expected = ", ".join(item.get("keywords", [])) or "-"
        lines.append(f"- **{r['q']}** ({kind}). Expected one of: {expected}. Got: "
                     f"{r.get('answer', '')[:140].replace(chr(10), ' ')}")
    lines += ["", "Matching is by keyword, so a correct answer worded differently can be marked wrong. "
              "The test set is small, which is why the intervals are wide.", ""]
    return "\n".join(lines)
