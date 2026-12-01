"""Tests for the evaluation helpers (pure Python, no models or API needed)."""
from evaluation.metrics import group_of, markdown_report, matches, percentile, summarize, wilson


def test_bare_numbers_must_be_whole_numbers():
    assert matches("The beam size was 4 and the length penalty 0.6.", ["4", "four"])
    assert not matches("The training set has 4.5 million pairs.", ["4", "four"])
    assert not matches("The inner layer has 2048 dimensions.", ["4"])
    assert not matches("It reaches 28.4 BLEU.", ["4"])


def test_numbers_and_words_still_match():
    assert matches("It uses h = 8.", ["8"])
    assert matches("37,000 tokens", ["37000", "37,000"])
    assert matches("The Adam optimizer", ["adam"])
    assert matches("The paper reports 41.8 BLEU", ["41.8", "41.0"])
    assert matches("٨ رؤوس", ["8", "٨"])
    assert not matches("a value of 0.6", ["6"])


def test_wilson_interval():
    lo, hi = wilson(34, 35)
    assert 0.85 < lo < 0.86 and hi > 0.99
    assert wilson(0, 0) == (0.0, 0.0)
    lo, hi = wilson(35, 35)
    assert hi == 1.0 and lo < 0.95


def test_percentile():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([], 0.9) == 0.0


def test_group_of():
    assert group_of({"question": "What is attention?"}) == "english"
    assert group_of({"question": "كم عدد الرؤوس؟"}) == "arabic"
    assert group_of({"question": "Capital of France?", "unanswerable": True}) == "unanswerable"


ROWS = [
    {"q": "a", "group": "english", "retrieval_hit": True, "rank": 1, "answer_correct": True, "latency_s": 2.0, "wait_s": 0.5},
    {"q": "b", "group": "english", "retrieval_hit": True, "rank": 2, "answer_correct": False, "latency_s": 4.0, "wait_s": 0.0},
    {"q": "c", "group": "arabic", "retrieval_hit": False, "rank": 0, "answer_correct": False, "latency_s": 6.0, "wait_s": 1.0},
    {"q": "d", "group": "unanswerable", "refused_correctly": True, "latency_s": 1.0, "wait_s": 0.0},
    {"q": "e", "group": "unanswerable", "error": "rate_limited"},
]


def test_summarize():
    s = summarize(ROWS)
    assert s["errors"] == 1
    assert (s["retrieval"]["k"], s["retrieval"]["n"]) == (2, 3)
    assert (s["answer"]["k"], s["answer"]["n"]) == (1, 3)
    assert (s["refusal"]["k"], s["refusal"]["n"]) == (1, 1)
    assert abs(s["mrr"] - (1 + 0.5 + 0) / 3) < 1e-9
    assert s["by_group"]["arabic"]["retrieval"]["k"] == 0
    assert abs(s["latency"]["mean"] - 3.25) < 1e-9
    assert abs(s["latency"]["mean_without_rate_limit_waits"] - 2.875) < 1e-9


def test_report_lists_failures():
    qa = [{"question": "b", "keywords": ["x"]}, {"question": "c", "keywords": ["y"]}]
    report = markdown_report(summarize(ROWS), ROWS, {"k": 4}, qa)
    assert "Failed questions (2)" in report and "**b**" in report and "**c**" in report
    assert "Evaluation results" in report
