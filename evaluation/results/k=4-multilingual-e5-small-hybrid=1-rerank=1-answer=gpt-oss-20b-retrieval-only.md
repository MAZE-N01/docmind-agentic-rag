# Evaluation results

Settings: `k=4`, `embedder=multilingual-e5-small`, `hybrid=1`, `rerank=1`, `llm=gpt-oss-20b`, `answer_model=gpt-oss-20b`, `questions=50`

| Metric | Result |
|---|---|
| Right passage in the top-k | 97.1% (34/35), 95% CI 85-99% |
| Mean reciprocal rank of the right passage | 0.87 |
| English questions | retrieval 96.9% (31/32), 95% CI 84-99% |
| Arabic questions | retrieval 100.0% (3/3), 95% CI 44-100% |
| Time per question | median 0.6s, 90th percentile 0.9s (mean 1.1s without rate-limit waits) |

## Failed questions (1)

- **What is the model dimension d_model used in the base Transformer?** (did not retrieve the passage). Expected one of: 512. Got: 

Matching is by keyword, so a correct answer worded differently can be marked wrong. The test set is small, which is why the intervals are wide.
