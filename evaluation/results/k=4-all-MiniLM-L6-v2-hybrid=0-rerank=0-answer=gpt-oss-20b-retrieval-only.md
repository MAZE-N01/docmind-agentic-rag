# Evaluation results

Settings: `k=4`, `embedder=all-MiniLM-L6-v2`, `hybrid=0`, `rerank=0`, `llm=gpt-oss-20b`, `answer_model=gpt-oss-20b`, `questions=50`

| Metric | Result |
|---|---|
| Right passage in the top-k | 94.3% (33/35), 95% CI 81-98% |
| Mean reciprocal rank of the right passage | 0.81 |
| English questions | retrieval 93.8% (30/32), 95% CI 80-98% |
| Arabic questions | retrieval 100.0% (3/3), 95% CI 44-100% |
| Time per question | median 0.0s, 90th percentile 0.1s (mean 0.3s without rate-limit waits) |

## Failed questions (2)

- **What kind of positional encoding does the paper use?** (did not retrieve the passage). Expected one of: sine, sinusoid. Got: 
- **Who is the first author of the paper?** (did not retrieve the passage). Expected one of: vaswani. Got: 

Matching is by keyword, so a correct answer worded differently can be marked wrong. The test set is small, which is why the intervals are wide.
