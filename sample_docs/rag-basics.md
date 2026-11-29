# RAG basics (sample document for the DocMind demo)

Retrieval-Augmented Generation (RAG) lets a language model answer questions using your own documents instead of relying only on what it memorised during training.

## The pipeline

1. **Ingest**: documents are split into chunks. DocMind's default is 200 words per chunk with a 40-word overlap, so sentences that straddle a boundary are not lost.
2. **Embed**: each chunk is turned into a vector that captures its meaning. Similar meanings end up close together.
3. **Retrieve**: the question is embedded too and the closest chunks are fetched. DocMind also runs BM25 keyword search and merges both rankings with Reciprocal Rank Fusion (RRF, with the constant 60).
4. **Rerank**: a cross-encoder reads the question together with each candidate passage and re-orders them by true relevance.
5. **Answer**: the language model is told to answer only from the passages and to cite them as [1], [2]. If the passages do not contain the answer it must say "I don't know".

## Why evaluation matters

A RAG system can look good in a demo and still fail quietly. Useful metrics are retrieval hit-rate (did the right passage come back?), answer accuracy, and refusal accuracy (does it decline questions the documents cannot answer?). Track them in MLflow and change one thing at a time.

## Common failure modes

- Scanned PDFs have no extractable text, so nothing can be retrieved from them (OCR is needed).
- Vague questions such as "what is this about?" work better as whole-document summaries than as passage search.
- Chunks that are too small lose context; chunks that are too large dilute the match.

## Tips

Ask specific questions, name the file you care about, and click a citation to see the exact page.
