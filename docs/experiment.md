# Retrieval experiment

## Question and protocol

How much does reranking improve retrieval under a fixed candidate budget, and what
latency does it add? Compare lexical retrieval, dense embeddings, fusion and pairwise
reranking separately.

Use all 5,183 BEIR SciFact abstracts and the official 300-query test judgments. No test
query fits a model or tunes a threshold. Split abstracts into 100-word windows with
20-word overlap, preserving character offsets: 14,299 chunks. Prepend titles for embedding
and reranking. Native model token truncation still applies; word windows cannot guarantee
that subword-token limits are never exceeded.

Encode using `sentence-transformers/all-MiniLM-L6-v2`, normalize vectors and compute
exact cosine similarity. BM25 uses lowercase Unicode word tokens. Fusion combines the
top 30 candidates from each retriever using `1 / (60 + rank)`, then retains the top 30.
Rerank those candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`. Baselines retain
their own top 30 chunks. Deduplicate document IDs in ranked order before evaluating at 10.
Never inject judged positives into candidate pools; duplicate chunks earn no extra credit.

The report stores all ranked document IDs, per-query metrics, candidate count, corpus
and query SHA-256 values, immutable model revisions and Python/CPU architecture.
Download provenance includes the source archive checksum in `data/scifact/provenance.json`.

## Measurement

Recall@10 divides retrieved relevant documents by all judged relevant documents. MRR@10
is the reciprocal rank of the first relevant document. nDCG@10 divides logarithmically
discounted graded gain by the ideal ranking. Unjudged documents count as irrelevant.

Compute query means and percentile 95% confidence intervals with 2,000 bootstrap
resamples, seed 41. The rerank-minus-BM25 interval resamples paired per-query differences.
The observed absolute nDCG improvement is about 0.090 with interval [0.059, 0.122].
Inspect per-query records for regressions and candidate-retrieval failures.

Warm models before timing. Each latency is a single observation on the local Apple M3 Pro,
including query encoding where applicable. It excludes indexing, downloads and generation.
Other local processes may affect timing. These are not load-test or SLA measurements.

## Limits

This biomedical benchmark differs from the engineering example corpus. Another domain
requires new judgments. There are only 300 test queries and relevance judgments may be
incomplete. The study does not assess answer factuality, calibrated abstention, throughput,
or superiority to published systems. Pretrained model training-data overlap with the
benchmark was not audited.

Future work should choose hyperparameters on a development split, sweep candidate budgets
and chunk sizes, compare document-level retrieval, and independently label generated-claim
entailment. Do not turn exploratory test-set experiments into held-out performance claims.

## References

- [BEIR](https://arxiv.org/abs/2104.08663)
- [Fact or Fiction: Verifying Scientific Claims](https://arxiv.org/abs/2004.14974)
- [Sentence-BERT](https://arxiv.org/abs/1908.10084)
- [Retrieve and rerank documentation](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
