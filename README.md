# Evidence RAG

[![Checks](https://github.com/InfinityAbhi/evidence-rag/actions/workflows/checks.yml/badge.svg)](https://github.com/InfinityAbhi/evidence-rag/actions/workflows/checks.yml)

A retrieval service that measures the quality/latency tradeoff. It combines
384-dimensional sentence embeddings, BM25, reciprocal-rank fusion, and cross-encoder
reranking, then returns evidence excerpts or generated answers with validated citations.

On the complete **BEIR SciFact test split: 5,183 documents and 300 queries**, reranking
raised document-level nDCG@10 from **0.639 to 0.729** over the lexical baseline.
The paired bootstrap 95% interval for the absolute improvement was **[0.059, 0.122]**.
These are local measurements, not production service-level guarantees.

| Method | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0.639 | 0.759 | 0.608 |
| Dense embeddings | 0.671 | 0.820 | 0.626 |
| Hybrid fusion | 0.703 | 0.829 | 0.666 |
| Hybrid + cross-encoder | 0.729 | 0.843 | 0.702 |

[Full measurements and per-query rankings](reports/scifact.json) ·
[Methodology](docs/experiment.md) · [Operations](docs/operations.md)

## Run locally

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The first run downloads
model weights. Default excerpt mode needs no model API key.

```bash
uv sync --frozen
uv run evidence_rag index examples/corpus.jsonl
uv run evidence_rag search "How should a service retry transient failures?"
uv run evidence_rag answer "How should a service retry transient failures?"
```

For generated answers, configure a local or hosted chat-completions endpoint with
JSON-schema output support. `.env.example` documents variables; it is not loaded automatically.

```bash
export LLM_BASE_URL=http://127.0.0.1:11434/v1
export LLM_MODEL=llama3:latest
uv run evidence_rag answer --generated "How should a service retry transient failures?"
```

Set `LLM_API_KEY` for authenticated providers. [A recorded local-model answer](reports/local-answer.json)
contains the exact quotes that passed validation. The example corpus contains authored engineering notes.

## Reproduce the benchmark

```bash
uv run evidence_rag download-benchmark
uv run evidence_rag index data/scifact/corpus.jsonl \
  --encoder-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
uv run evidence_rag evaluate \
  --reranker-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a
```

Use separate `--output`/`--index` paths to keep example and benchmark indexes.
Index manifests record the corpus digest, model revision, dimension and chunking parameters.
`--limit` permits a smoke run; the committed report uses all 300 test queries.
`--candidates` changes the retrieval/reranking budget and must be reported with results.

## Request path

```mermaid
flowchart LR
  D[Documents] --> C[Chunks with source offsets]
  C --> E[Sentence embeddings]
  E --> S[Atomic SQLite snapshot]
  Q[Query] --> B[BM25]
  Q --> V[Dense cosine search]
  S --> B
  S --> V
  B --> F[Reciprocal-rank fusion]
  V --> F
  F --> R[Cross-encoder]
  R --> A[Evidence or generated statements]
  A --> G[Citation validation]
```

Indexes use a temporary SQLite database and atomic replacement. Readers load immutable
snapshots. Revision checks prevent querying an index with a different encoder.
Cosine search is exact over an in-memory NumPy matrix, avoiding approximate-index
recall effects at this collection size.

## Serve the API

```bash
export RAG_API_KEY="$(openssl rand -hex 24)"
uv run uvicorn evidence_rag.api:create_app --factory --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/search \
  -H "X-API-Key: $RAG_API_KEY" -H 'Content-Type: application/json' \
  -d '{"query":"How should retries work?","method":"rerank","top_k":3}'
```

`POST /search` supports `bm25`, `dense`, `hybrid` and `rerank`. `POST /answer`
requires reranked evidence; add `?generated=true` to use the configured model.
`GET /health` reports readiness. Two concurrent inference slots bound model pressure.
Request logs contain identifiers and timing rather than query bodies.

## Verification and limits

```bash
make check
make test
uv run pip-audit
```

Tests cover retrieval order, exact chunk offsets, atomic rebuild failure, embedding identity,
metric arithmetic, citation rejection, provider protocol and authenticated API requests.
CI uses test doubles without downloading model weights. Separate reports exercise real inference.

Citation validity proves a quote exists, not that a claim is entailed. The default
cross-encoder cutoff of zero is an uncalibrated heuristic. This targets a single-process,
trusted-corpus deployment. Multi-tenant authorization, distributed search, answer-faithfulness
studies and production load testing remain deployment work. A container definition is included;
local validation used Python directly.

## Data and references

The downloader obtains SciFact from [BEIR](https://github.com/beir-cellar/beir).
The [dataset card](https://huggingface.co/datasets/BeIR/scifact) identifies its CC-BY-SA-4.0
license. The corpus is not redistributed here; model weights retain upstream licenses.
The architecture follows [Sentence Transformers retrieve and rerank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html).
This experiment does not claim a new retrieval algorithm.
