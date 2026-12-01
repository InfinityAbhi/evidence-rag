"""Document-level metrics: duplicate chunks never earn extra relevance credit."""

import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

from evidence_rag.models import SearchRequest
from evidence_rag.retrieval import Retriever


def metrics(ranking: list[str], judgments: dict[str, int], k: int = 10) -> dict[str, float]:
    ranking = list(dict.fromkeys(ranking))[:k]
    relevant = {doc for doc, grade in judgments.items() if grade > 0}
    if not relevant:
        raise ValueError("Every evaluated query needs at least one positive judgment")
    gains = [judgments.get(doc, 0) for doc in ranking]
    dcg = sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(gains))
    ideal = sum(
        (2**grade - 1) / math.log2(i + 2)
        for i, grade in enumerate(sorted(judgments.values(), reverse=True)[:k])
    )
    return {
        f"ndcg@{k}": dcg / ideal,
        f"recall@{k}": len(set(ranking) & relevant) / len(relevant),
        f"mrr@{k}": next((1 / (i + 1) for i, d in enumerate(ranking) if d in relevant), 0.0),
    }


def bootstrap(values: list[float], seed: int = 41, samples: int = 2000) -> list[float]:
    rng = np.random.default_rng(seed)
    values_array = np.asarray(values)
    means = values_array[rng.integers(0, len(values), (samples, len(values)))].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def evaluate(retriever: Retriever, queries: list[dict], *, candidates: int = 30) -> dict:
    if not queries:
        raise ValueError("Evaluation set is empty")
    methods = ["bm25", "dense", "hybrid", "rerank"]
    records = {method: [] for method in methods}
    # Warm all components before recording latency.
    retriever.search(
        SearchRequest(query=queries[0]["query"], method="rerank", top_k=1, candidates=candidates)
    )
    for index, query in enumerate(queries):
        for method in methods:
            start = time.perf_counter()
            # Use the whole fixed candidate budget before document deduplication.
            hits = retriever.search(
                SearchRequest(
                    query=query["query"],
                    method=method,
                    top_k=min(20, candidates),
                    candidates=candidates,
                ),
                return_candidates=True,
            )
            elapsed = (time.perf_counter() - start) * 1000
            ranking = list(dict.fromkeys(hit.chunk.document_id for hit in hits))
            records[method].append(
                {
                    "query_id": query["id"],
                    "ranking": ranking,
                    **metrics(ranking, query["relevance"]),
                    "latency_ms": elapsed,
                }
            )
        if (index + 1) % 25 == 0:
            print(f"Evaluated {index + 1}/{len(queries)} queries", flush=True)
    aggregate = {}
    for method, rows in records.items():
        aggregate[method] = {
            metric: {
                "mean": float(np.mean([r[metric] for r in rows])),
                "ci95": bootstrap([r[metric] for r in rows]),
            }
            for metric in ["ndcg@10", "recall@10", "mrr@10"]
        }
        aggregate[method]["latency_ms"] = {
            "p50": float(np.median([r["latency_ms"] for r in rows])),
            "p95": float(np.quantile([r["latency_ms"] for r in rows], 0.95)),
        }
    deltas = [
        r["ndcg@10"] - b["ndcg@10"] for r, b in zip(records["rerank"], records["bm25"], strict=True)
    ]
    return {
        "dataset": "BEIR/SciFact test",
        "query_count": len(queries),
        "query_sha256": hashlib.sha256(json.dumps(queries, sort_keys=True).encode()).hexdigest(),
        "index": retriever.manifest,
        "reranker": getattr(retriever.reranker, "identity", "test"),
        "candidates": candidates,
        "hardware": platform.machine(),
        "python": platform.python_version(),
        "bootstrap_seed": 41,
        "bootstrap_samples": 2000,
        "paired_ndcg_delta_rerank_minus_bm25": {
            "mean": float(np.mean(deltas)),
            "ci95": bootstrap(deltas),
        },
        "results": aggregate,
        "per_query": records,
        "limitations": [
            "Single benchmark; no production traffic or answer-quality evaluation.",
            "Unjudged documents count as irrelevant; qrels may be incomplete.",
            "Latency is a single warm observation per query, not a load test.",
            "Chunk retrieval and model token truncation can limit document coverage.",
        ],
    }


def write_report(report: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
