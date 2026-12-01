import re
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from evidence_rag.index import RERANKER_MODEL, Encoder, load_index, normalized
from evidence_rag.models import Hit, SearchRequest


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model: str = RERANKER_MODEL, revision: str | None = None):
        from huggingface_hub import model_info
        from sentence_transformers import CrossEncoder

        self.revision = revision or model_info(model).sha
        self.identity = f"{model}@{self.revision}"
        self.model = CrossEncoder(model, revision=self.revision)

    def score(self, query: str, passages: list[str]) -> list[float]:
        return self.model.predict(
            [(query, text) for text in passages], batch_size=32, show_progress_bar=False
        ).tolist()


def reciprocal_rank_fusion(rankings: list[list[int]], constant: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), 1):
            scores[item] = scores.get(item, 0.0) + 1 / (constant + rank)
    return scores


class Retriever:
    def __init__(self, path: Path, encoder: Encoder, reranker: Reranker | None = None):
        self.manifest, self.chunks, self.vectors = load_index(path)
        if self.manifest["encoder"] != encoder.identity:
            raise ValueError("Encoder does not match the persisted index revision")
        self.encoder, self.reranker = encoder, reranker
        self.bm25 = BM25Okapi([tokenize(f"{c.title} {c.text}") for c in self.chunks])

    def search(self, request: SearchRequest, *, return_candidates: bool = False) -> list[Hit]:
        if request.candidates < request.top_k:
            raise ValueError("candidates must be at least top_k")
        n = min(request.candidates, len(self.chunks))
        bm = []
        scores = {}
        if request.method != "dense":
            lexical = self.bm25.get_scores(tokenize(request.query))
            bm = np.argsort(-lexical, kind="stable")[:n].tolist()
            scores = {i: float(lexical[i]) for i in bm}
        if request.method != "bm25":
            vector = normalized(self.encoder.encode([request.query]))
            dense = (self.vectors @ vector[0]).reshape(-1)
            de = np.argsort(-dense, kind="stable")[:n].tolist()
            scores = {i: float(dense[i]) for i in de}
            if request.method in {"hybrid", "rerank"}:
                scores = reciprocal_rank_fusion([bm, de])
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:n]
        if request.method == "rerank":
            if self.reranker is None:
                raise ValueError("Reranking requested but no reranker configured")
            values = self.reranker.score(
                request.query, [f"{self.chunks[i].title}\n{self.chunks[i].text}" for i in ranked]
            )
            if len(values) != len(ranked) or not np.isfinite(values).all():
                raise ValueError("Invalid reranker output")
            scores = dict(zip(ranked, values, strict=True))
            ranked.sort(key=lambda i: (-scores[i], i))
        return [
            Hit(chunk=self.chunks[i], score=scores[i], method=request.method)
            for i in ranked[: n if return_candidates else request.top_k]
        ]
