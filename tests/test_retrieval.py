import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from evidence_rag.api import create_app
from evidence_rag.evaluation import bootstrap, metrics
from evidence_rag.generation import answer_question, validate_citations
from evidence_rag.index import build_index, chunk_document, load_index, normalized
from evidence_rag.models import Citation, Document, GeneratedAnswer, SearchRequest, Statement
from evidence_rag.retrieval import Retriever, reciprocal_rank_fusion


class Encoder:
    identity = "test-encoder@1"

    def encode(self, texts):
        return np.array(
            [
                [text.lower().count("alpha") + 0.1, text.lower().count("beta") + 0.1, 0.1]
                for text in texts
            ],
            dtype=np.float32,
        )


class Reranker:
    def score(self, query, passages):
        return [10.0 if "beta" in passage else -10.0 for passage in passages]


@pytest.fixture
def index(tmp_path):
    path = tmp_path / "index.db"
    build_index(
        path,
        [
            Document(id="a", text="alpha alpha content"),
            Document(id="b", text="beta beta content"),
            Document(id="c", text="gamma unrelated content"),
        ],
        Encoder(),
    )
    return path


def test_chunks_cover_exact_source_spans():
    doc = Document(id="a", text="one  two\nthree four five six seven eight nine ten")
    chunks = chunk_document(doc, words=4, overlap=1)
    assert chunks[0].start == 0 and chunks[-1].end == len(doc.text)
    assert all(chunk.text == doc.text[chunk.start : chunk.end] for chunk in chunks)
    assert chunks[1].start < chunks[0].end
    assert len({c.id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("words,overlap", [(0, 0), (5, 5), (5, -1)])
def test_bad_chunk_settings(words, overlap):
    with pytest.raises(ValueError):
        chunk_document(Document(id="d", text="text"), words, overlap)


def test_index_is_atomic_on_encoder_failure(index):
    before = index.read_bytes()

    class Broken(Encoder):
        def encode(self, texts):
            raise RuntimeError("encoder unavailable")

    with pytest.raises(RuntimeError):
        build_index(index, [Document(id="new", text="replacement")], Broken())
    assert index.read_bytes() == before


def test_unique_document_ids_required(tmp_path):
    with pytest.raises(ValueError):
        build_index(tmp_path / "x.db", [Document(id="x", text="alpha")] * 2, Encoder())


def test_round_trip_and_encoder_identity(index):
    manifest, chunks, vectors = load_index(index)
    assert manifest["documents"] == 3 and len(chunks) == 3
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-7)
    encoder = Encoder()
    encoder.identity = "different@2"
    with pytest.raises(ValueError, match="revision"):
        Retriever(index, encoder)


def test_dense_nearest_neighbor(index):
    hits = Retriever(index, Encoder()).search(SearchRequest(query="alpha", method="dense", top_k=2))
    assert hits[0].chunk.document_id == "a"
    assert hits[0].score > hits[1].score


def test_reranker_changes_order(index):
    hits = Retriever(index, Encoder(), Reranker()).search(
        SearchRequest(query="alpha", method="rerank")
    )
    assert hits[0].chunk.document_id == "b"
    answer = answer_question("alpha", hits)
    assert answer.status == "answered" and len(answer.evidence) == 1
    assert answer.statements[0].citations[0].quote == "beta beta content"


def test_abstain_and_citation_validation(index):
    hits = Retriever(index, Encoder(), Reranker()).search(SearchRequest(query="alpha"))
    assert answer_question("alpha", hits, minimum_score=20).status == "abstained"
    forged = GeneratedAnswer(
        statements=[
            Statement(
                text="unsupported",
                citations=[Citation(chunk_id=hits[0].chunk.id, quote="invented quote")],
            )
        ]
    )
    with pytest.raises(ValueError, match="citation"):
        validate_citations(forged, hits)


def test_fusion_does_not_double_count_duplicates():
    scores = reciprocal_rank_fusion([[1, 1, 2], [2, 1]])
    assert scores[1] == scores[2] == 1 / 61 + 1 / 62


def test_metric_math_and_duplicate_documents():
    result = metrics(["wrong", "right", "right"], {"right": 1}, k=3)
    assert result == {"ndcg@3": 1 / math.log2(3), "recall@3": 1.0, "mrr@3": 0.5}
    assert bootstrap([0.5, 0.5]) == [0.5, 0.5]
    with pytest.raises(ValueError):
        metrics([], {})


@pytest.mark.parametrize(
    "vectors", [np.array([[0.0, 0.0]]), np.array([[float("nan"), 1.0]]), np.array([1.0, 2.0])]
)
def test_reject_bad_embeddings(vectors):
    with pytest.raises(ValueError):
        normalized(vectors)


def test_authenticated_api_and_input_validation(index):
    with TestClient(create_app(Retriever(index, Encoder(), Reranker()), "test-secret")) as client:
        assert client.get("/health").json()["status"] == "ready"
        assert client.post("/search", json={"query": "alpha"}).status_code == 401
        headers = {"X-API-Key": "test-secret"}
        response = client.post("/search", headers=headers, json={"query": "alpha"})
        assert response.status_code == 200 and response.headers["X-Request-ID"]
        assert client.post("/search", headers=headers, json={"query": " "}).status_code == 422
        assert (
            client.post(
                "/search", headers=headers, json={"query": "alpha", "top_k": 5, "candidates": 1}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/answer", headers=headers, json={"query": "alpha", "method": "bm25"}
            ).status_code
            == 422
        )
        assert (
            client.post("/answer", headers=headers, json={"query": "beta"}).json()["status"]
            == "answered"
        )


def test_api_requires_key(monkeypatch):
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="RAG_API_KEY"), TestClient(create_app()):
        pass
