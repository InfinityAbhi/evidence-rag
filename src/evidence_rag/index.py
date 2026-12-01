"""Immutable SQLite snapshots; readers never see a half-built vector index."""

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Protocol

import numpy as np

from evidence_rag.models import Chunk, Document

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Encoder(Protocol):
    identity: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class TransformerEncoder:
    def __init__(self, model: str = EMBEDDING_MODEL, revision: str | None = None):
        from huggingface_hub import model_info
        from sentence_transformers import SentenceTransformer

        # Resolve a mutable model name once and persist its immutable revision.
        self.revision = revision or model_info(model).sha
        self.identity = f"{model}@{self.revision}"
        self.model = SentenceTransformer(model, revision=self.revision)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False, batch_size=64
            ),
            dtype=np.float32,
        )


def chunk_document(document: Document, words: int = 100, overlap: int = 20) -> list[Chunk]:
    if not 0 <= overlap < words:
        raise ValueError("Require 0 <= overlap < words")
    spans = list(re.finditer(r"\S+", document.text))
    chunks = []
    for offset in range(0, len(spans), words - overlap):
        start = spans[offset].start()
        end = spans[min(offset + words, len(spans)) - 1].end()
        digest = hashlib.sha256(
            f"{document.id}\0{start}\0{document.text[start:end]}".encode()
        ).hexdigest()[:20]
        chunks.append(
            Chunk(
                id=digest,
                document_id=document.id,
                title=document.title,
                source=document.source,
                text=document.text[start:end],
                start=start,
                end=end,
            )
        )
        if offset + words >= len(spans):
            break
    return chunks


def normalized(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be a finite matrix")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("Zero-length embeddings are invalid")
    return vectors / lengths


def build_index(
    path: Path, documents: list[Document], encoder: Encoder, words: int = 100, overlap: int = 20
) -> dict:
    if not documents or len({d.id for d in documents}) != len(documents):
        raise ValueError("Corpus must be nonempty with unique document IDs")
    documents = sorted(documents, key=lambda d: d.id)
    chunks = [c for d in documents for c in chunk_document(d, words, overlap)]
    vectors = normalized(encoder.encode([f"{c.title}\n{c.text}" for c in chunks]))
    if len(vectors) != len(chunks):
        raise ValueError("Encoder returned the wrong number of vectors")
    canonical = "\n".join(d.model_dump_json() for d in documents)
    manifest = {
        "schema": 1,
        "encoder": encoder.identity,
        "dimension": vectors.shape[1],
        "documents": len(documents),
        "chunks": len(chunks),
        "words": words,
        "overlap": overlap,
        "corpus_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".db")
    os.close(fd)
    try:
        with sqlite3.connect(temporary) as connection:
            connection.execute("CREATE TABLE metadata (value TEXT NOT NULL)")
            connection.execute(
                "CREATE TABLE chunks (position INTEGER PRIMARY KEY, data TEXT NOT NULL, vector BLOB NOT NULL)"
            )
            connection.execute("INSERT INTO metadata VALUES (?)", (json.dumps(manifest),))
            connection.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?)",
                (
                    (i, c.model_dump_json(), v.astype("<f4").tobytes())
                    for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
                ),
            )
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return manifest


def load_index(path: Path) -> tuple[dict, list[Chunk], np.ndarray]:
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        manifest = json.loads(connection.execute("SELECT value FROM metadata").fetchone()[0])
        rows = connection.execute("SELECT data, vector FROM chunks ORDER BY position").fetchall()
    if manifest["schema"] != 1:
        raise ValueError("Unsupported index schema")
    chunks = [Chunk.model_validate_json(row[0]) for row in rows]
    vectors = np.stack([np.frombuffer(row[1], dtype="<f4") for row in rows])
    if vectors.shape != (manifest["chunks"], manifest["dimension"]):
        raise ValueError("Corrupt index dimensions")
    return manifest, chunks, normalized(vectors)
