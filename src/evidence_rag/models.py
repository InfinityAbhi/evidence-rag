from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=200_000)
    title: str = ""
    source: str = ""


class Chunk(BaseModel):
    id: str
    document_id: str
    text: str
    title: str
    source: str
    start: int
    end: int


class Hit(BaseModel):
    chunk: Chunk
    score: float
    method: str


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    candidates: int = Field(default=30, ge=1, le=200)
    method: Literal["bm25", "dense", "hybrid", "rerank"] = "rerank"


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    quote: str = Field(min_length=1)


class Statement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1, max_length=5)


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statements: list[Statement] = Field(max_length=8)


class Answer(BaseModel):
    status: Literal["answered", "abstained"]
    mode: Literal["extractive", "generated"]
    statements: list[Statement]
    evidence: list[Hit]
    reason: str | None = None
