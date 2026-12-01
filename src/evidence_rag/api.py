import hmac
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException

from evidence_rag.generation import answer_question
from evidence_rag.index import TransformerEncoder, load_index
from evidence_rag.models import SearchRequest
from evidence_rag.retrieval import CrossEncoderReranker, Retriever

logger = logging.getLogger("evidence_rag")


def create_app(retriever: Retriever | None = None, api_key: str | None = None) -> FastAPI:
    key = api_key or os.environ.get("RAG_API_KEY")
    semaphore = threading.BoundedSemaphore(2)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not key:
            raise RuntimeError("Set RAG_API_KEY before starting the server")
        if retriever is None:
            path = Path(os.environ.get("RAG_INDEX", "artifacts/index.db"))
            manifest, _, _ = load_index(path)
            model, revision = manifest["encoder"].rsplit("@", 1)
            app.state.retriever = Retriever(
                path, TransformerEncoder(model, revision), CrossEncoderReranker()
            )
        else:
            app.state.retriever = retriever
        yield

    app = FastAPI(title="Evidence Retrieval", version="0.1.0", lifespan=lifespan)

    def authenticate(x_api_key: str = Header(default="")):
        if not key or not hmac.compare_digest(x_api_key, key):
            raise HTTPException(401, "Invalid API key")

    @app.middleware("http")
    async def request_log(request, call_next):
        request_id = uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s latency_ms=%.1f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - start) * 1000,
        )
        return response

    @app.get("/health")
    def health():
        return {"status": "ready" if hasattr(app.state, "retriever") else "starting"}

    def execute(request: SearchRequest, generate: bool | None):
        if not semaphore.acquire(blocking=False):
            raise HTTPException(429, "Inference capacity reached", headers={"Retry-After": "2"})
        try:
            hits = app.state.retriever.search(request)
            if generate is None:
                return hits
            return answer_question(request.query, hits, generated=generate)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        except KeyError:
            raise HTTPException(
                503, "Generation provider is not configured or returned an invalid response"
            ) from None
        except httpx.HTTPError:
            raise HTTPException(502, "Generation provider request failed") from None
        finally:
            semaphore.release()

    @app.post("/search", dependencies=[Depends(authenticate)])
    def search(request: SearchRequest):
        return execute(request, None)

    @app.post("/answer", dependencies=[Depends(authenticate)])
    def answer(request: SearchRequest, generated: bool = False):
        return execute(request, generated)

    return app
