import json

import httpx
import pytest

from evidence_rag.generation import answer_question
from evidence_rag.models import Chunk, Hit


@pytest.mark.parametrize(
    "quote,valid", [("Retry transient errors.", True), ("invented source quote", False)]
)
def test_live_generation_validates_provider_output(monkeypatch, quote, valid):
    monkeypatch.setenv("LLM_BASE_URL", "https://model.example/v1")
    monkeypatch.setenv("LLM_MODEL", "test")
    hit = Hit(
        chunk=Chunk(
            id="c1",
            document_id="d1",
            text="Retry transient errors.",
            title="Retries",
            source="test",
            start=0,
            end=23,
        ),
        score=4,
        method="rerank",
    )

    def handle(request):
        body = json.loads(request.content)
        assert body["response_format"]["type"] == "json_schema"
        content = {
            "statements": [
                {
                    "text": "Transient errors can be retried.",
                    "citations": [{"chunk_id": "c1", "quote": quote}],
                }
            ]
        }
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(content)}}]}
        )

    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: original(transport=httpx.MockTransport(handle), **kwargs)
    )
    if valid:
        answer = answer_question("Which errors should be retried?", [hit], generated=True)
        assert answer.mode == "generated" and answer.status == "answered"
    else:
        with pytest.raises(ValueError, match="citation"):
            answer_question("Which errors should be retried?", [hit], generated=True)
