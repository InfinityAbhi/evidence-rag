.PHONY: install check test demo
install:
	uv sync --frozen
check:
	uv run ruff check src tests
	uv run ruff format --check src tests
test:
	uv run pytest --cov=evidence_rag --cov-report=term-missing
demo:
	uv run evidence_rag index examples/corpus.jsonl
	uv run evidence_rag answer "How should a service retry transient failures?"
benchmark:
	uv run evidence_rag download-benchmark
	uv run evidence_rag index data/scifact/corpus.jsonl
	uv run evidence_rag evaluate
