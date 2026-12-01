# Operating the service

Build the corpus offline, validate its manifest, then start the API with a read-only
index and secret `RAG_API_KEY`. `RAG_INDEX` defaults to `artifacts/index.db`.
Provision model weights and pinned revisions before removing network access.

Readers load snapshots once at startup. Restart workers after publishing an index.
Atomic replacement prevents partial files but does not implement coordinated rolling
reloads. Index construction and serving target collections that fit one machine.

The inference semaphore is per process. More Uvicorn workers increase memory and total
concurrency. Deploy behind TLS, request-size limits, client quotas and your authorization
gateway. A shared key is not tenant isolation. Ingestion is intentionally an offline CLI.

Endpoints return 401 for credentials, 422 for validation, 429 for saturation, 502 for
provider HTTP failures and 503 for unavailable/malformed generation configuration.
Source text remains untrusted prompt content. Quote checks do not establish entailment
or eliminate every prompt-injection risk. A relevance score is not a probability.

The Dockerfile runs as UID 10001. Mount the index at `/app/artifacts` and pass secrets
at runtime. Linux selects CPU PyTorch wheels. The container definition was not built
locally because Docker was unavailable; CI validates the Python package on Linux.

Back up the corpus, model revisions, manifest, lockfile and evaluation report together.
Keep sensitive source content and answers out of request logs. Monitor saturation,
provider failure, latency, abstention, corpus age and retrieval quality on newly labeled queries.
