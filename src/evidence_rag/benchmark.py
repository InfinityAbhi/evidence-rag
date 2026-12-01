import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import httpx

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def prepare(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    response = httpx.get(URL, timeout=120, follow_redirects=True)
    response.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    # Read only known members; never extract arbitrary archive paths.
    corpus = [
        json.loads(line) for line in archive.read("scifact/corpus.jsonl").decode().splitlines()
    ]
    queries = {
        q["_id"]: q["text"]
        for q in (
            json.loads(line) for line in archive.read("scifact/queries.jsonl").decode().splitlines()
        )
    }
    relevance: dict[str, dict[str, int]] = {}
    reader = csv.DictReader(
        io.StringIO(archive.read("scifact/qrels/test.tsv").decode()), delimiter="\t"
    )
    for row in reader:
        relevance.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    documents = [
        {"id": d["_id"], "title": d["title"], "text": d["text"], "source": f"scifact:{d['_id']}"}
        for d in corpus
    ]
    (destination / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in documents) + "\n")
    evaluation = [
        {"id": qid, "query": queries[qid], "relevance": relevance[qid]} for qid in sorted(relevance)
    ]
    (destination / "queries.json").write_text(json.dumps(evaluation, indent=2) + "\n")
    (destination / "provenance.json").write_text(
        json.dumps(
            {
                "url": URL,
                "archive_sha256": hashlib.sha256(response.content).hexdigest(),
                "documents": len(documents),
                "test_queries": len(evaluation),
                "license": "CC-BY-SA-4.0",
                "source": "https://huggingface.co/datasets/BeIR/scifact",
            },
            indent=2,
        )
        + "\n"
    )
