import argparse
import json
from pathlib import Path

from evidence_rag.index import TransformerEncoder, build_index, load_index
from evidence_rag.models import Document, SearchRequest
from evidence_rag.retrieval import CrossEncoderReranker, Retriever


def main():
    parser = argparse.ArgumentParser(
        description="Build, query and evaluate a reproducible retrieval index"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download-benchmark")
    download.add_argument("--directory", type=Path, default=Path("data/scifact"))
    build = sub.add_parser("index")
    build.add_argument("corpus", type=Path)
    build.add_argument("--output", type=Path, default=Path("artifacts/index.db"))
    build.add_argument("--encoder-revision")
    for name in ["search", "answer", "evaluate"]:
        command = sub.add_parser(name)
        command.add_argument("--index", type=Path, default=Path("artifacts/index.db"))
        command.add_argument("--reranker-revision")
        if name == "evaluate":
            command.add_argument("--queries", type=Path, default=Path("data/scifact/queries.json"))
            command.add_argument("--output", type=Path, default=Path("reports/scifact.json"))
            command.add_argument("--limit", type=int, default=0)
            command.add_argument("--candidates", type=int, default=30)
        else:
            command.add_argument("query")
            command.add_argument("--generated", action="store_true")
    args = parser.parse_args()
    if args.command == "download-benchmark":
        from evidence_rag.benchmark import prepare

        prepare(args.directory)
        print(f"Downloaded benchmark to {args.directory}")
        return
    if args.command == "index":
        documents = [
            Document.model_validate_json(line)
            for line in args.corpus.read_text().splitlines()
            if line.strip()
        ]
        print(
            json.dumps(
                build_index(
                    args.output, documents, TransformerEncoder(revision=args.encoder_revision)
                ),
                indent=2,
            )
        )
        return
    manifest, _, _ = load_index(args.index)
    model, revision = manifest["encoder"].rsplit("@", 1)
    retriever = Retriever(
        args.index,
        TransformerEncoder(model, revision),
        CrossEncoderReranker(revision=args.reranker_revision),
    )
    if args.command == "evaluate":
        from evidence_rag.evaluation import evaluate, write_report

        queries = json.loads(args.queries.read_text())
        if args.limit:
            queries = queries[: args.limit]
        report = evaluate(retriever, queries, candidates=args.candidates)
        write_report(report, args.output)
        print(json.dumps(report["results"], indent=2))
    else:
        hits = retriever.search(SearchRequest(query=args.query))
        if args.command == "answer":
            from evidence_rag.generation import answer_question

            print(
                answer_question(args.query, hits, generated=args.generated).model_dump_json(
                    indent=2
                )
            )
        else:
            print(json.dumps([hit.model_dump() for hit in hits], indent=2))


if __name__ == "__main__":
    main()
