import argparse
import csv
import json
import logging
from pathlib import Path

from semantic_paper_search.ingestion.explore import explore
from semantic_paper_search.ingestion.kaggle import (
    ARXIV_ID,
    CATEGORY,
    DEFAULT_CATEGORIES,
    read_ids,
)
from semantic_paper_search.ingestion.snapshot import prepare_snapshot


def id_file(path: str) -> set[str]:
    try:
        return read_ids(Path(path))
    except (OSError, ValueError, csv.Error) as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("enter a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("enter a positive integer")
    return number


def batch_size(value: str) -> int:
    size = positive(value)
    if size > 256:
        raise argparse.ArgumentTypeError("batch size must be at most 256")
    return size


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Explore and index an arXiv snapshot")
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser(
        "snapshot", help="Download and checksum a Kaggle version"
    )
    snapshot.add_argument("--version", type=positive, required=True)
    snapshot.add_argument("--directory", type=Path, default=Path("data"))

    inspection = commands.add_parser(
        "explore", help="Stream JSONL and report corpus statistics"
    )
    ingestion = commands.add_parser(
        "import", help="Import papers and MiniLM embeddings"
    )
    for command in (inspection, ingestion):
        command.add_argument("snapshot", type=Path)
        mode = command.add_mutually_exclusive_group()
        mode.add_argument(
            "--category", action="append", help="Match any listed category"
        )
        mode.add_argument("--all-categories", action="store_true")
    inspection.add_argument("--limit", type=positive)
    limit = ingestion.add_mutually_exclusive_group()
    limit.add_argument("--limit", type=positive)
    limit.add_argument("--ids-file", type=id_file)
    limit.add_argument("--all", action="store_true", help="Import every eligible paper")
    ingestion.add_argument(
        "--order",
        choices=("snapshot", "newest"),
        help="Select newest submissions first, or follow the snapshot file order",
    )
    ingestion.add_argument("--batch-size", type=batch_size, default=64)

    reindex = commands.add_parser(
        "reindex", help="Regenerate missing or outdated vectors"
    )
    reindex.add_argument("--id", action="append", default=[], help="Target an arXiv ID")
    reindex.add_argument("--limit", type=positive)
    reindex.add_argument("--batch-size", type=batch_size, default=64)
    reindex.add_argument(
        "--force", action="store_true", help="Also replace current vectors"
    )
    verify = commands.add_parser("verify", help="Compare the exact evaluation ID sets")
    verify.add_argument("--ids-file", type=id_file, required=True)
    verify.add_argument("--expected-count", type=positive)
    return parser


def main() -> None:
    from semantic_paper_search.graph import driver_lifetime

    with driver_lifetime():
        execute()


def execute() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "verify":
        from semantic_paper_search.database import session_factory
        from semantic_paper_search.ingestion.verify import verify_corpus

        requested = args.ids_file
        if args.expected_count and len(requested) != args.expected_count:
            parser.error(f"expected {args.expected_count} IDs, got {len(requested)}")
        with session_factory()() as session:
            report = verify_corpus(session, requested)
    elif args.command == "snapshot":
        report = prepare_snapshot(args.directory, args.version)
    elif args.command in {"explore", "import"}:
        if not args.snapshot.is_file():
            parser.error(f"snapshot file does not exist: {args.snapshot}")
        if args.category and any(
            not CATEGORY.fullmatch(code) for code in args.category
        ):
            parser.error("invalid arXiv category")
        categories = frozenset(args.category or [])
        if args.command == "explore":
            report = explore(args.snapshot, categories, args.limit)
        else:
            if args.all and args.order == "newest":
                parser.error("--order newest requires a limited import; use --limit")
            if args.ids_file:
                if args.category or args.all_categories or args.order:
                    parser.error(
                        "--ids-file cannot be combined with category or order options"
                    )
            elif not args.category and not args.all_categories:
                categories = DEFAULT_CATEGORIES
            report = run_import(args, categories)
    else:
        if any(not ARXIV_ID.fullmatch(arxiv_id) for arxiv_id in args.id):
            parser.error("invalid arXiv ID")
        if args.force and not (args.id or args.limit):
            parser.error("--force requires --id or --limit")
        report = run_reindex(args)
    print(json.dumps(report, indent=2))
    if report.get("failed") or report.get("verified") is False:
        raise SystemExit(1)


def run_import(args: argparse.Namespace, categories: frozenset[str]) -> dict:
    from semantic_paper_search.database import session_factory
    from semantic_paper_search.embeddings import MiniLMEncoder
    from semantic_paper_search.ingestion.pipeline import import_snapshot

    return import_snapshot(
        session_factory(),
        MiniLMEncoder(),
        args.snapshot,
        categories=categories,
        limit=None if args.all or args.ids_file else args.limit or 1000,
        requested=args.ids_file,
        batch_size=args.batch_size,
        order=args.order or "snapshot",
    )


def run_reindex(args: argparse.Namespace) -> dict:
    from semantic_paper_search.database import session_factory
    from semantic_paper_search.embeddings import MiniLMEncoder
    from semantic_paper_search.ingestion.pipeline import reindex

    return reindex(
        session_factory(),
        MiniLMEncoder(),
        arxiv_ids=tuple(args.id),
        limit=args.limit,
        batch_size=args.batch_size,
        force=args.force,
    )


if __name__ == "__main__":
    main()
