import argparse
import json
from datetime import date
from statistics import median
from time import perf_counter

from sqlalchemy import text
from sqlalchemy.orm import Session

from semantic_paper_search.database import session_factory
from semantic_paper_search.embeddings import MiniLMEncoder
from semantic_paper_search.search.repository import vector_statement
from semantic_paper_search.search.schemas import SearchRequest

INDEX_NAME = "ix_paper_embeddings_minilm_cosine"


def uses_hnsw(plan: dict) -> bool:
    return plan.get("Index Name") == INDEX_NAME or any(
        uses_hnsw(child) for child in plan.get("Plans", [])
    )


def measure(session: Session, statement, repeats: int) -> tuple[list[int], float, bool]:
    connection = session.connection()
    compiled = statement.compile(
        dialect=connection.dialect, compile_kwargs={"render_postcompile": True}
    )
    plan = connection.exec_driver_sql(
        f"EXPLAIN (FORMAT JSON) {compiled.string}", compiled.params
    ).scalar_one()[0]["Plan"]
    ids = [row.id for row in session.execute(statement)]
    times = []
    for _ in range(repeats):
        started = perf_counter()
        session.execute(statement).all()
        times.append((perf_counter() - started) * 1000)
    return ids, median(times), uses_hnsw(plan)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare exact and HNSW cosine retrieval"
    )
    parser.add_argument("queries", nargs="+")
    parser.add_argument("--category", action="append", default=[])
    parser.add_argument("--date-from", type=date.fromisoformat)
    parser.add_argument("--date-to", type=date.fromisoformat)
    parser.add_argument(
        "--limit", type=int, default=10, choices=range(1, 101), metavar="1..100"
    )
    parser.add_argument(
        "--repeats", type=int, default=5, choices=range(1, 101), metavar="1..100"
    )
    args = parser.parse_args()
    encoder = MiniLMEncoder(local_files_only=True)
    make_session = session_factory()
    reports = []
    with make_session() as session:
        session.execute(
            text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        )
        session.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
        total = session.scalar(text("SELECT count(*) FROM papers WHERE active"))
        for query in args.queries:
            request = SearchRequest(
                query=query,
                categories=args.category,
                date_from=args.date_from,
                date_to=args.date_to,
            )
            if not request.query:
                parser.error("benchmark queries cannot be empty")
            vector = encoder.encode_query(request.query)
            parameters = (
                vector,
                request,
                encoder.model_revision,
                encoder.preprocessing_version,
                args.limit,
            )
            session.execute(text("SET LOCAL enable_sort = on"))
            exact, exact_ms, exact_index = measure(
                session, vector_statement(*parameters), args.repeats
            )
            session.execute(text("SET LOCAL enable_sort = off"))
            approximate, approximate_ms, approximate_index = measure(
                session, vector_statement(*parameters, approximate=True), args.repeats
            )
            reports.append(
                {
                    "query": request.query,
                    "exact_count": len(exact),
                    "approximate_count": len(approximate),
                    "recall": len(set(exact).intersection(approximate)) / len(exact)
                    if exact
                    else None,
                    "exact_median_ms": round(exact_ms, 3),
                    "approximate_median_ms": round(approximate_ms, 3),
                    "exact_uses_hnsw": exact_index,
                    "approximate_uses_hnsw": approximate_index,
                }
            )
    print(
        json.dumps(
            {
                "active_papers": total,
                "limit": args.limit,
                "repeats": args.repeats,
                "categories": args.category,
                "date_from": args.date_from,
                "date_to": args.date_to,
                "queries": reports,
            },
            default=str,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
