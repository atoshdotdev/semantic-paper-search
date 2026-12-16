import argparse
import json
from datetime import date
from statistics import median
from time import perf_counter

from sqlalchemy import text
from sqlalchemy.orm import Session

from semantic_paper_search.database import session_factory
from semantic_paper_search.embeddings import MiniLMEncoder
from semantic_paper_search.graph import driver_lifetime, initialize_graph
from semantic_paper_search.search.schemas import SearchRequest
from semantic_paper_search.search.vector_repository import semantic_candidates


def measure(session: Session, parameters, repeats: int, *, approximate=False):
    def retrieve():
        return semantic_candidates(session, *parameters, approximate=approximate)

    ids = [row.id for row in retrieve()]
    times = []
    for _ in range(repeats):
        started = perf_counter()
        retrieve()
        times.append((perf_counter() - started) * 1000)
    return ids, median(times)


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
    with driver_lifetime(), make_session() as session:
        initialize_graph()
        session.execute(
            text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        )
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
            exact, exact_ms = measure(session, parameters, args.repeats)
            approximate, approximate_ms = measure(
                session, parameters, args.repeats, approximate=True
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
                }
            )
    print(
        json.dumps(
            {
                "active_papers": total,
                "model_revision": encoder.model_revision,
                "preprocessing_version": encoder.preprocessing_version,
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
