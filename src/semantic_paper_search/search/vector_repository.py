"""Exact filtered cosine ranking and the separate ANN benchmark."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from semantic_paper_search.embeddings import DIMENSIONS
from semantic_paper_search.graph import CURRENT, INDEX, get_neo4j, valid_vector
from semantic_paper_search.models import Paper
from semantic_paper_search.search.repository import Candidate, paper_filters
from semantic_paper_search.search.schemas import SearchFilters

EXACT = (
    CURRENT
    + """
WITH p, row, vector.similarity.cosine(p.embedding, $vector) AS score
RETURN p.arxiv_id AS id, score ORDER BY score DESC, row.id LIMIT $limit
"""
)


def source_vector(paper, encoder) -> list[float] | None:
    records, _, _ = get_neo4j().execute_query(
        CURRENT + "RETURN p.embedding AS embedding",
        rows=[{"arxiv_id": paper.arxiv_id, "content_hash": paper.content_hash}],
        dimensions=DIMENSIONS,
        revision=encoder.model_revision,
        version=encoder.preprocessing_version,
    )
    return records[0]["embedding"] if records else None


def candidate(row, score: float) -> Candidate:
    # Neo4j's vector cosine score is (1 + cosine) / 2.
    return Candidate(row.id, row.submitted_at, 2 * score - 1)


def _rank_key(item: Candidate) -> tuple[float, int]:
    assert item.score is not None, "Vector candidates require a similarity score"
    return -item.score, item.id


def semantic_candidates(
    session: Session,
    vector,
    filters: SearchFilters,
    model_revision: str,
    preprocessing_version: str,
    limit: int,
    *,
    exclude: int | None = None,
    approximate: bool = False,
) -> list[Candidate]:
    vector = valid_vector(vector)
    query = select(
        Paper.id, Paper.arxiv_id, Paper.content_hash, Paper.submitted_at
    ).where(*paper_filters(filters))
    if exclude is not None:
        query = query.where(Paper.id != exclude)
    driver = get_neo4j()
    params = {
        "vector": vector,
        "limit": limit,
        "revision": model_revision,
        "version": preprocessing_version,
    }
    if approximate:
        # Neo4j 5 only supports filtering after ANN selection. Report shortfalls.
        records, _, _ = driver.execute_query(
            """
            CALL db.index.vector.queryNodes($index, $limit, $vector) YIELD node AS p, score
            WHERE p.active AND p.model_revision = $revision AND p.preprocessing_version = $version
              AND p.embedding_content_hash = p.content_hash
            RETURN p.arxiv_id AS id, p.content_hash AS digest, score
            """,
            index=INDEX,
            **params,
        )
        scores = {(r["id"], r["digest"]): r["score"] for r in records}
        rows = session.execute(
            query.where(Paper.arxiv_id.in_([r["id"] for r in records]))
        )
        best = [
            candidate(row, scores[row.arxiv_id, row.content_hash])
            for row in rows
            if (row.arxiv_id, row.content_hash) in scores
        ]
        return sorted(best, key=_rank_key)

    # A global top K is contained in the union of each partition's top K.
    best: list[Candidate] = []
    for batch in session.execute(query.execution_options(yield_per=2000)).partitions():
        papers = {row.arxiv_id: row for row in batch}
        records, _, _ = driver.execute_query(
            EXACT,
            dimensions=DIMENSIONS,
            rows=[
                {
                    "id": row.id,
                    "arxiv_id": row.arxiv_id,
                    "content_hash": row.content_hash,
                }
                for row in batch
            ],
            **params,
        )
        best.extend(candidate(papers[r["id"]], r["score"]) for r in records)
        best.sort(key=_rank_key)
        del best[limit:]
    return best
