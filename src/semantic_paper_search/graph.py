"""Shared publication identity and MiniLM projection in the GraphRAG database."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import LiteralString, cast

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from semantic_paper_search.embeddings import DIMENSIONS
from semantic_paper_search.graphrag.clients import get_neo4j
from semantic_paper_search.graphrag.seed import CONSTRAINTS, CREATE_FULLTEXT_INDEX
from semantic_paper_search.models import Paper

INDEX = "publication_embedding"
CREATE_VECTOR_INDEX = f"""
CREATE VECTOR INDEX {INDEX} IF NOT EXISTS FOR (p:Publication) ON (p.embedding)
OPTIONS {{indexConfig: {{`vector.dimensions`: {DIMENSIONS},
                        `vector.similarity_function`: 'cosine'}}}}
"""

# Each row carries the canonical hash, even when the graph is internally consistent.
CURRENT = """
UNWIND $rows AS row
MATCH (p:Publication {arxiv_id: row.arxiv_id})
WHERE p.active AND p.content_hash = row.content_hash
  AND p.embedding_content_hash = row.content_hash
  AND p.model_revision = $revision AND p.preprocessing_version = $version
  AND size(p.embedding) = $dimensions
"""


@contextmanager
def driver_lifetime() -> Iterator[None]:
    try:
        yield
    finally:
        if get_neo4j.cache_info().currsize:
            get_neo4j().close()
            get_neo4j.cache_clear()


def initialize_graph() -> None:
    driver = get_neo4j()
    for statement in (*CONSTRAINTS, CREATE_FULLTEXT_INDEX, CREATE_VECTOR_INDEX):
        # Schema statements are built exclusively from fixed application constants.
        driver.execute_query(cast(LiteralString, statement))
    driver.execute_query("CALL db.awaitIndexes(120)")


def valid_vector(vector) -> list[float]:
    values = np.asarray(vector, dtype=np.float32)
    if (
        values.shape != (DIMENSIONS,)
        or not np.isfinite(values).all()
        or not values.any()
    ):
        raise ValueError(f"expected a finite nonzero {DIMENSIONS}-dimensional vector")
    return values.tolist()


def current_ids(rows: list[dict], encoder) -> set[str]:
    records, _, _ = get_neo4j().execute_query(
        CURRENT + "RETURN p.arxiv_id AS id",
        rows=rows,
        dimensions=DIMENSIONS,
        revision=encoder.model_revision,
        version=encoder.preprocessing_version,
    )
    return {record["id"] for record in records}


def count_current(session: Session, encoder) -> int:
    papers = session.execute(
        select(Paper.arxiv_id, Paper.content_hash)
        .where(Paper.active)
        .execution_options(yield_per=2000)
    )
    return sum(
        len(current_ids([dict(row) for row in batch], encoder))
        for batch in papers.mappings().partitions()
    )
