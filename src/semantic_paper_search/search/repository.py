from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
from pgvector import Vector as PGVector
from pgvector.sqlalchemy import Vector
from sqlalchemy import and_, cast, func, literal, literal_column, select
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from semantic_paper_search.embeddings import DIMENSIONS
from semantic_paper_search.models import Paper, PaperEmbeddingMiniLM
from semantic_paper_search.search.schemas import SearchFilters

EMBEDDING = PaperEmbeddingMiniLM


@dataclass(frozen=True)
class Candidate:
    id: int
    submitted_at: datetime
    score: float | None


def paper_filters(filters: SearchFilters) -> list[ColumnElement[bool]]:
    conditions: list[ColumnElement[bool]] = [Paper.active.is_(True)]
    if filters.categories:
        conditions.append(Paper.categories.overlap(filters.categories))
    if filters.date_from:
        conditions.append(
            Paper.submitted_at >= datetime.combine(filters.date_from, time.min, UTC)
        )
    if filters.date_to and filters.date_to < date.max:
        end = datetime.combine(filters.date_to + timedelta(days=1), time.min, UTC)
        conditions.append(Paper.submitted_at < end)
    return conditions


def vector_matches_paper(model_revision: str, preprocessing_version: str):
    return and_(
        EMBEDDING.content_hash == Paper.content_hash,
        EMBEDDING.model_revision == model_revision,
        EMBEDDING.preprocessing_version == preprocessing_version,
    )


def keyword_candidates(
    session: Session, query: str, filters: SearchFilters, limit: int
) -> list[Candidate]:
    terms = func.websearch_to_tsquery(literal_column("'english'::regconfig"), query)
    rank = func.ts_rank_cd(Paper.search_vector, terms)
    rows = session.execute(
        select(Paper.id, Paper.submitted_at, rank)
        .where(
            *paper_filters(filters),
            func.numnode(terms) > 0,
            Paper.search_vector.bool_op("@@")(terms),
        )
        .order_by(rank.desc(), Paper.id)
        .limit(limit)
    )
    return [
        Candidate(id_, submitted_at, float(score)) for id_, submitted_at, score in rows
    ]


def vector_statement(
    vector: np.ndarray | list[float],
    filters: SearchFilters,
    model_revision: str,
    preprocessing_version: str,
    limit: int,
    *,
    exclude: int | None = None,
    approximate: bool = False,
):
    distance = EMBEDDING.embedding.cosine_distance(
        cast(literal(PGVector(vector).to_text()), Vector(DIMENSIONS))
    )
    query = (
        select(Paper.id, Paper.submitted_at, (1 - distance).label("similarity"))
        .select_from(EMBEDDING)
        .join(Paper, Paper.id == EMBEDDING.paper_id)
        .where(
            *paper_filters(filters),
            vector_matches_paper(model_revision, preprocessing_version),
        )
    )
    if exclude is not None:
        query = query.where(Paper.id != exclude)
    if approximate:
        query = query.order_by(distance)
    else:
        query = query.order_by(distance + literal_column("0.0"), Paper.id)
    return query.limit(limit)


def semantic_candidates(
    session: Session,
    vector: np.ndarray | list[float],
    filters: SearchFilters,
    model_revision: str,
    preprocessing_version: str,
    limit: int,
    *,
    exclude: int | None = None,
) -> list[Candidate]:
    rows = session.execute(
        vector_statement(
            vector,
            filters,
            model_revision,
            preprocessing_version,
            limit,
            exclude=exclude,
        )
    )
    return [
        Candidate(id_, submitted_at, float(score)) for id_, submitted_at, score in rows
    ]


def recent_candidates(
    session: Session, filters: SearchFilters, limit: int
) -> list[Candidate]:
    rows = session.execute(
        select(Paper.id, Paper.submitted_at)
        .where(*paper_filters(filters))
        .order_by(Paper.submitted_at.desc(), Paper.id)
        .offset(filters.offset)
        .limit(limit)
    )
    return [Candidate(id_, submitted_at, None) for id_, submitted_at in rows]
