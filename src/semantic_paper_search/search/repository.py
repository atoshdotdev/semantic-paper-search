from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy import func, literal_column, select
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from semantic_paper_search.models import Paper
from semantic_paper_search.search.schemas import SearchFilters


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
