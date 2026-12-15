from collections import defaultdict
from typing import Protocol

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from semantic_paper_search.models import Paper
from semantic_paper_search.search.repository import (
    Candidate,
    keyword_candidates,
    paper_filters,
    recent_candidates,
)
from semantic_paper_search.search.schemas import (
    HYBRID_CANDIDATES,
    HYBRID_RRF_K,
    RESULT_WINDOW,
    PaperSummary,
    ResultMode,
    SearchFilters,
    SearchHit,
    SearchPage,
    SearchRequest,
)
from semantic_paper_search.search.vector_repository import (
    semantic_candidates,
    source_vector,
)


class QueryEncoder(Protocol):
    @property
    def model_revision(self) -> str: ...

    @property
    def preprocessing_version(self) -> str: ...

    def encode_query(self, query: str) -> np.ndarray: ...


def fuse_rankings(
    lexical: list[Candidate], semantic: list[Candidate]
) -> list[Candidate]:
    scores: defaultdict[int, float] = defaultdict(float)
    dates = {}
    for ranking in (lexical, semantic):
        for rank, candidate in enumerate(ranking, start=1):
            scores[candidate.id] += 1 / (HYBRID_RRF_K + rank)
            dates[candidate.id] = candidate.submitted_at
    return [
        Candidate(id_, dates[id_], score)
        for id_, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ]


def search(
    session: Session, encoder: QueryEncoder, request: SearchRequest
) -> SearchPage:
    offset = request.offset
    page_end = min(offset + request.page_size + 1, RESULT_WINDOW)
    if not request.query:
        recent = recent_candidates(session, request, page_end - offset)
        return make_page(session, request, "recent", recent)

    if request.mode == "hybrid" and offset >= HYBRID_CANDIDATES * 2:
        return make_page(session, request, request.mode, [])

    rank_limit = RESULT_WINDOW if request.sort != "relevance" else page_end
    if request.mode == "hybrid":
        rank_limit = HYBRID_CANDIDATES

    candidates = []
    if request.mode in ("keyword", "hybrid"):
        candidates = keyword_candidates(session, request.query, request, rank_limit)
    if request.mode in ("semantic", "hybrid"):
        vector = encoder.encode_query(request.query)
        neighbors = semantic_candidates(
            session,
            vector,
            request,
            encoder.model_revision,
            encoder.preprocessing_version,
            rank_limit,
        )
        candidates = (
            fuse_rankings(candidates, neighbors)
            if request.mode == "hybrid"
            else neighbors
        )

    if request.sort == "newest":
        candidates.sort(
            key=lambda candidate: (candidate.submitted_at, -candidate.id), reverse=True
        )
    elif request.sort == "oldest":
        candidates.sort(key=lambda candidate: (candidate.submitted_at, candidate.id))
    return make_page(session, request, request.mode, candidates[offset:page_end])


def similar_papers(
    session: Session, encoder: QueryEncoder, paper_id: int, request: SearchFilters
) -> SearchPage | None:
    source = session.execute(
        select(Paper.arxiv_id, Paper.content_hash).where(
            Paper.id == paper_id, Paper.active.is_(True)
        )
    ).one_or_none()
    if source is None:
        return None
    page_end = min(request.offset + request.page_size + 1, RESULT_WINDOW)
    candidates = []
    if (embedding := source_vector(source, encoder)) is not None:
        candidates = semantic_candidates(
            session,
            embedding,
            request,
            encoder.model_revision,
            encoder.preprocessing_version,
            page_end,
            exclude=paper_id,
        )
    return make_page(session, request, "similar", candidates[request.offset : page_end])


def make_page(
    session: Session,
    request: SearchFilters,
    mode: ResultMode,
    candidates: list[Candidate],
) -> SearchPage:
    page = candidates[: request.page_size]
    papers = {}
    if page:
        papers = {
            paper.id: paper
            for paper in session.scalars(
                select(Paper).where(
                    Paper.id.in_([item.id for item in page]), *paper_filters(request)
                )
            )
        }
    return SearchPage(
        mode=mode,
        page=request.page,
        page_size=request.page_size,
        has_more=len(candidates) > request.page_size,
        results=[
            SearchHit(
                paper=PaperSummary.model_validate(papers[item.id]), score=item.score
            )
            for item in page
            if item.id in papers
        ],
    )
