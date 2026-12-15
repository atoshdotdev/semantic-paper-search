from datetime import UTC, date, datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from semantic_paper_search.database import get_db
from semantic_paper_search.embeddings import DIMENSIONS
from semantic_paper_search.main import app
from semantic_paper_search.models import Paper
from semantic_paper_search.search import routes
from semantic_paper_search.search.repository import Candidate
from semantic_paper_search.search.schemas import SearchFilters, SearchRequest
from semantic_paper_search.search.service import fuse_rankings, search, similar_papers


def vector(first: float, second: float) -> np.ndarray:
    embedding = np.zeros(DIMENSIONS, dtype=np.float32)
    embedding[:2] = (first, second)
    return embedding


class FakeEncoder:
    model_revision = "fixture"
    preprocessing_version = "fixture-v1"

    def __init__(self) -> None:
        self.queries: list[str] = []

    def encode_query(self, query: str) -> np.ndarray:
        self.queries.append(query)
        return vector(1, 0)


@pytest.fixture
def corpus(database, graph):
    rows = [
        (
            1,
            1,
            "LHC beam calibration",
            "An experiment at the collider.",
            ["cs.AI"],
            (0.6, 0.8),
        ),
        (
            2,
            1,
            "Collider observations",
            "We perform LHC beam calibration.",
            ["cs.LG"],
            (0, 1),
        ),
        (
            3,
            2,
            "Finding related scholarly articles",
            "A paper recommender.",
            ["cs.IR"],
            (1, 0),
        ),
        (
            4,
            2,
            "Withdrawn LHC beam calibration",
            "An inactive paper.",
            ["cs.LG"],
            (1, 0),
        ),
        (5, 3, "Stale vector", "The source text changed.", ["cs.LG"], (1, 0)),
        (
            6,
            2,
            "Related publications",
            "Similar scientific work.",
            ["cs.CL", "cs.LG"],
            (1, 0),
        ),
        (7, 3, "Incompatible vector", "Encoded by an older model.", ["cs.LG"], (1, 0)),
        (8, 4, "Recent paper", "An active paper with no vector.", ["cs.LG"], None),
    ]
    with database.begin() as session:
        for paper_id, day, title, abstract, categories, components in rows:
            session.add(
                Paper(
                    id=paper_id,
                    arxiv_id=f"2405.{paper_id:05d}",
                    title=title,
                    abstract=abstract,
                    authors=[],
                    categories=categories,
                    primary_category=categories[0],
                    submitted_at=datetime(2024, 5, day, 23, 59, 59, tzinfo=UTC),
                    content_hash=f"hash-{paper_id}",
                    active=paper_id != 4,
                )
            )
    graph.execute_query(
        """
        UNWIND $rows AS row CREATE (p:Publication) SET p = row
        """,
        rows=[
            {
                "arxiv_id": f"2405.{paper_id:05d}",
                "active": True,
                "embedding": vector(*components).tolist(),
                "model_revision": "old"
                if paper_id == 7
                else FakeEncoder.model_revision,
                "preprocessing_version": FakeEncoder.preprocessing_version,
                "content_hash": "stale" if paper_id == 5 else f"hash-{paper_id}",
                "embedding_content_hash": "stale"
                if paper_id == 5
                else f"hash-{paper_id}",
            }
            for paper_id, *_, components in rows
            if components is not None
        ],
    )
    return database


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": "x" * 501},
        {"query": "abc\x00def"},
        {"mode": "fuzzy"},
        {"sort": "fastest"},
        {"categories": ["cs.AI invalid"]},
        {"categories": ["cs.AI"] * 21},
        {"date_from": "0"},
        {"date_from": date(2024, 5, 2), "date_to": date(2024, 5, 1)},
        {"page": 0},
        {"page_size": 51},
        {"page": 21, "page_size": 50},
    ],
)
def test_invalid_search_requests(kwargs) -> None:
    with pytest.raises(ValidationError):
        SearchRequest.model_validate(kwargs)


def test_rrf_deduplicates_identical_ids_and_breaks_ties_by_id() -> None:
    now = datetime(2024, 5, 1, tzinfo=UTC)
    first, second, third = [Candidate(id_, now, 0.5) for id_ in (1, 2, 3)]
    fused = fuse_rankings([second, first, third], [first, second])
    assert [item.id for item in fused] == [1, 2, 3]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[2].score == pytest.approx(1 / 63)


def test_keyword_title_acronym_and_no_matches(corpus) -> None:
    encoder = FakeEncoder()
    with corpus() as session:
        for query in ('"LHC beam calibration"', "LHC"):
            result = search(
                session, encoder, SearchRequest(query=query, mode="keyword")
            )
            assert [hit.paper.id for hit in result.results] == [1, 2]
            title_score, abstract_score = (hit.score for hit in result.results)
            assert title_score is not None and abstract_score is not None
            assert title_score > abstract_score
        for query in ("unmatchedtoken12345", '"""', "the and of"):
            result = search(
                session, encoder, SearchRequest(query=query, mode="keyword")
            )
            assert result.results == [] and not result.has_more
    assert encoder.queries == []


def test_semantic_paraphrase_filters_and_stable_pages(corpus) -> None:
    encoder = FakeEncoder()
    query = "recommend papers covering a similar topic"
    with corpus() as session:
        first = search(
            session, encoder, SearchRequest(query=query, mode="semantic", page_size=1)
        )
        second = search(
            session,
            encoder,
            SearchRequest(query=query, mode="semantic", page_size=1, page=2),
        )
        rest = search(session, encoder, SearchRequest(query=query, mode="semantic"))
        assert [hit.paper.id for hit in rest.results] == [3, 6, 1, 2]
        assert first.results[0].paper.id == 3 and first.has_more
        assert second.results[0].paper.id == 6 and second.has_more
        assert first.results[0].score == pytest.approx(1)
        filtered = search(
            session,
            encoder,
            SearchRequest(
                query="LHC",
                mode="hybrid",
                categories=["cs.LG", "math.GT"],
                date_from=date(2024, 5, 2),
                date_to=date(2024, 5, 2),
            ),
        )
        assert [hit.paper.id for hit in filtered.results] == [6]
        combined = search(session, encoder, SearchRequest(query="LHC", mode="hybrid"))
        assert [hit.paper.id for hit in combined.results] == [1, 2, 3, 6]
    assert encoder.queries == [query, query, query, "LHC", "LHC"]


def test_recent_and_requested_date_sort(corpus) -> None:
    encoder = FakeEncoder()
    with corpus() as session:
        recent = search(session, encoder, SearchRequest(query="  ", page_size=3))
        newest = search(
            session,
            encoder,
            SearchRequest(query="science", mode="semantic", sort="newest"),
        )
        oldest = search(
            session,
            encoder,
            SearchRequest(query="science", mode="semantic", sort="oldest"),
        )
    assert recent.mode == "recent" and recent.has_more
    assert [hit.paper.id for hit in recent.results] == [8, 5, 7]
    assert all(hit.score is None for hit in recent.results)
    assert [hit.paper.id for hit in newest.results] == [3, 6, 1, 2]
    assert [hit.paper.id for hit in oldest.results] == [1, 2, 3, 6]
    assert encoder.queries == ["science", "science"]


def test_related_papers_use_stored_vectors_without_encoding(corpus) -> None:
    encoder = FakeEncoder()
    with corpus() as session:
        similar = similar_papers(session, encoder, 3, SearchFilters(page_size=1))
        assert similar is not None
        assert [hit.paper.id for hit in similar.results] == [6]
        assert similar.has_more
        missing_vector = similar_papers(session, encoder, 8, SearchFilters())
        assert missing_vector is not None and missing_vector.results == []
        assert similar_papers(session, encoder, 4, SearchFilters()) is None
    assert encoder.queries == []


def test_api_rejects_invalid_filters(monkeypatch) -> None:
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: None)
    client = TestClient(app)
    assert (
        client.get("/api/search", params={"categories": "bad code"}).status_code == 422
    )
    assert client.get("/api/search", params={"page": 0}).status_code == 422
    assert client.get("/api/papers/0/similar").status_code == 422


def test_api_returns_filtered_results_and_not_found(corpus, monkeypatch) -> None:
    def get_test_db():
        with corpus() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_db, get_test_db)
    monkeypatch.setattr(routes, "encoder", FakeEncoder())
    client = TestClient(app)
    response = client.get(
        "/api/search",
        params=[
            ("query", "LHC"),
            ("mode", "keyword"),
            ("categories", "cs.LG"),
            ("categories", "math.GT"),
        ],
    )
    assert response.status_code == 200
    assert [hit["paper"]["id"] for hit in response.json()["results"]] == [2]
    assert client.get("/api/papers/4/similar").status_code == 404


def test_invalid_embeddings_and_score_range():
    from semantic_paper_search.graph import valid_vector
    from semantic_paper_search.search.vector_repository import candidate

    for invalid in ([1], vector(0, 0), vector(np.nan, 0), vector(0, np.inf)):
        with pytest.raises(ValueError):
            valid_vector(invalid)
    row = Candidate(7, datetime.now(UTC), None)
    assert [candidate(row, score).score for score in [0, 0.5, 1]] == [-1, 0, 1]


def test_negative_cosine_and_filtered_exact_limit(corpus, graph):
    from semantic_paper_search.search.vector_repository import semantic_candidates

    graph.execute_query(
        "CREATE (:Publication {arxiv_id:'citation', embedding:$vector})",
        vector=vector(-1, 0).tolist(),
    )
    with corpus() as session:
        hits = semantic_candidates(
            session,
            vector(-1, 0),
            SearchFilters(categories=["cs.AI"]),
            FakeEncoder.model_revision,
            FakeEncoder.preprocessing_version,
            1,
        )
        assert len(hits) == 1 and hits[0].id == 1
        assert hits[0].score == pytest.approx(-0.6)
