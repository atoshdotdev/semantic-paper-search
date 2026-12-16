from datetime import UTC, date, datetime
from html import unescape
from re import search as find_match
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from semantic_paper_search.database import get_db
from semantic_paper_search.main import app
from semantic_paper_search.models import Paper
from semantic_paper_search.search.schemas import PaperSummary, SearchHit, SearchPage
from semantic_paper_search.web import views


@pytest.fixture
def db(monkeypatch):
    session = Mock(spec=Session)
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: session)
    return session


@pytest.fixture
def paper():
    return Paper(
        id=12,
        arxiv_id="cs/0601001",
        title="A <b>paper</b>",
        abstract="Research methods. " * 30 + "<strong>Full abstract ending</strong>",
        authors=[{"given": "Ada", "family": "<Lovelace>"}],
        categories=["cs.IR", "cs.AI"],
        submitted_at=datetime(2006, 1, 1, tzinfo=UTC),
        source_updated_at=None,
        doi="10.1000/example",
    )


def test_search_full_page_and_fragment_share_validated_url_state(
    db, paper, monkeypatch
):
    requests = []

    def search(_db, _encoder, request):
        requests.append(request)
        return SearchPage(
            mode=request.mode,
            page=request.page,
            page_size=request.page_size,
            has_more=True,
            results=[SearchHit(paper=PaperSummary.model_validate(paper), score=0.5)],
        )

    monkeypatch.setattr(views, "search", search)
    client = TestClient(app)
    url = "/search?query=methods&mode=keyword&sort=newest&categories=cs.IR%2Ccs.AI&date_from=&page_size=5"
    full = client.get(url)
    fragment = client.get(url, headers={"HX-Request": "true"})
    history = client.get(
        url, headers={"HX-Request": "true", "HX-History-Restore-Request": "true"}
    )

    assert full.status_code == fragment.status_code == history.status_code == 200
    assert "<!doctype html>" in full.text and "<!doctype html>" in history.text
    assert "<!doctype html>" not in fragment.text
    assert find_match(r'<form\b[^>]*\bid="search-form"', fragment.text)
    assert find_match(r'<option\s+value="keyword"\s+selected\b', fragment.text)
    assert find_match(r'<option\s+value="newest"\s+selected\b', fragment.text)
    assert 'value="cs.IR" form="search-form" checked' in fragment.text
    assert 'value="cs.AI" form="search-form" checked' in fragment.text
    assert "2 categories selected" in fragment.text
    assert "Information Retrieval" in fragment.text
    assert 'class="icon lucide lucide-search"' in fragment.text
    assert "HX-Request" in fragment.headers["vary"]
    assert "A &lt;b&gt;paper&lt;/b&gt;" in fragment.text
    assert "Full abstract ending" not in fragment.text
    next_link = find_match(r'<a\s+href="([^"]+)"[^>]+rel="next"', fragment.text)
    assert next_link
    next_query = parse_qs(urlsplit(unescape(next_link[1])).query)
    assert next_query["categories"] == ["cs.IR", "cs.AI"]
    assert next_query["query"] == ["methods"] and next_query["page"] == ["2"]
    assert next_query["sort"] == ["newest"]
    assert all(request.categories == ["cs.IR", "cs.AI"] for request in requests)
    assert all(request.date_from is None for request in requests)


def test_validation_and_database_errors_return_html(db, monkeypatch):
    client = TestClient(app)
    invalid = client.get(
        "/search?query=%3Cem%3E&date_from=2006-01-02&date_to=2006-01-01",
        headers={"HX-Request": "true"},
    )
    assert invalid.status_code == 422
    assert "Check your search filters" in invalid.text
    assert "date_from must be on or before date_to" in invalid.text
    assert 'value="&lt;em&gt;"' in invalid.text
    bad_size = client.get("/search?page_size=0")
    assert bad_size.status_code == 422
    assert 'name="page_size" value="20"' in bad_size.text

    def unavailable(*args):
        raise SQLAlchemyError("private database error")

    monkeypatch.setattr(views, "search", unavailable)
    failure = client.get("/search?query=methods", headers={"HX-Request": "true"})
    assert failure.status_code == 503
    assert "Database unavailable" in failure.text
    assert "private database error" not in failure.text
    assert 'value="methods"' in failure.text


def test_empty_results_and_paper_details(db, paper, monkeypatch):
    monkeypatch.setattr(
        views,
        "search",
        lambda *_: SearchPage(
            mode="keyword", page=1, page_size=20, has_more=False, results=[]
        ),
    )
    client = TestClient(app)
    assert "No papers found" in client.get("/search?query=missing").text
    db.scalar.return_value = paper
    detail = client.get("/papers/12")
    assert detail.status_code == 200
    assert "Full abstract ending&lt;/strong&gt;" in detail.text
    assert "Ada &lt;Lovelace&gt;" in detail.text
    assert "https://arxiv.org/pdf/cs/0601001" in detail.text
    assert "https://doi.org/10.1000/example" in detail.text
    assert (
        "Information Retrieval" in detail.text
        and "Artificial Intelligence" in detail.text
    )
    assert "Last updated" not in detail.text

    db.scalar.return_value = None
    assert client.get("/papers/123").status_code == 404
    assert "Page not found" in client.get("/missing-page").text
    assert client.get("/api/missing-page").json() == {"detail": "Not Found"}


def test_related_and_stats_pages(db, paper, monkeypatch):
    client = TestClient(app)
    db.scalar.return_value = paper
    monkeypatch.setattr(
        views,
        "similar_papers",
        lambda *_: SearchPage(
            mode="similar", page=1, page_size=20, has_more=False, results=[]
        ),
    )
    response = client.get("/papers/12/similar", headers={"HX-Request": "true"})
    assert response.status_code == 200
    assert "No similar papers" in response.text
    assert "<!doctype html>" not in response.text

    monkeypatch.setattr(views, "count_current", lambda *_: 981)
    counts, categories = Mock(), Mock()
    counts.one.return_value = (1000, 990)
    categories.all.return_value = [("cs.IR", 500)]
    db.execute.side_effect = [counts, categories]
    db.scalar.return_value = date(2026, 11, 1)
    stats = client.get("/stats")
    assert stats.status_code == 200
    assert "981" in stats.text and "Missing or stale" in stats.text
    assert "1,000" in stats.text and "990" in stats.text and "Nov 1, 2026" in stats.text
    assert "categories=cs.IR" in stats.text
    assert "Information Retrieval" in stats.text
