import json
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from neo4j import Driver
from neo4j.exceptions import ServiceUnavailable

from semantic_paper_search.graphrag.answer import (
    LLMAnswer,
    answer_question,
    build_context,
    cited_numbers,
    plan_query,
)
from semantic_paper_search.graphrag.clients import get_http, get_neo4j, get_settings
from semantic_paper_search.graphrag.config import GraphRAGSettings
from semantic_paper_search.graphrag.retriever import NEIGHBORS, PaperFacts, QueryPlan
from semantic_paper_search.main import app

SETTINGS = GraphRAGSettings(
    _env_file=None, ollama_url="http://ollama.test", ollama_model="qwen3:8b"
)

CHADDAD = {
    "arxiv_id": "2211.09317",
    "title": "Explainable, Domain-Adaptive, and Federated AI in Medicine",
    "year": 2023,
    "url": "https://arxiv.org/abs/2211.09317",
    "abstract": "Trust in medicine.",
    "authors": [
        {
            "id": "A1",
            "name": "Ahmad Chaddad",
            "position": "first",
            "institutions": ["École de Technologie Supérieure"],
        }
    ],
    "topics": ["Explainable Artificial Intelligence (XAI)"],
    "cites": [{"arxiv_id": "2306.06029", "title": "HiTZ@Antidote"}],
}
HITZ = {
    "arxiv_id": "2306.06029",
    "title": "HiTZ@Antidote",
    "year": 2023,
    "url": "https://arxiv.org/abs/2306.06029",
    "authors": [{"id": "A2", "name": "Rodrigo Agerri", "position": "first"}],
}


def neo4j_with(*rows: dict) -> Mock:
    """A fake Neo4j: every search finds all `rows`, the facts query returns them."""

    def execute_query(cypher: str, **kwargs):
        if cypher == NEIGHBORS:
            data = []
        elif "UNWIND" in cypher:
            data = [row for row in rows if row["arxiv_id"] in kwargs["ids"]]
        else:
            data = [{"id": row["arxiv_id"]} for row in rows]
        return [Mock(data=Mock(return_value=item)) for item in data], None, None

    driver = Mock(spec=Driver)
    driver.execute_query.side_effect = execute_query
    return driver


def ollama(keywords: str, answer: dict | None = None, log: list | None = None):
    """A fake Ollama: the first call gets keywords, the second gets the answer."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if log is not None:
            log.append(body)
        if "keywords" in body["format"]["properties"]:
            content = {"keywords": keywords}
        else:
            content = answer
        return httpx.Response(200, json={"message": {"content": json.dumps(content)}})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_plan_query_uses_the_llm_keywords() -> None:
    client = ollama("explainable  AI medicine")

    plan = plan_query(client, SETTINGS, "Кој работи на XAI?")

    assert plan == QueryPlan(keywords="explainable AI medicine")


def test_plan_query_keeps_the_entities_from_the_llm() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        plan = {"keywords": "", "authors": ["Wojciech Samek"], "institutions": []}
        return httpx.Response(200, json={"message": {"content": json.dumps(plan)}})

    client = httpx.Client(transport=httpx.MockTransport(handler))

    plan = plan_query(client, SETTINGS, "Што напишал Wojciech Samek?")

    assert plan.authors == ["Wojciech Samek"]
    assert plan.keywords == ""
    assert plan.follow_citations is False


def test_plan_query_adds_titles_quoted_in_the_question() -> None:
    client = ollama("explainable AI survey")

    plan = plan_query(
        client, SETTINGS, "Кои трудови ги цитира „A Survey on XAI: Toward Medical XAI“?"
    )

    assert plan.titles == ["A Survey on XAI: Toward Medical XAI"]


def test_plan_query_falls_back_to_the_question_when_the_llm_fails() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    )

    plan = plan_query(client, SETTINGS, "explainable AI")

    assert plan == QueryPlan(keywords="explainable AI")


def test_plan_query_searches_the_question_when_the_plan_is_empty() -> None:
    plan = plan_query(ollama(""), SETTINGS, "explainable AI")

    assert plan.keywords == "explainable AI"


def test_build_context_numbers_papers_with_their_graph_facts() -> None:
    context = build_context([PaperFacts(**CHADDAD), PaperFacts(**HITZ)])

    assert context.startswith(
        "[1] Explainable, Domain-Adaptive, and Federated AI in Medicine (2023), "
        "arXiv:2211.09317\n"
        "Authors: Ahmad Chaddad (École de Technologie Supérieure)\n"
        "Topics: Explainable Artificial Intelligence (XAI)\n"
        "Cites: [2] HiTZ@Antidote\n"
        "Abstract: Trust in medicine."
    )
    assert "\n\n[2] HiTZ@Antidote (2023), arXiv:2306.06029" in context


def test_build_context_shows_citations_in_both_directions() -> None:
    hitz = {
        **HITZ,
        "cited_by": [
            {"arxiv_id": "2211.09317", "title": "Explainable AI in Medicine"},
            {"arxiv_id": "9999.00001", "title": "Not a source"},
        ],
    }

    context = build_context([PaperFacts(**CHADDAD), PaperFacts(**hitz)])

    assert "Cited by: [1] Explainable AI in Medicine; Not a source" in context


def test_build_context_shortens_long_citation_lists() -> None:
    many = [{"arxiv_id": f"2401.{n:05d}", "title": f"P{n}"} for n in range(15)]

    context = build_context([PaperFacts(**{**HITZ, "cited_by": many})])

    assert "P11; and 3 more" in context
    assert "P12" not in context


def test_build_context_names_at_most_three_authors() -> None:
    many = {
        **HITZ,
        "authors": [
            {"id": f"A{i}", "name": f"Author {i}", "position": "middle"}
            for i in range(1, 6)
        ],
    }

    context = build_context([PaperFacts(**many)])

    assert "Authors: Author 1; Author 2; Author 3; and 2 more\n" in context
    assert "Author 4" not in context


def test_cited_numbers_reads_the_text_and_drops_unknown_sources() -> None:
    reply = LLMAnswer(answer="Agerri [2][9] and Chaddad [1][2].", sufficient_data=True)

    assert cited_numbers(reply, count=2) == [1, 2]


def test_cited_numbers_ignores_sources_that_the_text_never_cites() -> None:
    reply = LLMAnswer(
        answer="The sources do not mention this author.", sufficient_data=False
    )

    assert cited_numbers(reply, count=5) == []


def test_answer_question_returns_only_cited_sources() -> None:
    log: list[dict] = []
    client = ollama(
        "explainable AI medicine",
        {"answer": "Ahmad Chaddad works on it [1].", "sufficient_data": True},
        log,
    )

    result = answer_question(
        neo4j_with(CHADDAD, HITZ), client, SETTINGS, "Who works on XAI?"
    )

    assert result.sufficient_data is True
    assert result.search_terms == "explainable AI medicine"
    assert [(p.number, p.arxiv_id) for p in result.publications] == [(1, "2211.09317")]
    assert [a.name for a in result.authors] == ["Ahmad Chaddad"]
    assert "(Ahmad Chaddad)-[:AUTHORED]->(2211.09317)" in result.graph_paths
    assert "(2211.09317)-[:CITES]->(2306.06029)" not in result.graph_paths
    assert "[1] Explainable" in log[1]["messages"][1]["content"]
    assert log[1]["messages"][1]["content"].endswith("Question: Who works on XAI?")


def test_answer_question_without_papers_skips_the_answer_call() -> None:
    log: list[dict] = []

    result = answer_question(
        neo4j_with(), ollama("quantum gastronomy", log=log), SETTINGS, "Кој готви?"
    )

    assert result.sufficient_data is False
    assert result.answer.startswith("Нема доволно податоци")
    assert result.publications == []
    assert len(log) == 1


def test_answer_question_is_insufficient_when_nothing_is_cited() -> None:
    client = ollama(
        "explainable AI", {"answer": "Probably many people.", "sufficient_data": True}
    )

    result = answer_question(neo4j_with(CHADDAD), client, SETTINGS, "Who?")

    assert result.sufficient_data is False
    assert result.publications == []


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch):
    def use(driver: Mock, client: httpx.Client) -> TestClient:
        overrides = {
            get_neo4j: lambda: driver,
            get_http: lambda: client,
            get_settings: lambda: SETTINGS,
        }
        for dependency, override in overrides.items():
            monkeypatch.setitem(app.dependency_overrides, dependency, override)
        return TestClient(app)

    return use


def test_ask_endpoint_answers_with_sources(api) -> None:
    client = ollama(
        "explainable AI medicine",
        {"answer": "Ahmad Chaddad [1].", "sufficient_data": True},
    )

    response = api(neo4j_with(CHADDAD), client).post(
        "/api/ask", json={"question": "Who works on explainable AI in medicine?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Ahmad Chaddad [1]."
    assert body["publications"][0]["url"] == "https://arxiv.org/abs/2211.09317"


def test_ask_endpoint_reports_an_unavailable_graph(api) -> None:
    driver = Mock(spec=Driver)
    driver.execute_query.side_effect = ServiceUnavailable("connection refused")

    response = api(driver, ollama("xai")).post("/api/ask", json={"question": "XAI?"})

    assert response.status_code == 503


def test_ask_endpoint_reports_an_unavailable_llm(api) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(refuse))

    response = api(neo4j_with(CHADDAD), client).post(
        "/api/ask", json={"question": "Who works on XAI?"}
    )

    assert response.status_code == 503


@pytest.mark.parametrize(
    "body",
    [
        {"question": "  "},
        {"question": "ab"},
        {"question": "x" * 501},
        {"question": "Who works on\x00 AI?"},
        {"question": "Who works on AI?", "extra": 1},
        {},
    ],
)
def test_ask_endpoint_rejects_invalid_questions(body: dict) -> None:
    assert TestClient(app).post("/api/ask", json=body).status_code == 422
