import json
from unittest.mock import Mock

import httpx
import numpy as np
from neo4j import Driver

from semantic_paper_search.embeddings import DIMENSIONS
from semantic_paper_search.graphrag.baseline import (
    answer_baseline,
    build_text_context,
    vector_retrieve,
)
from semantic_paper_search.graphrag.config import GraphRAGSettings

SETTINGS = GraphRAGSettings(
    _env_file=None, ollama_url="http://ollama.test", ollama_model="qwen3:8b"
)

PAPER = {
    "arxiv_id": "2304.04780",
    "title": "A Review on Explainable Artificial Intelligence for Healthcare",
    "year": 2023,
    "url": "https://arxiv.org/abs/2304.04780",
    "abstract": "XAI in medicine.",
    "score": 0.91,
}
OTHER = {
    "arxiv_id": "2307.13601",
    "title": "Explainable Artificial Intelligence",
    "year": 2021,
    "url": "https://arxiv.org/abs/2307.13601",
    "score": 0.80,
}


class FakeEncoder:
    def __init__(self) -> None:
        self.questions: list[str] = []

    def encode_query(self, query: str) -> np.ndarray:
        self.questions.append(query)
        return np.full(DIMENSIONS, 0.05, dtype=np.float32)


def neo4j_with(*rows: dict) -> Mock:
    driver = Mock(spec=Driver)
    records = [Mock(data=Mock(return_value=row)) for row in rows]
    driver.execute_query.return_value = (records, None, None)
    return driver


def ollama(answer: dict, log: list | None = None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if log is not None:
            log.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(answer)}})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_vector_retrieve_sends_the_vector_to_the_index() -> None:
    driver = neo4j_with(PAPER)

    papers = vector_retrieve(driver, np.full(DIMENSIONS, 0.05), limit=3)

    assert [p.arxiv_id for p in papers] == ["2304.04780"]
    kwargs = driver.execute_query.call_args.kwargs
    assert kwargs["index"] == "publication_embedding"
    assert kwargs["limit"] == 3
    assert len(kwargs["vector"]) == DIMENSIONS


def test_text_context_has_no_graph_facts() -> None:
    context = build_text_context(
        vector_retrieve(neo4j_with(PAPER, OTHER), np.ones(DIMENSIONS))
    )

    assert context.startswith("[1] A Review on Explainable")
    assert "Abstract: XAI in medicine." in context
    assert "[2] Explainable Artificial Intelligence (2021)" in context
    for graph_fact in ("Authors:", "Topics:", "Cites:"):
        assert graph_fact not in context


def test_answer_baseline_keeps_only_cited_papers() -> None:
    log: list = []
    encoder = FakeEncoder()
    client = ollama(
        {
            "answer": "A review covers XAI in medicine [1].",
            "sufficient_data": True,
        },
        log,
    )

    response = answer_baseline(
        neo4j_with(PAPER, OTHER), client, SETTINGS, encoder, "XAI in medicine?"
    )

    assert encoder.questions == ["XAI in medicine?"]
    assert [p.arxiv_id for p in response.publications] == ["2304.04780"]
    assert response.sufficient_data is True
    assert response.authors == [] and response.graph_paths == []
    assert len(log) == 1  # one LLM call: no keyword step in the baseline


def test_answer_baseline_without_citations_is_not_sufficient() -> None:
    client = ollama({"answer": "Maybe.", "sufficient_data": True})

    response = answer_baseline(
        neo4j_with(PAPER), client, SETTINGS, FakeEncoder(), "Who works on XAI?"
    )

    assert response.sufficient_data is False
    assert response.publications == []


def test_answer_baseline_with_no_papers_skips_the_llm() -> None:
    client = Mock(spec=httpx.Client)

    response = answer_baseline(
        neo4j_with(), client, SETTINGS, FakeEncoder(), "Кој работи на XAI?"
    )

    assert response.sufficient_data is False
    assert response.answer.startswith("Нема доволно податоци")
    client.post.assert_not_called()
