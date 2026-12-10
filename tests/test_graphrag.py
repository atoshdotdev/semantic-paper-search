from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from neo4j import Driver
from neo4j.exceptions import ServiceUnavailable

from semantic_paper_search.graphrag.clients import (
    get_http,
    get_neo4j,
    get_settings,
    ollama_status,
)
from semantic_paper_search.graphrag.config import GraphRAGSettings
from semantic_paper_search.main import app

SETTINGS = GraphRAGSettings(
    _env_file=None,
    ollama_url="http://ollama.test",
    ollama_model="qwen3:8b",
)


def ollama_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def tags(*names: str):
    return lambda request: httpx.Response(
        200, json={"models": [{"name": name} for name in names]}
    )


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mock = Mock(spec=Driver)
    monkeypatch.setitem(app.dependency_overrides, get_neo4j, lambda: mock)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: SETTINGS)
    return mock


def use_ollama(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    monkeypatch.setitem(
        app.dependency_overrides, get_http, lambda: ollama_client(handler)
    )


def test_status_reports_both_services_ready(
    driver: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_ollama(monkeypatch, tags("llama3.1:8b", "qwen3:8b"))

    response = TestClient(app).get("/api/graphrag/status")

    assert response.status_code == 200
    assert response.json() == {"neo4j": "ok", "ollama": "ok", "model": "qwen3:8b"}
    driver.verify_connectivity.assert_called_once()


def test_status_reports_unreachable_neo4j(
    driver: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver.verify_connectivity.side_effect = ServiceUnavailable("connection refused")
    use_ollama(monkeypatch, tags("qwen3:8b"))

    response = TestClient(app).get("/api/graphrag/status")

    assert response.json()["neo4j"] == "unavailable"


def test_status_reports_missing_model(
    driver: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_ollama(monkeypatch, tags("llama3.1:8b"))

    response = TestClient(app).get("/api/graphrag/status")

    assert response.json()["ollama"] == "model_missing"


def test_status_reports_unreachable_ollama(
    driver: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    use_ollama(monkeypatch, refuse)

    response = TestClient(app).get("/api/graphrag/status")

    assert response.json()["ollama"] == "unavailable"


def test_ollama_status_handles_malformed_response() -> None:
    client = ollama_client(lambda request: httpx.Response(200, text="not json"))

    assert ollama_status(client, "http://ollama.test", "qwen3:8b") == "unavailable"
