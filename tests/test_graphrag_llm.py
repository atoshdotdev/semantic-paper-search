import json

import httpx
import pytest

from semantic_paper_search.graphrag.config import GraphRAGSettings
from semantic_paper_search.graphrag.llm import LLMError, chat

SETTINGS = GraphRAGSettings(
    _env_file=None, ollama_url="http://ollama.test", ollama_model="qwen3:8b"
)


def client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_chat_sends_messages_without_thinking_and_returns_reply() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "  A graph.  "}})

    answer = chat(client(handler), SETTINGS, "Be brief.", "What is a graph?")

    assert answer == "A graph."
    body = sent[0]
    assert body["model"] == "qwen3:8b"
    assert body["think"] is False
    assert body["stream"] is False
    assert body["options"]["temperature"] == 0
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is a graph?"},
    ]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="model crashed"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"error": "model not found"}),
        httpx.Response(200, json={"message": {"content": "   "}}),
    ],
)
def test_chat_raises_llm_error_on_bad_responses(response: httpx.Response) -> None:
    with pytest.raises(LLMError):
        chat(client(lambda request: response), SETTINGS, "system", "user")


def test_chat_raises_llm_error_when_ollama_is_down() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(LLMError):
        chat(client(refuse), SETTINGS, "system", "user")
