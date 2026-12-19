"""Talk to the local LLM through the Ollama HTTP API."""

from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from semantic_paper_search.graphrag.config import GraphRAGSettings


class LLMError(RuntimeError):
    """Ollama did not return a usable answer."""


def _ask_ollama(
    client: httpx.Client,
    settings: GraphRAGSettings,
    system: str,
    user: str,
    output_format: dict[str, Any] | None = None,
) -> str:
    body: dict[str, Any] = {
        "model": settings.ollama_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": settings.ollama_num_ctx},    
        }
    if output_format is not None:
        body["format"] = output_format
    try:
        response = client.post(
            f"{settings.ollama_url.rstrip('/')}/api/chat",
            json=body,
            timeout=settings.llm_timeout,
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        raise LLMError(f"Ollama request failed: {error}") from error
    if not isinstance(content, str) or not content.strip():
        raise LLMError("Ollama returned an empty answer")
    return content.strip()


def chat(
    client: httpx.Client, settings: GraphRAGSettings, system: str, user: str
) -> str:
    """Send one system and one user message and return the model's reply."""
    return _ask_ollama(client, settings, system, user)


def chat_json[Model: BaseModel](
    client: httpx.Client,
    settings: GraphRAGSettings,
    system: str,
    user: str,
    schema: type[Model],
) -> Model:
    """Like chat, but the model must reply with JSON that fits `schema`."""
    content = _ask_ollama(
        client, settings, system, user, output_format=schema.model_json_schema()
    )
    try:
        return schema.model_validate_json(content)
    except ValidationError as error:
        raise LLMError(f"Ollama returned JSON in the wrong shape: {error}") from error
