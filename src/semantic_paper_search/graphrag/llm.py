"""Talk to the local LLM through the Ollama HTTP API."""

import httpx

from semantic_paper_search.graphrag.config import GraphRAGSettings


class LLMError(RuntimeError):
    """Ollama did not return a usable answer."""


def chat(
    client: httpx.Client, settings: GraphRAGSettings, system: str, user: str
) -> str:
    """Send one system and one user message and return the model's reply."""
    try:
        response = client.post(
            f"{settings.ollama_url.rstrip('/')}/api/chat",
            json={
                "model": settings.ollama_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "think": False,
                "options": {"temperature": 0},
            },
            timeout=settings.llm_timeout,
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        raise LLMError(f"Ollama request failed: {error}") from error
    if not isinstance(content, str) or not content.strip():
        raise LLMError("Ollama returned an empty answer")
    return content.strip()
