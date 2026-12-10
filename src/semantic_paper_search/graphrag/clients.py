from collections.abc import Iterator
from functools import cache

import httpx
from neo4j import Driver, GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError

from semantic_paper_search.graphrag.config import GraphRAGSettings
from semantic_paper_search.graphrag.schemas import Neo4jStatus, OllamaStatus


@cache
def get_settings() -> GraphRAGSettings:
    return GraphRAGSettings()


@cache
def get_neo4j() -> Driver:
    settings = get_settings()
    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        connection_timeout=settings.status_timeout,
    )


def get_http() -> Iterator[httpx.Client]:
    with httpx.Client(timeout=get_settings().status_timeout) as client:
        yield client


def neo4j_status(driver: Driver) -> Neo4jStatus:
    try:
        driver.verify_connectivity()
    except (DriverError, Neo4jError, OSError, ValueError):
        return "unavailable"
    return "ok"


def ollama_status(client: httpx.Client, base_url: str, model: str) -> OllamaStatus:
    try:
        response = client.get(f"{base_url.rstrip('/')}/api/tags")
        response.raise_for_status()
        models = response.json().get("models", [])
    except (httpx.HTTPError, ValueError, AttributeError):
        return "unavailable"
    names = {item.get("name") for item in models if isinstance(item, dict)}
    return "ok" if model in names else "model_missing"
