from typing import Annotated

import httpx
from fastapi import APIRouter, Depends
from neo4j import Driver

from semantic_paper_search.graphrag.clients import (
    get_http,
    get_neo4j,
    get_settings,
    neo4j_status,
    ollama_status,
)
from semantic_paper_search.graphrag.config import GraphRAGSettings
from semantic_paper_search.graphrag.schemas import GraphRAGStatus

router = APIRouter(prefix="/api", tags=["graphrag"])


@router.get("/graphrag/status")
def graphrag_status(
    settings: Annotated[GraphRAGSettings, Depends(get_settings)],
    driver: Annotated[Driver, Depends(get_neo4j)],
    client: Annotated[httpx.Client, Depends(get_http)],
) -> GraphRAGStatus:
    return GraphRAGStatus(
        neo4j=neo4j_status(driver),
        ollama=ollama_status(client, settings.ollama_url, settings.ollama_model),
        model=settings.ollama_model,
    )
