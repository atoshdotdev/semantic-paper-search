from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from neo4j import Driver
from neo4j.exceptions import DriverError, Neo4jError

from semantic_paper_search.graphrag.answer import answer_question
from semantic_paper_search.graphrag.clients import (
    get_http,
    get_neo4j,
    get_settings,
    neo4j_status,
    ollama_status,
)
from semantic_paper_search.graphrag.config import GraphRAGSettings
from semantic_paper_search.graphrag.llm import LLMError
from semantic_paper_search.graphrag.schemas import (
    AskRequest,
    AskResponse,
    GraphRAGStatus,
)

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


@router.post(
    "/ask",
    responses={503: {"description": "Neo4j or the language model is unavailable"}},
)
def ask(
    request: AskRequest,
    settings: Annotated[GraphRAGSettings, Depends(get_settings)],
    driver: Annotated[Driver, Depends(get_neo4j)],
    client: Annotated[httpx.Client, Depends(get_http)],
) -> AskResponse:
    try:
        return answer_question(driver, client, settings, request.question)
    except (DriverError, Neo4jError) as error:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The knowledge graph is unavailable"
        ) from error
    except LLMError as error:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The language model is unavailable"
        ) from error
