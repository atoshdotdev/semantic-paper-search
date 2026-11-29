from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from huggingface_hub.errors import LocalEntryNotFoundError
from sqlalchemy.orm import Session

from semantic_paper_search.database import get_db
from semantic_paper_search.embeddings import MiniLMEncoder
from semantic_paper_search.search.schemas import (
    SearchFilters,
    SearchPage,
    SearchRequest,
)
from semantic_paper_search.search.service import search, similar_papers

router = APIRouter(prefix="/api", tags=["search"])
encoder = MiniLMEncoder(local_files_only=True)


@router.get("/search")
def search_papers(
    request: Annotated[SearchRequest, Query()], db: Annotated[Session, Depends(get_db)]
) -> SearchPage:
    try:
        return search(db, encoder, request)
    except LocalEntryNotFoundError as error:
        raise HTTPException(
            503, "MiniLM is missing from the local model cache"
        ) from error


@router.get("/papers/{paper_id}/similar")
def find_similar(
    paper_id: Annotated[int, Path(ge=1, le=2**63 - 1)],
    request: Annotated[SearchFilters, Query()],
    db: Annotated[Session, Depends(get_db)],
) -> SearchPage:
    response = similar_papers(db, encoder, paper_id, request)
    if response is None:
        raise HTTPException(404, "Paper not found")
    return response
