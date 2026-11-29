from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, Response, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from semantic_paper_search.database import get_db
from semantic_paper_search.search.routes import router as search_router

app = FastAPI(title="Semantic Paper Search")
app.include_router(search_router)


def run() -> None:
    uvicorn.run(app)


@app.get("/health", responses={503: {"description": "Database unavailable"}})
def health(
    response: Response, db: Annotated[Session, Depends(get_db)]
) -> dict[str, str]:
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "unavailable"}
    return {"status": "ok"}
