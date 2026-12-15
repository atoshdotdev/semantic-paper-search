from contextlib import asynccontextmanager
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, Request, Response, status
from fastapi.exception_handlers import http_exception_handler
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException as StarletteHTTPException

from semantic_paper_search.database import get_db
from semantic_paper_search.graph import driver_lifetime
from semantic_paper_search.graphrag.routes import router as graphrag_router
from semantic_paper_search.search.routes import router as search_router
from semantic_paper_search.web.views import NOT_FOUND, WEB_DIR, render_problem
from semantic_paper_search.web.views import router as web_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    with driver_lifetime():
        yield


app = FastAPI(title="Semantic Paper Search", lifespan=lifespan)
app.include_router(search_router)
app.include_router(graphrag_router)
app.include_router(web_router)
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")


@app.exception_handler(StarletteHTTPException)
async def handle_http_error(
    request: Request, error: StarletteHTTPException
) -> Response:
    if error.status_code == 404 and not request.url.path.startswith(
        ("/api/", "/static/")
    ):
        return render_problem(request, NOT_FOUND, 404)
    return await http_exception_handler(request, error)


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
