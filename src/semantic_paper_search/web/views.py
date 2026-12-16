import logging
from datetime import date
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, urlencode

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from huggingface_hub.errors import LocalEntryNotFoundError
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from semantic_paper_search.database import get_db
from semantic_paper_search.embeddings import MODEL_ID, search_encoder
from semantic_paper_search.graph import count_current
from semantic_paper_search.models import Paper, SyncState
from semantic_paper_search.search.schemas import (
    SearchFilters,
    SearchPage,
    SearchRequest,
)
from semantic_paper_search.search.service import search, similar_papers
from semantic_paper_search.web.categories import (
    CATEGORY_GROUPS,
    CATEGORY_LABELS,
    FEATURED_CATEGORIES,
    category_label,
)

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=WEB_DIR / "templates")
router = APIRouter(include_in_schema=False, default_response_class=HTMLResponse)
Database = Annotated[Session, Depends(get_db)]
FRAGMENT_HEADERS = {"Vary": "HX-Request, HX-History-Restore-Request"}
DATABASE_ERROR = (
    "Database unavailable",
    "The paper index could not be reached. Try again shortly.",
)
NOT_FOUND = ("Page not found", "This page or paper may have moved or is unavailable.")


def author_names(authors: list[dict], limit: int | None = None) -> str:
    names = []
    for author in authors:
        if isinstance(author, dict):
            name = author.get("display_name") or " ".join(
                part
                for key in ("given", "family", "suffix")
                if isinstance(part := author.get(key), str) and part
            )
            if isinstance(name, str) and name:
                names.append(name)
    result = ", ".join(names[:limit])
    if limit is not None and len(names) > limit:
        result += f" and {len(names) - limit} more"
    return result


def preview(abstract: str) -> str:
    if len(abstract) <= 300:
        return abstract
    prefix = abstract[:301]
    return (prefix.rsplit(" ", 1)[0] if " " in prefix else abstract[:300]) + "…"


def display_date(value: date) -> str:
    return f"{value:%b} {value.day}, {value.year}"


templates.env.filters.update(
    {
        "author_names": author_names,
        "preview": preview,
        "display_date": display_date,
        "category_label": category_label,
        "url_path": lambda value: quote(value, safe="/"),
    }
)


def is_fragment(request: Request) -> bool:
    return (
        request.headers.get("HX-Request") == "true"
        and request.headers.get("HX-History-Restore-Request") != "true"
    )


def render_problem(
    request: Request, problem: tuple[str, str], status: int, *, fragment: bool = False
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "partials/problem.html" if fragment else "error.html",
        {"title": problem[0], "problem": problem},
        status_code=status,
        headers=FRAGMENT_HEADERS,
    )


def read_query(request: Request) -> dict[str, object]:
    values: dict[str, object] = dict(request.query_params)
    for key in ("date_from", "date_to"):
        if values.get(key) == "":
            values.pop(key)
    if "categories" in values:
        values["categories"] = [
            code.strip()
            for group in request.query_params.getlist("categories")
            for code in group.split(",")
            if code.strip()
        ]
    return values


def page_links(
    request: Request, filters: SearchFilters, results: SearchPage | None
) -> dict[str, str]:
    if results is None:
        return {}
    params = filters.model_dump(mode="json", exclude_defaults=True, exclude={"page"})
    previous = filters.page - 1
    following = filters.page + 1
    path = str(request.url.replace(query=""))
    links = {}
    if previous:
        links["previous"] = (
            f"{path}?{urlencode({**params, 'page': previous}, doseq=True)}"
        )
    if results.has_more:
        links["next"] = f"{path}?{urlencode({**params, 'page': following}, doseq=True)}"
    return links


def get_paper(db: Session, identifier: str) -> Paper | None:
    if not identifier.isascii() or not identifier.isdecimal() or len(identifier) > 19:
        return None
    id_ = int(identifier)
    if not 1 <= id_ < 2**63:
        return None
    return db.scalar(select(Paper).where(Paper.id == id_, Paper.active.is_(True)))


@router.get("/", name="home")
def home(request: Request, db: Database) -> HTMLResponse:
    try:
        recent = search(db, search_encoder, SearchRequest(page_size=6))
    except SQLAlchemyError:
        log.warning("Could not load recent papers", exc_info=True)
        recent = None
    return templates.TemplateResponse(
        request,
        "home.html",
        {
            "recent": recent,
            "category_links": FEATURED_CATEGORIES,
            "problem": DATABASE_ERROR if recent is None else None,
        },
        status_code=503 if recent is None else 200,
    )


@router.get("/search", name="web_search")
def search_page(request: Request, db: Database) -> HTMLResponse:
    values = read_query(request)
    filters = SearchRequest()
    form = filters.model_dump(mode="json")
    form.update(values)
    results = None
    errors = []
    problem = None
    status = 200
    try:
        filters = SearchRequest.model_validate(values)
    except ValidationError as error:
        issues = error.errors()
        errors = [item["msg"].removeprefix("Value error, ") for item in issues]
        if any(item["loc"] == ("page_size",) for item in issues):
            form["page_size"] = filters.page_size
        problem, status = (
            ("Check your search filters", "Update your search and try again."),
            422,
        )
    else:
        form = filters.model_dump(mode="json")
        try:
            results = search(db, search_encoder, filters)
        except LocalEntryNotFoundError:
            problem, status = (
                (
                    "Semantic search unavailable",
                    "The local MiniLM model is missing. Try Keyword mode.",
                ),
                503,
            )
        except (SQLAlchemyError, DriverError, Neo4jError):
            log.warning("Could not search the paper index", exc_info=True)
            problem, status = DATABASE_ERROR, 503

    fragment = is_fragment(request)
    clear_params = filters.model_dump(
        mode="json",
        exclude_defaults=True,
        include={"query", "mode", "sort", "page_size"},
    )
    clear_url = request.url_for("web_search").include_query_params(**clear_params)
    heading = "Search results" if form.get("query") else "Recent papers"
    return templates.TemplateResponse(
        request,
        "partials/search_workspace.html" if fragment else "search.html",
        {
            "title": heading,
            "fragment": fragment,
            "form": form,
            "results": results,
            "links": page_links(request, filters, results),
            "clear_url": clear_url,
            "category_groups": CATEGORY_GROUPS,
            "unlisted_categories": [
                code for code in form["categories"] if code not in CATEGORY_LABELS
            ],
            "problem": problem,
            "errors": errors,
        },
        status_code=status,
        headers=FRAGMENT_HEADERS,
    )


@router.get("/papers/{paper_id}", name="paper_detail")
def paper_detail(request: Request, paper_id: str, db: Database) -> HTMLResponse:
    try:
        paper = get_paper(db, paper_id)
    except SQLAlchemyError:
        log.warning("Could not load paper details", exc_info=True)
        return render_problem(request, DATABASE_ERROR, 503)
    if paper is None:
        return render_problem(request, NOT_FOUND, 404)
    return templates.TemplateResponse(
        request, "paper.html", {"title": paper.title, "paper": paper}
    )


@router.get("/papers/{paper_id}/similar", name="web_similar")
def related(request: Request, paper_id: str, db: Database) -> HTMLResponse:
    fragment = is_fragment(request)
    try:
        filters = SearchFilters.model_validate(read_query(request))
    except ValidationError:
        return render_problem(
            request,
            ("Check the page number or filters", "Return to the paper and try again."),
            422,
            fragment=fragment,
        )
    try:
        paper = get_paper(db, paper_id)
        results = (
            similar_papers(db, search_encoder, paper.id, filters) if paper else None
        )
    except (SQLAlchemyError, DriverError, Neo4jError):
        log.warning("Could not load similar papers", exc_info=True)
        return render_problem(request, DATABASE_ERROR, 503, fragment=fragment)
    if paper is None or results is None:
        return render_problem(request, NOT_FOUND, 404, fragment=fragment)
    return templates.TemplateResponse(
        request,
        "partials/similar_workspace.html" if fragment else "similar.html",
        {
            "title": "Similar papers",
            "fragment": fragment,
            "paper": paper,
            "results": results,
            "links": page_links(request, filters, results),
        },
        headers=FRAGMENT_HEADERS,
    )


@router.get("/stats", name="stats")
def stats(request: Request, db: Database) -> HTMLResponse:
    try:
        indexed, active = db.execute(
            select(
                func.count(), func.count().filter(Paper.active.is_(True))
            ).select_from(Paper)
        ).one()
        try:
            current = count_current(db, search_encoder)
        except (DriverError, Neo4jError):
            current = None
        categories = db.execute(
            text(
                "SELECT category, count(*) AS papers FROM papers "
                "CROSS JOIN LATERAL unnest(papers.categories) AS category_list(category) "
                "WHERE active GROUP BY category ORDER BY papers DESC, category"
            )
        ).all()
        last_sync = db.scalar(select(func.max(SyncState.last_successful_harvest_date)))
    except SQLAlchemyError:
        log.warning("Could not load index stats", exc_info=True)
        return render_problem(request, DATABASE_ERROR, 503)
    return templates.TemplateResponse(
        request,
        "stats.html",
        {
            "title": "Index stats",
            "indexed": indexed,
            "current": current,
            "active": active,
            "categories": categories,
            "model_id": MODEL_ID,
            "last_sync": last_sync,
        },
    )
