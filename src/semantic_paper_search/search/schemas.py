from datetime import date, datetime
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from semantic_paper_search.ingestion.kaggle import CATEGORY

RESULT_WINDOW = 1000
HYBRID_CANDIDATES = 100
HYBRID_RRF_K = 60
SearchMode = Literal["keyword", "semantic", "hybrid"]
SearchSort = Literal["relevance", "newest", "oldest"]
ResultMode = SearchMode | Literal["recent", "similar"]


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categories: list[str] = Field(default_factory=list, max_length=20)
    date_from: date | None = None
    date_to: date | None = None
    page: int = Field(default=1, ge=1, le=RESULT_WINDOW)
    page_size: int = Field(default=20, ge=1, le=50)

    @field_validator("categories")
    @classmethod
    def validate_categories(cls, categories: list[str]) -> list[str]:
        if any(len(code) > 32 or not CATEGORY.fullmatch(code) for code in categories):
            raise ValueError("invalid arXiv category")
        return list(dict.fromkeys(categories))

    @field_validator("date_from", "date_to", mode="before")
    @classmethod
    def parse_date(cls, value: object) -> object:
        if isinstance(value, str) and len(value) == 10 and value[4] == value[7] == "-":
            return date.fromisoformat(value)
        if value is None or type(value) is date:
            return value
        raise ValueError("date must be in YYYY-MM-DD format")

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be on or before date_to")
        if self.offset >= RESULT_WINDOW:
            raise ValueError(
                f"page must start within the first {RESULT_WINDOW} results"
            )
        return self

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size


class SearchRequest(SearchFilters):
    query: str = Field(default="", max_length=500)
    mode: SearchMode = "hybrid"
    sort: SearchSort = "relevance"

    @field_validator("query")
    @classmethod
    def normalize_query(cls, query: str) -> str:
        if "\x00" in query:
            raise ValueError("query cannot contain a NUL character")
        return " ".join(query.split())


class PaperSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    arxiv_id: str
    title: str
    abstract: str
    authors: list[dict[str, JsonValue]]
    categories: list[str]
    submitted_at: datetime


class SearchHit(BaseModel):
    paper: PaperSummary
    score: float | None


class SearchPage(BaseModel):
    mode: ResultMode
    page: int
    page_size: int
    has_more: bool
    results: list[SearchHit]
