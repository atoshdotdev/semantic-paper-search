from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Neo4jStatus = Literal["ok", "unavailable"]
OllamaStatus = Literal["ok", "model_missing", "unavailable"]

MIN_QUESTION_LENGTH = 3
MAX_QUESTION_LENGTH = 500


class GraphRAGStatus(BaseModel):
    neo4j: Neo4jStatus
    ollama: OllamaStatus
    model: str


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, question: str) -> str:
        if "\x00" in question:
            raise ValueError("question cannot contain a NUL character")
        question = " ".join(question.split())
        if len(question) < MIN_QUESTION_LENGTH:
            raise ValueError(
                f"question must have at least {MIN_QUESTION_LENGTH} characters"
            )
        return question


class PublicationRef(BaseModel):
    number: int
    arxiv_id: str
    title: str
    year: int | None = None
    url: str


class AuthorRef(BaseModel):
    id: str
    name: str


class AskResponse(BaseModel):
    answer: str
    sufficient_data: bool
    search_terms: str
    publications: list[PublicationRef] = Field(default_factory=list)
    authors: list[AuthorRef] = Field(default_factory=list)
    graph_paths: list[str] = Field(default_factory=list)
