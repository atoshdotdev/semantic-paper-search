"""Plain vector RAG: the baseline that GraphRAG is compared against.

1. MiniLM turns the question into a vector (the model Andrej uses for search).
2. The Neo4j vector index returns the papers whose title and abstract are closest.
3. The same LLM answers with the same rules, but sees only titles and abstracts:
   no authors, institutions, topics or citations from the graph.
"""

from typing import Protocol

import httpx
import numpy as np
from neo4j import Driver
from pydantic import BaseModel

from semantic_paper_search.graph import INDEX, valid_vector
from semantic_paper_search.graphrag.answer import (
    ANSWER_SYSTEM,
    NO_PAPERS,
    LLMAnswer,
    cited_numbers,
    language,
    shorten,
)
from semantic_paper_search.graphrag.config import GraphRAGSettings
from semantic_paper_search.graphrag.llm import chat_json
from semantic_paper_search.graphrag.schemas import AskResponse, PublicationRef

VECTOR_PAPERS = """
CALL db.index.vector.queryNodes($index, $limit, $vector) YIELD node AS p, score
RETURN p.arxiv_id AS arxiv_id, p.title AS title, p.year AS year, p.url AS url,
       p.abstract AS abstract, score
ORDER BY score DESC
"""


class QueryEncoder(Protocol):
    def encode_query(self, query: str) -> np.ndarray: ...


class TextPaper(BaseModel):
    arxiv_id: str
    title: str
    year: int | None = None
    url: str
    abstract: str | None = None
    score: float


def vector_retrieve(driver: Driver, vector, limit: int = 5) -> list[TextPaper]:
    """The papers closest to the question vector, most similar first."""
    records, _, _ = driver.execute_query(
        VECTOR_PAPERS, index=INDEX, limit=limit, vector=valid_vector(vector)
    )
    return [TextPaper.model_validate(record.data()) for record in records]


def build_text_context(papers: list[TextPaper]) -> str:
    """Number each paper with its text only, like a classic RAG chunk."""
    blocks = []
    for number, paper in enumerate(papers, start=1):
        year = paper.year or "year unknown"
        lines = [f"[{number}] {paper.title} ({year}), arXiv:{paper.arxiv_id}"]
        if paper.abstract:
            lines.append(f"Abstract: {shorten(paper.abstract)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def answer_baseline(
    driver: Driver,
    client: httpx.Client,
    settings: GraphRAGSettings,
    encoder: QueryEncoder,
    question: str,
    limit: int = 5,
) -> AskResponse:
    papers = vector_retrieve(driver, encoder.encode_query(question), limit=limit)
    if not papers:
        return AskResponse(
            answer=NO_PAPERS[language(question)],
            sufficient_data=False,
            search_terms=question,
        )

    user = f"Sources:\n\n{build_text_context(papers)}\n\nQuestion: {question}"
    reply = chat_json(client, settings, ANSWER_SYSTEM, user, LLMAnswer)

    numbered = [(n, papers[n - 1]) for n in cited_numbers(reply, len(papers))]
    return AskResponse(
        answer=reply.answer,
        sufficient_data=reply.sufficient_data and bool(numbered),
        search_terms=question,
        publications=[
            PublicationRef(
                number=number,
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                year=paper.year,
                url=paper.url,
            )
            for number, paper in numbered
        ],
    )
