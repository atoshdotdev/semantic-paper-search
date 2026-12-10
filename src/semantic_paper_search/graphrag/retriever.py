"""Find the papers behind a question and the graph facts around them."""

import re

from neo4j import Driver
from pydantic import BaseModel

FULLTEXT_INDEX = "publication_text"

# OpenAlex marks each author as first, middle, or last on the paper.
AUTHOR_ORDER = {"first": 0, "middle": 1, "last": 2}

# Characters with a special meaning in Lucene query syntax, which the
# full-text index uses. A question mark, for example, is a wildcard there.
LUCENE_SPECIAL = re.compile(r'([+\-!(){}\[\]^"~*?:\\/&|])')

RETRIEVE_PAPERS = """
CALL db.index.fulltext.queryNodes($index, $query) YIELD node AS p, score
WITH p, score ORDER BY score DESC LIMIT $limit
RETURN p.arxiv_id AS arxiv_id, p.title AS title, p.year AS year, p.url AS url,
       p.abstract AS abstract, score,
       [(a:Author)-[w:AUTHORED]->(p) | {
           id: a.id,
           name: a.name,
           position: w.position,
           institutions: [
               (a)-[:AFFILIATED_WITH {publication_id: p.arxiv_id}]->(i:Institution)
               | i.name
           ]
       }] AS authors,
       [(p)-[:HAS_TOPIC]->(t:Topic) | t.name] AS topics,
       [(p)-[:CITES]->(c:Publication) | {arxiv_id: c.arxiv_id, title: c.title}]
           AS cites
ORDER BY score DESC
"""


class AuthorFact(BaseModel):
    id: str
    name: str
    position: str | None = None
    institutions: list[str] = []


class CitedPaper(BaseModel):
    arxiv_id: str
    title: str


class PaperFacts(BaseModel):
    arxiv_id: str
    title: str
    year: int | None = None
    url: str
    abstract: str = ""
    score: float
    authors: list[AuthorFact] = []
    topics: list[str] = []
    cites: list[CitedPaper] = []


def lucene_query(text: str) -> str:
    """Escape user text so the full-text index reads it as plain words.

    Lowercase also turns AND, OR, and NOT into ordinary words; the index
    lowercases everything anyway, so matching does not change.
    """
    return LUCENE_SPECIAL.sub(r"\\\1", " ".join(text.lower().split()))


def retrieve(driver: Driver, text: str, limit: int = 5) -> list[PaperFacts]:
    """Top papers for the words in `text`, each with its authors and topics."""
    query = lucene_query(text)
    if not query:
        return []
    records, _, _ = driver.execute_query(
        RETRIEVE_PAPERS, index=FULLTEXT_INDEX, query=query, limit=limit
    )
    papers = [PaperFacts.model_validate(record.data()) for record in records]
    for paper in papers:
        paper.authors.sort(key=lambda author: AUTHOR_ORDER.get(author.position, 1))
    return papers
