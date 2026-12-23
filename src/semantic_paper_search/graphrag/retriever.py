"""Find the papers behind a question and the graph facts around them."""

import re

from neo4j import Driver
from pydantic import BaseModel

FULLTEXT_INDEX = "publication_text"
AUTHOR_INDEX = "author_name"
INSTITUTION_INDEX = "institution_name"
# Entity matches come first, then keyword matches; the LLM sees at most this many.
MAX_PAPERS = 8
# A question about citations also brings the cited and citing papers, so more fit.
MAX_WITH_CITATIONS = 12

# OpenAlex marks each author as first, middle, or last on the paper.
AUTHOR_ORDER = {"first": 0, "middle": 1, "last": 2}

# Characters with a special meaning in Lucene query syntax, which the
# full-text index uses. A question mark, for example, is a wildcard there.
LUCENE_SPECIAL = re.compile(r'([+\-!(){}\[\]^"~*?:\\/&|])')

# Every paper is found by its arxiv_id first; then one query reads its facts.
FIND_BY_TEXT = """
CALL db.index.fulltext.queryNodes($index, $query) YIELD node AS p, score
RETURN p.arxiv_id AS id ORDER BY score DESC LIMIT $limit
"""
FIND_BY_AUTHOR = """
CALL db.index.fulltext.queryNodes($index, $query) YIELD node AS a, score
WITH a ORDER BY score DESC LIMIT 3
MATCH (a)-[:AUTHORED]->(p:Publication)
RETURN DISTINCT p.arxiv_id AS id ORDER BY id DESC LIMIT $limit
"""
FIND_BY_INSTITUTION = """
CALL db.index.fulltext.queryNodes($index, $query) YIELD node AS i, score
WITH i ORDER BY score DESC LIMIT 3
MATCH (:Author)-[r:AFFILIATED_WITH]->(i)
RETURN DISTINCT r.publication_id AS id ORDER BY id DESC LIMIT $limit
"""
# One step along CITES in both directions: papers they cite and papers citing them.
NEIGHBORS = """
UNWIND $ids AS start
MATCH (:Publication {arxiv_id: start})-[:CITES]-(n:Publication)
WHERE NOT n.arxiv_id IN $ids
RETURN DISTINCT n.arxiv_id AS id ORDER BY id DESC LIMIT $limit
"""
PAPER_FACTS = """
UNWIND range(0, size($ids) - 1) AS rank
MATCH (p:Publication {arxiv_id: $ids[rank]})
RETURN p.arxiv_id AS arxiv_id, p.title AS title, p.year AS year, p.url AS url,
       p.abstract AS abstract,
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
           AS cites,
       [(c:Publication)-[:CITES]->(p) | {arxiv_id: c.arxiv_id, title: c.title}]
           AS cited_by
ORDER BY rank
"""


class QueryPlan(BaseModel):
    """What to look for: subject keywords and the entities named in the question."""

    keywords: str = ""
    authors: list[str] = []
    institutions: list[str] = []
    titles: list[str] = []
    follow_citations: bool = False

    def describe(self) -> str:
        parts = [self.keywords] if self.keywords else []
        for label, names in (
            ("authors", self.authors),
            ("institutions", self.institutions),
            ("titles", self.titles),
        ):
            if names:
                parts.append(f"{label}: {'; '.join(names)}")
        if self.follow_citations:
            parts.append("follow citations")
        return " | ".join(parts)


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
    authors: list[AuthorFact] = []
    topics: list[str] = []
    cites: list[CitedPaper] = []
    cited_by: list[CitedPaper] = []


def lucene_query(text: str) -> str:
    """Escape user text so the full-text index reads it as plain words.

    Lowercase also turns AND, OR, and NOT into ordinary words; the index
    lowercases everything anyway, so matching does not change.
    """
    return LUCENE_SPECIAL.sub(r"\\\1", " ".join(text.lower().split()))


def all_terms(text: str) -> str:
    """A Lucene query that requires every word: "Giovanni Apruzzese" -> +giovanni
    +apruzzese, so a name or title does not match on one common word."""
    return " ".join(f"+{term}" for term in lucene_query(text).split())


def find_ids(driver: Driver, query: str, index: str, text: str, limit: int) -> list:
    if not text:
        return []
    records, _, _ = driver.execute_query(query, index=index, query=text, limit=limit)
    return [record.data()["id"] for record in records]


def find_neighbors(driver: Driver, ids: list[str], limit: int) -> list[str]:
    if not ids:
        return []
    records, _, _ = driver.execute_query(NEIGHBORS, ids=ids, limit=limit)
    return [record.data()["id"] for record in records]


def retrieve(driver: Driver, plan: QueryPlan, limit: int = 5) -> list[PaperFacts]:
    """Papers for the plan, each with its authors, topics and citations.

    Entities enter the graph directly: a quoted title finds its paper, an author
    finds the papers they wrote, an institution finds its authors' papers. The
    keywords then search titles and abstracts, as before. For a question about
    citations, the papers found are followed one step along CITES, so the cited
    and citing papers become sources too.
    """
    entities: list[str] = []
    for title in plan.titles:
        entities += find_ids(driver, FIND_BY_TEXT, FULLTEXT_INDEX, all_terms(title), 1)
    for name in plan.authors:
        entities += find_ids(
            driver, FIND_BY_AUTHOR, AUTHOR_INDEX, all_terms(name), limit
        )
    for name in plan.institutions:
        entities += find_ids(
            driver, FIND_BY_INSTITUTION, INSTITUTION_INDEX, all_terms(name), limit
        )
    keywords = find_ids(
        driver, FIND_BY_TEXT, FULLTEXT_INDEX, lucene_query(plan.keywords), limit
    )
    ids = list(dict.fromkeys(entities))
    cap = MAX_PAPERS
    if plan.follow_citations:
        cap = MAX_WITH_CITATIONS
        start = ids or list(dict.fromkeys(keywords))
        ids = [*start, *find_neighbors(driver, start, cap)]
    ids = list(dict.fromkeys([*ids, *keywords]))[:cap]
    if not ids:
        return []
    records, _, _ = driver.execute_query(PAPER_FACTS, ids=ids)
    papers = [PaperFacts.model_validate(record.data()) for record in records]
    for paper in papers:
        paper.authors.sort(key=lambda author: AUTHOR_ORDER.get(author.position, 1))
    return papers
