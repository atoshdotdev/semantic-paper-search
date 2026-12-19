"""Load a small development graph from OpenAlex into Neo4j.

Until the integrated dataset is ready, this gives the GraphRAG module real
papers, authors, institutions, topics, and citations to work with.

    uv run python -m semantic_paper_search.graphrag.seed
"""

import argparse
from typing import Any

import httpx
from neo4j import Driver

from semantic_paper_search.graphrag.clients import get_neo4j, get_settings

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
FIELDS = (
    "id,doi,title,publication_year,ids,authorships,topics,"
    "abstract_inverted_index,cited_by_count,referenced_works"
)
DEFAULT_QUERIES = [
    "explainable artificial intelligence medicine",
    "deep learning bioinformatics",
    "machine learning cybersecurity intrusion detection",
]

# Part 1: read papers from OpenAlex


def short_id(url: str | None) -> str | None:
    """Turn an OpenAlex, ROR, or ORCID URL into its short ID."""
    if not url:
        return None
    return url.rstrip("/").rsplit("/", 1)[-1]


def arxiv_id(url: str | None) -> str | None:
    """https://arxiv.org/abs/2211.09317 -> 2211.09317 (keeps old IDs like cs/0112017)."""
    if not url or "arxiv.org/abs/" not in url:
        return None
    return url.split("arxiv.org/abs/", 1)[1].strip("/")


def abstract_text(index: dict[str, list[int]] | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; put the words back in order."""
    if not index:
        return ""
    words = {
        position: word for word, positions in index.items() for position in positions
    }
    return " ".join(words[position] for position in sorted(words))


def parse_work(work: dict[str, Any]) -> dict[str, Any] | None:
    """Keep the fields the graph needs; skip works without an arXiv ID."""
    paper_id = arxiv_id((work.get("ids") or {}).get("arxiv"))
    if paper_id is None:
        return None
    authors = []
    for authorship in work.get("authorships") or []:
        author = authorship.get("author") or {}
        if not author.get("id"):
            continue
        authors.append(
            {
                "id": short_id(author["id"]),
                "name": author.get("display_name"),
                "orcid": short_id(author.get("orcid")),
                "position": authorship.get("author_position"),
                "institutions": [
                    {
                        "id": short_id(institution["id"]),
                        "name": institution.get("display_name"),
                        "ror": short_id(institution.get("ror")),
                        "country": institution.get("country_code"),
                    }
                    for institution in authorship.get("institutions") or []
                    if institution.get("id")
                ],
            }
        )
    return {
        "arxiv_id": paper_id,
        "openalex_id": short_id(work.get("id")),
        "doi": (work.get("doi") or "").removeprefix("https://doi.org/") or None,
        "title": work.get("title"),
        "year": work.get("publication_year"),
        "abstract": abstract_text(work.get("abstract_inverted_index")),
        "url": f"https://arxiv.org/abs/{paper_id}",
        "cited_by_count": work.get("cited_by_count") or 0,
        "authors": authors,
        "topics": [
            {
                "id": short_id(topic["id"]),
                "name": topic.get("display_name"),
                "field": (topic.get("field") or {}).get("display_name"),
                "score": topic.get("score"),
            }
            for topic in work.get("topics") or []
            if topic.get("id")
        ],
        "references": [short_id(ref) for ref in work.get("referenced_works") or []],
    }


def fetch_works(
    client: httpx.Client, query: str, limit: int, api_key: str
) -> list[dict[str, Any]]:
    """One OpenAlex search for arXiv papers; at most 100 results."""
    params: dict[str, str | int] = {
        "search": query,
        "filter": "indexed_in:arxiv",
        "per_page": min(limit, 100),
        "select": FIELDS,
    }
    if api_key:
        params["api_key"] = api_key
    response = client.get(OPENALEX_WORKS_URL, params=params)
    response.raise_for_status()
    return response.json()["results"]


# Part 2: write the papers into Neo4j

# One unique key per node type, so MERGE finds an existing node instead of copying it.
UNIQUE_KEYS = [
    ("Publication", "arxiv_id"),
    ("Author", "id"),
    ("Institution", "id"),
    ("Topic", "id"),
]
CONSTRAINTS = [
    f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS "
    f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
    for label, key in UNIQUE_KEYS
]
# Word search over titles and abstracts, used by the retriever.
CREATE_FULLTEXT_INDEX = (
    "CREATE FULLTEXT INDEX publication_text IF NOT EXISTS "
    "FOR (p:Publication) ON EACH [p.title, p.abstract]"
)
# Name search, so the retriever can enter the graph at an author or institution.
CREATE_ENTITY_INDEXES = [
    f"CREATE FULLTEXT INDEX {name} IF NOT EXISTS FOR (n:{label}) ON EACH [n.name]"
    for name, label in (("author_name", "Author"), ("institution_name", "Institution"))
]
SCHEMA = [*CONSTRAINTS, CREATE_FULLTEXT_INDEX, *CREATE_ENTITY_INDEXES]

MERGE_PUBLICATIONS = """
UNWIND $rows AS row
MERGE (p:Publication {arxiv_id: row.arxiv_id})
SET p.openalex_id = row.openalex_id, p.doi = row.doi, p.title = row.title,
    p.year = row.year, p.abstract = row.abstract, p.url = row.url,
    p.cited_by_count = row.cited_by_count, p.source = 'openalex'
"""

MERGE_AUTHORSHIPS = """
UNWIND $rows AS row
MATCH (p:Publication {arxiv_id: row.arxiv_id})
MERGE (a:Author {id: row.id})
SET a.name = row.name, a.orcid = row.orcid
MERGE (a)-[r:AUTHORED]->(p)
SET r.position = row.position
"""

MERGE_AFFILIATIONS = """
UNWIND $rows AS row
MATCH (a:Author {id: row.author_id})
MERGE (i:Institution {id: row.id})
SET i.name = row.name, i.ror = row.ror, i.country = row.country
MERGE (a)-[r:AFFILIATED_WITH {publication_id: row.arxiv_id}]->(i)
SET r.year = row.year
"""

MERGE_TOPICS = """
UNWIND $rows AS row
MATCH (p:Publication {arxiv_id: row.arxiv_id})
MERGE (t:Topic {id: row.id})
SET t.name = row.name, t.field = row.field
MERGE (p)-[r:HAS_TOPIC]->(t)
SET r.score = row.score
"""

MERGE_CITATIONS = """
UNWIND $rows AS row
MATCH (citing:Publication {arxiv_id: row.arxiv_id})
MATCH (cited:Publication {openalex_id: row.cited})
MERGE (citing)-[:CITES]->(cited)
"""


def graph_rows(papers: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Flatten nested papers into one list of rows per Cypher statement."""
    rows: dict[str, list[dict[str, Any]]] = {
        "publications": [],
        "authorships": [],
        "affiliations": [],
        "topics": [],
        "citations": [],
    }
    for paper in papers:
        rows["publications"].append(
            {
                key: value
                for key, value in paper.items()
                if key not in {"authors", "topics", "references"}
            }
        )
        for author in paper["authors"]:
            rows["authorships"].append(
                {
                    "arxiv_id": paper["arxiv_id"],
                    "id": author["id"],
                    "name": author["name"],
                    "orcid": author["orcid"],
                    "position": author["position"],
                }
            )
            for institution in author["institutions"]:
                rows["affiliations"].append(
                    {
                        **institution,
                        "author_id": author["id"],
                        "arxiv_id": paper["arxiv_id"],
                        "year": paper["year"],
                    }
                )
        for topic in paper["topics"]:
            rows["topics"].append({**topic, "arxiv_id": paper["arxiv_id"]})
        for cited in paper["references"]:
            rows["citations"].append({"arxiv_id": paper["arxiv_id"], "cited": cited})
    return rows


def create_schema(driver: Driver) -> None:
    """Unique keys and search indexes; IF NOT EXISTS makes this safe to repeat."""
    for statement in SCHEMA:
        driver.execute_query(statement)
    driver.execute_query("CALL db.awaitIndexes(120)")


def load_graph(driver: Driver, papers: list[dict[str, Any]]) -> dict[str, int]:
    """Write the papers with MERGE, so running the seed twice creates no duplicates."""
    rows = graph_rows(papers)
    create_schema(driver)
    driver.execute_query(MERGE_PUBLICATIONS, rows=rows["publications"])
    driver.execute_query(MERGE_AUTHORSHIPS, rows=rows["authorships"])
    driver.execute_query(MERGE_AFFILIATIONS, rows=rows["affiliations"])
    driver.execute_query(MERGE_TOPICS, rows=rows["topics"])
    driver.execute_query(MERGE_CITATIONS, rows=rows["citations"])
    return {name: len(items) for name, items in rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--query", action="append", help="OpenAlex search; repeatable")
    parser.add_argument(
        "--limit", type=int, default=30, help="papers per query (max 100)"
    )
    parser.add_argument(
        "--schema-only",
        action="store_true",
        help="only create constraints and indexes; no OpenAlex requests",
    )
    args = parser.parse_args()
    if args.schema_only:
        create_schema(get_neo4j())
        print(f"Schema ready: {len(SCHEMA)} constraints and indexes")
        return

    settings = get_settings()
    papers: dict[str, dict[str, Any]] = {}
    with httpx.Client(timeout=30) as client:
        for query in args.query or DEFAULT_QUERIES:
            works = fetch_works(
                client, query, args.limit, settings.openalex_api_key.get_secret_value()
            )
            parsed = [paper for work in works if (paper := parse_work(work))]
            papers.update({paper["arxiv_id"]: paper for paper in parsed})
            print(f"{query!r}: {len(parsed)} papers")

    counts = load_graph(get_neo4j(), list(papers.values()))
    print(f"Loaded {len(papers)} unique papers into Neo4j: {counts}")


if __name__ == "__main__":
    main()
