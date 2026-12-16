"""Check exact corpus equality across PostgreSQL, semantic and Lucene retrieval."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from semantic_paper_search.embeddings import DocumentEncoder, search_encoder
from semantic_paper_search.graph import current_ids, get_neo4j
from semantic_paper_search.models import Paper


def verify_corpus(
    session: Session, requested: set[str], encoder: DocumentEncoder = search_encoder
) -> dict:
    driver = get_neo4j()
    driver.execute_query("CALL db.awaitIndexes(120)")
    papers = {p.arxiv_id: p for p in session.scalars(select(Paper))}
    current = current_ids(
        [
            {"arxiv_id": key, "content_hash": p.content_hash}
            for key, p in papers.items()
            if p.active
        ],
        encoder,
    )
    records, _, _ = driver.execute_query("""
        CALL db.index.fulltext.queryNodes('publication_text', '*:*') YIELD node
        RETURN node.arxiv_id AS id, node.title AS title, node.abstract AS abstract
    """)
    fulltext = {record["id"] for record in records}
    differences = {
        key: sorted(
            r["id"]
            for r in records
            if r["id"] in papers and r[key] != getattr(papers[r["id"]], key)
        )
        for key in ("title", "abstract")
    }
    graph = {
        r["id"]
        for r in driver.execute_query(
            "MATCH (p:Publication) RETURN p.arxiv_id AS id"
        ).records
    }
    relationships = driver.execute_query(
        "MATCH ()-[r]->() RETURN type(r) AS name, count(*) AS total"
    ).records
    sets = {
        "postgres": set(papers),
        "publication": graph,
        "current_embeddings": current,
        "publication_text": fulltext,
    }
    return {
        "requested": len(requested),
        "verified": all(ids == requested for ids in sets.values())
        and len(records) == len(requested),
        "corpora": {
            name: {
                "count": len(ids),
                "missing": sorted(requested - ids),
                "unexpected": sorted(ids - requested, key=str),
            }
            for name, ids in sets.items()
        },
        "metadata_differences": differences,
        "relationships": {r["name"]: r["total"] for r in relationships},
        "model_revision": encoder.model_revision,
        "preprocessing_version": encoder.preprocessing_version,
    }
