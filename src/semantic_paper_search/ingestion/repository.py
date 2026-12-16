from collections.abc import Collection
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from semantic_paper_search.embeddings import (
    DocumentEncoder,
    content_hash,
    document_input,
)
from semantic_paper_search.graph import current_ids, get_neo4j, valid_vector
from semantic_paper_search.ingestion.kaggle import NormalizedPaper
from semantic_paper_search.models import Paper

# Serialize writes from import and reindex for each transaction, including metadata reads.
CORPUS_WRITE_LOCK = 431397108


@dataclass
class BatchResult:
    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    embedded: int = 0
    truncated: int = 0


def lock_corpus(session: Session) -> None:
    session.execute(select(func.pg_advisory_xact_lock(CORPUS_WRITE_LOCK)))


def store_batch(
    session: Session, batch: tuple[NormalizedPaper, ...]
) -> tuple[BatchResult, set[str]]:
    lock_corpus(session)
    unique = {}
    for record in batch:
        previous = unique.get(record.arxiv_id)
        if previous is None or not older(record, previous):
            unique[record.arxiv_id] = record
    result = BatchResult(skipped=len(batch) - len(unique))
    states = {
        paper.arxiv_id: paper
        for paper in session.scalars(select(Paper).where(Paper.arxiv_id.in_(unique)))
    }
    unchanged = set()
    for record in unique.values():
        fields = record.model_dump()
        fields["authors"] = [
            author.model_dump(exclude_none=True) for author in record.authors
        ]
        fields["versions"] = [
            version.model_dump(mode="json") for version in record.versions
        ]
        document = document_input(record.title, record.abstract)
        digest = content_hash(document)
        fields["content_hash"] = digest

        if record.arxiv_id in states:
            paper = states[record.arxiv_id]
            if older(record, paper):
                result.skipped += 1
                continue
            metadata_changed = any(
                getattr(paper, key) != value for key, value in fields.items()
            )
            if metadata_changed:
                for key, value in fields.items():
                    setattr(paper, key, value)
                result.updated += 1
            else:
                unchanged.add(record.arxiv_id)
                result.skipped += 1
        else:
            paper = Paper(**fields)
            session.add(paper)
            result.inserted += 1

    return result, unchanged


def older(record: NormalizedPaper, previous: NormalizedPaper | Paper) -> bool:
    previous_date = previous.source_updated_at
    return previous_date is not None and (
        record.source_updated_at is None or record.source_updated_at < previous_date
    )


PROJECT = """
UNWIND $rows AS row
MERGE (p:Publication {arxiv_id: row.arxiv_id})
ON CREATE SET p.source = 'arxiv'
SET p.active = row.active, p.categories = row.categories, p.submitted_at = row.submitted_at,
    p.content_hash = row.content_hash, p.url = coalesce(p.url, row.url),
    p.title = coalesce(p.title, row.title), p.abstract = coalesce(p.abstract, row.abstract),
    p.year = coalesce(p.year, row.year)
FOREACH (_ IN CASE WHEN p.source = 'arxiv' THEN [1] ELSE [] END |
    SET p.title = row.title, p.abstract = row.abstract, p.year = row.year)
FOREACH (_ IN CASE WHEN row.embedding IS NOT NULL THEN [1] ELSE [] END |
    SET p.embedding = row.embedding, p.embedding_content_hash = row.content_hash,
        p.model_revision = $revision, p.preprocessing_version = $version,
        p.embedded_at = datetime.realtime())
"""


@dataclass
class SyncResult:
    last_id: int
    embedded: set[str]
    truncated: int
    inactive: set[str]


def sync_papers(
    session: Session,
    encoder: DocumentEncoder,
    *,
    arxiv_ids: Collection[str],
    after: int = 0,
    batch_size: int | None = None,
    force: bool = False,
    active_only: bool = False,
) -> SyncResult:
    # Re-read after the metadata commit under the same writer lock as import.
    lock_corpus(session)
    query = select(Paper).where(Paper.id > after)
    if arxiv_ids:
        query = query.where(Paper.arxiv_id.in_(arxiv_ids))
    if active_only:
        query = query.where(Paper.active)
    papers = session.scalars(query.order_by(Paper.id).limit(batch_size)).all()
    if not papers:
        return SyncResult(after, set(), 0, set())
    rows = [
        {
            "arxiv_id": p.arxiv_id,
            "title": p.title,
            "abstract": p.abstract,
            "content_hash": p.content_hash,
            "active": p.active,
            "categories": p.categories,
            "submitted_at": p.submitted_at,
            "year": p.submitted_at.year,
            "url": f"https://arxiv.org/abs/{p.arxiv_id}",
        }
        for p in papers
    ]
    current = (
        set()
        if force
        else current_ids(
            [{"arxiv_id": p.arxiv_id, "content_hash": p.content_hash} for p in papers],
            encoder,
        )
    )
    pending = [row for row in rows if row["active"] and row["arxiv_id"] not in current]
    truncated = 0
    if pending:
        encoded = encoder.encode_documents(
            [document_input(row["title"], row["abstract"]) for row in pending]
        )
        for row, vector in zip(pending, encoded.vectors, strict=True):
            row["embedding"] = valid_vector(vector)
        truncated = encoded.truncated
    get_neo4j().execute_query(
        PROJECT,
        rows=rows,
        revision=encoder.model_revision,
        version=encoder.preprocessing_version,
    )
    return SyncResult(
        papers[-1].id,
        {row["arxiv_id"] for row in pending},
        truncated,
        {p.arxiv_id for p in papers if not p.active},
    )
