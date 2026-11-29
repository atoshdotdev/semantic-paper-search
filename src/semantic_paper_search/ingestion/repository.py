from dataclasses import dataclass

from sqlalchemy import func, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from semantic_paper_search.embeddings import (
    DocumentEncoder,
    content_hash,
    document_input,
)
from semantic_paper_search.ingestion.kaggle import NormalizedPaper
from semantic_paper_search.models import Paper, PaperEmbeddingMiniLM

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
    session: Session, batch: tuple[NormalizedPaper, ...], encoder: DocumentEncoder
) -> BatchResult:
    lock_corpus(session)
    unique = {}
    for record in batch:
        previous = unique.get(record.arxiv_id)
        if previous is None or not older(record, previous):
            unique[record.arxiv_id] = record
    result = BatchResult(skipped=len(batch) - len(unique))
    embedding = PaperEmbeddingMiniLM
    states = {
        paper.arxiv_id: (paper, (digest, revision, preprocessing))
        for paper, digest, revision, preprocessing in session.execute(
            select(
                Paper,
                embedding.content_hash,
                embedding.model_revision,
                embedding.preprocessing_version,
            )
            .outerjoin(embedding)
            .where(Paper.arxiv_id.in_(unique))
        )
    }

    pending = []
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
        expected = (digest, encoder.model_revision, encoder.preprocessing_version)

        if record.arxiv_id in states:
            paper, state = states[record.arxiv_id]
            if older(record, paper):
                result.skipped += 1
                continue
            metadata_changed = any(
                getattr(paper, key) != value for key, value in fields.items()
            )
            if metadata_changed:
                for key, value in fields.items():
                    setattr(paper, key, value)
            if metadata_changed or state != expected:
                result.updated += 1
            else:
                result.skipped += 1
        else:
            paper = Paper(**fields)
            session.add(paper)
            state = None
            result.inserted += 1

        if state != expected:
            pending.append((paper, document, digest))
    write_vectors(session, pending, encoder, result)
    return result


def older(record: NormalizedPaper, previous: NormalizedPaper | Paper) -> bool:
    previous_date = previous.source_updated_at
    return previous_date is not None and (
        record.source_updated_at is None or record.source_updated_at < previous_date
    )


def reindex_batch(
    session: Session,
    encoder: DocumentEncoder,
    *,
    after: int,
    batch_size: int,
    arxiv_ids: tuple[str, ...],
    force: bool,
) -> tuple[int, BatchResult]:
    lock_corpus(session)
    embedding = PaperEmbeddingMiniLM
    query = select(Paper).where(Paper.active, Paper.id > after)
    if arxiv_ids:
        query = query.where(Paper.arxiv_id.in_(arxiv_ids))
    if not force:
        query = query.outerjoin(embedding).where(
            or_(
                embedding.paper_id.is_(None),
                embedding.content_hash != Paper.content_hash,
                embedding.model_revision != encoder.model_revision,
                embedding.preprocessing_version != encoder.preprocessing_version,
            )
        )
    papers = session.scalars(query.order_by(Paper.id).limit(batch_size)).all()
    pending = []
    for paper in papers:
        document = document_input(paper.title, paper.abstract)
        paper.content_hash = content_hash(document)
        pending.append((paper, document, paper.content_hash))
    result = BatchResult()
    write_vectors(session, pending, encoder, result)
    return (papers[-1].id if papers else after), result


def write_vectors(
    session: Session,
    pending: list[tuple[Paper, str, str]],
    encoder: DocumentEncoder,
    result: BatchResult,
) -> None:
    if not pending:
        return
    encoded = encoder.encode_documents([document for _, document, _ in pending])
    session.flush()
    rows = [
        {
            "paper_id": paper.id,
            "embedding": vector,
            "model_revision": encoder.model_revision,
            "preprocessing_version": encoder.preprocessing_version,
            "content_hash": digest,
        }
        for (paper, _, digest), vector in zip(pending, encoded.vectors, strict=True)
    ]
    statement = insert(PaperEmbeddingMiniLM).values(rows)
    session.execute(
        statement.on_conflict_do_update(
            index_elements=[PaperEmbeddingMiniLM.paper_id],
            set_={
                "embedding": statement.excluded.embedding,
                "model_revision": statement.excluded.model_revision,
                "preprocessing_version": statement.excluded.preprocessing_version,
                "content_hash": statement.excluded.content_hash,
                "embedded_at": func.now(),
            },
        )
    )
    result.embedded = len(rows)
    result.truncated = encoded.truncated
