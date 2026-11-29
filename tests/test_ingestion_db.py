import hashlib
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

from semantic_paper_search.embeddings import DIMENSIONS, EncodedDocuments
from semantic_paper_search.ingestion.pipeline import import_snapshot, reindex
from semantic_paper_search.models import Base, IngestionRun, Paper, PaperEmbeddingMiniLM

FIXTURE = Path(__file__).parent / "fixtures" / "arxiv.jsonl"


class TestEncoder:
    __test__ = False
    model_revision = "test-revision"
    preprocessing_version = "test-preprocessing"

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call

    def encode_documents(self, documents: list[str]) -> EncodedDocuments:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("simulated encoder failure")
        vectors = np.zeros((len(documents), DIMENSIONS), dtype=np.float32)
        for index, document in enumerate(documents):
            vectors[index, hashlib.sha256(document.encode()).digest()[0]] = 1
        return EncodedDocuments(vectors, 0)


@pytest.fixture
def database():
    url = os.environ.get("INGESTION_TEST_DATABASE_URL")
    if not url:
        pytest.skip(
            "set INGESTION_TEST_DATABASE_URL to a PostgreSQL database with pgvector"
        )
    schema = f"ingestion_test_{uuid4().hex}"
    admin = create_engine(url)
    with admin.begin() as connection:
        connection.execute(
            text("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        )
        connection.execute(CreateSchema(schema))
    engine = create_engine(
        url, connect_args={"options": f"-csearch_path={schema},public"}
    )
    try:
        # The public schema supplies pgvector. Create local tables even if it
        # already has tables of the same name.
        Base.metadata.create_all(engine, checkfirst=False)
        yield sessionmaker(engine)
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
        admin.dispose()


def ingest(database, encoder, source: Path = FIXTURE) -> dict:
    return import_snapshot(
        database,
        encoder,
        source,
        categories=frozenset({"cs.LG", "cs.IR"}),
        limit=None,
        batch_size=1,
    )


def stored(database, arxiv_id: str):
    with database() as session:
        return session.execute(
            select(
                Paper.abstract,
                Paper.doi,
                PaperEmbeddingMiniLM.embedding,
                PaperEmbeddingMiniLM.content_hash,
                PaperEmbeddingMiniLM.embedded_at,
            )
            .join(PaperEmbeddingMiniLM)
            .where(Paper.arxiv_id == arxiv_id)
        ).one()


def test_rerun_metadata_only_and_changed_abstract(database, tmp_path) -> None:
    encoder = TestEncoder()
    first = ingest(database, encoder)
    assert first["inserted"] == first["embedded"] == 2
    before = stored(database, "0704.0001")

    same = ingest(database, encoder)
    assert same["skipped"] == 2 and same["embedded"] == 0
    assert encoder.calls == 2

    update = tmp_path / "update.jsonl"
    content = FIXTURE.read_text().replace('"doi":null', '"doi":"10.1000/example"')
    update.write_text(content)
    metadata = ingest(database, encoder, update)
    assert metadata["updated"] == 1 and metadata["embedded"] == 0
    after_metadata = stored(database, "0704.0001")
    assert after_metadata.doi == "10.1000/example"
    assert after_metadata.embedded_at == before.embedded_at

    update.write_text(
        content.replace("mathematical notation.", "revised mathematical notation.")
    )
    changed = ingest(database, encoder, update)
    after_change = stored(database, "0704.0001")
    assert changed["updated"] == changed["embedded"] == 1
    assert after_change.content_hash != before.content_hash
    assert not np.array_equal(after_change.embedding, before.embedding)
    assert "revised" in after_change.abstract
    with database() as session:
        assert len(session.scalars(select(Paper)).all()) == 2


def test_failed_batch_rolls_back_and_rerun_completes(database, tmp_path) -> None:
    ingest(database, TestEncoder())
    update = tmp_path / "update.jsonl"
    update.write_text(
        FIXTURE.read_text()
        .replace("mathematical notation.", "first change.")
        .replace("A second abstract.", "Second change.")
    )
    second_before = stored(database, "cs/0601001")
    with pytest.raises(RuntimeError, match="simulated encoder failure"):
        ingest(database, TestEncoder(fail_on_call=2), update)

    assert "first change" in stored(database, "0704.0001").abstract
    second_after = stored(database, "cs/0601001")
    assert second_after.abstract == second_before.abstract
    assert second_after.content_hash == second_before.content_hash
    with database() as session:
        failed = session.scalars(
            select(IngestionRun).where(IngestionRun.status == "failed")
        ).one()
        assert failed.updated_count == failed.failed_count == 1
    retry = ingest(database, TestEncoder(), update)
    assert retry["embedded"] == retry["skipped"] == 1
    assert stored(database, "cs/0601001").abstract == "Second change."


def test_reindex_targets_only_the_requested_stale_vector(database) -> None:
    encoder = TestEncoder()
    ingest(database, encoder)
    first = stored(database, "0704.0001")
    second = stored(database, "cs/0601001")
    encoder.model_revision = "next-revision"
    report = reindex(
        database,
        encoder,
        arxiv_ids=("cs/0601001",),
        limit=None,
        batch_size=64,
        force=False,
    )

    assert report["embedded"] == 1
    assert stored(database, "0704.0001").embedded_at == first.embedded_at
    assert stored(database, "cs/0601001").embedded_at > second.embedded_at


def test_import_repairs_missing_vector(database) -> None:
    encoder = TestEncoder()
    ingest(database, encoder)
    with database.begin() as session:
        paper_id = session.scalar(select(Paper.id).where(Paper.arxiv_id == "0704.0001"))
        session.delete(session.get(PaperEmbeddingMiniLM, paper_id))

    report = ingest(database, encoder)

    assert report["updated"] == report["embedded"] == report["skipped"] == 1
    assert len(stored(database, "0704.0001").embedding) == DIMENSIONS
