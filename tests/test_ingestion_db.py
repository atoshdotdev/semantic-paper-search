import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import select

from semantic_paper_search.embeddings import DIMENSIONS, EncodedDocuments
from semantic_paper_search.graph import get_neo4j
from semantic_paper_search.ingestion.pipeline import import_snapshot, reindex
from semantic_paper_search.models import IngestionRun, Paper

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
        paper = session.scalar(select(Paper).where(Paper.arxiv_id == arxiv_id))
        record = (
            get_neo4j()
            .execute_query(
                """
          MATCH (p:Publication {arxiv_id:$id})
          RETURN p.embedding AS embedding, p.embedding_content_hash AS content_hash,
                 p.embedded_at AS embedded_at""",
                id=arxiv_id,
            )
            .records[0]
        )
        return SimpleNamespace(abstract=paper.abstract, doi=paper.doi, **record)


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


def test_failed_batch_retains_metadata_and_rerun_completes(database, tmp_path) -> None:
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
    assert second_after.abstract == "Second change."
    assert second_after.content_hash == second_before.content_hash
    with database() as session:
        failed = session.scalars(
            select(IngestionRun).where(IngestionRun.status == "failed")
        ).one()
        assert failed.updated_count == 2 and failed.failed_count == 1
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
    get_neo4j().execute_query(
        "MATCH (p:Publication {arxiv_id:'0704.0001'}) REMOVE p.embedding"
    )

    report = ingest(database, encoder)

    assert report["updated"] == report["embedded"] == report["skipped"] == 1
    assert len(stored(database, "0704.0001").embedding) == DIMENSIONS


def test_newest_import_embeds_the_most_recent_submission(database, tmp_path) -> None:
    source = tmp_path / "newest.jsonl"
    source.write_text(
        FIXTURE.read_text().replace(
            "Mon, 2 Jan 2006 10:00:00 GMT", "Fri, 2 Jan 2009 10:00:00 GMT"
        )
    )
    report = import_snapshot(
        database,
        TestEncoder(),
        source,
        categories=frozenset(),
        limit=1,
        batch_size=64,
        order="newest",
    )

    assert report["order"] == "newest" and report["rows_read"] == 6
    assert report["inserted"] == report["embedded"] == 1
    with database() as session:
        assert session.scalars(select(Paper.arxiv_id)).one() == "cs/0601001"


def test_targeted_import_and_corpus_equality(database, graph):
    from semantic_paper_search.graphrag.retriever import retrieve
    from semantic_paper_search.ingestion.verify import verify_corpus

    encoder = TestEncoder()
    graph.execute_query("""
    CREATE (:Author {id:'a',name:'Lee'})-[:AUTHORED]->(:Publication
          {arxiv_id:'0704.0003', title:'Physics', source:'openalex'})
    """)

    def target(ids):
        return import_snapshot(
            database,
            encoder,
            FIXTURE,
            categories=frozenset(),
            limit=None,
            batch_size=2,
            requested=ids,
        )

    ids = {"0704.0003"}
    assert target(ids)["imported"] == ["0704.0003"]
    report = target(ids | {"0704.0004", "2501.01234"})
    assert report["missing"] == ["2501.01234"]
    assert report["failed_ids"] == ["0704.0004"]
    assert report["already_present"] == ["0704.0003"]
    assert report["failed"] == 2 and report["embedded"] == 0
    assert retrieve(graph, "physics")[0].authors[0].name == "Lee"
    with database() as session:
        result = verify_corpus(session, ids, encoder)
        assert result["verified"] and result["metadata_differences"]["title"] == [
            "0704.0003"
        ]
        graph.execute_query(
            "CREATE (:Publication {arxiv_id:'0704.9999', title:'Citation only'})"
        )
        assert not verify_corpus(session, ids, encoder)["verified"]


def test_graph_write_failure_and_reindex(database, graph, monkeypatch):
    from semantic_paper_search.ingestion.repository import PROJECT

    encoder = TestEncoder()
    execute = graph.execute_query

    def fail_project(query, **kwargs):
        if query == PROJECT:
            raise RuntimeError("projection failed")
        return execute(query, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(graph, "execute_query", fail_project)
        with pytest.raises(RuntimeError, match="projection failed"):
            ingest(database, encoder)
    with database() as session:
        assert session.scalar(select(IngestionRun.status)) == "failed"
        assert session.scalar(select(Paper.arxiv_id)) == "0704.0001"

    def repair(force=False):
        return reindex(
            database, encoder, arxiv_ids=(), batch_size=1, limit=1, force=force
        )

    assert repair()["embedded"] == 1
    assert repair()["embedded"] == 0
    encoder.preprocessing_version = "next"
    assert repair()["embedded"] == 1
    assert repair(True)["embedded"] == 1


def test_legacy_cache_requires_opt_in_and_keeps_metadata(database):
    from argparse import Namespace

    from alembic import command
    from alembic.config import Config
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    ingest(database, TestEncoder())
    config = Config("alembic.ini")
    with database.begin() as session:
        config.attributes["connection"] = session.connection()
        command.downgrade(config, "0002_minilm_cosine_index")
        session.execute(text("CREATE TABLE paper_embeddings_minilm (paper_id bigint)"))
    with (
        pytest.raises(DBAPIError, match="Legacy vector cache"),
        database.begin() as session,
    ):
        config.attributes["connection"] = session.connection()
        command.upgrade(config, "head")
    with database.begin() as session:
        config.attributes["connection"] = session.connection()
        config.cmd_opts = Namespace(x=["retire_cache=yes"])
        command.upgrade(config, "head")
        assert (
            session.scalar(text("SELECT to_regclass('paper_embeddings_minilm')"))
            is None
        )
        assert len(session.scalars(select(Paper)).all()) == 2
