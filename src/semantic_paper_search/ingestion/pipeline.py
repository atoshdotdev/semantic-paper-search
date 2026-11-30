import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import batched, islice
from pathlib import Path
from time import perf_counter
from typing import Literal

from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from semantic_paper_search.embeddings import DocumentEncoder
from semantic_paper_search.ingestion.kaggle import (
    ScanCounts,
    iter_papers,
    newest_papers,
)
from semantic_paper_search.ingestion.repository import (
    BatchResult,
    reindex_batch,
    store_batch,
)
from semantic_paper_search.models import IngestionRun

log = logging.getLogger(__name__)


@dataclass
class RunCounts(BatchResult):
    selected: int = 0
    failed: int = 0

    def add(self, batch: BatchResult, selected: int) -> None:
        self.inserted += batch.inserted
        self.updated += batch.updated
        self.skipped += batch.skipped
        self.embedded += batch.embedded
        self.truncated += batch.truncated
        self.selected += selected
        if self.selected % 1000 < selected:
            log.info(
                "Committed %s selected papers (%s embeddings)",
                self.selected,
                self.embedded,
            )


@contextmanager
def record_run(
    make_session: sessionmaker[Session], source: str, target: str, counts: RunCounts
) -> Iterator[int]:
    with make_session.begin() as session:
        run = IngestionRun(source=source, snapshot_or_cursor=target, status="running")
        session.add(run)
        session.flush()
        run_id = run.id
    error_summary = None
    try:
        yield run_id
    except (Exception, KeyboardInterrupt) as error:
        error_summary = type(error).__name__
        if not counts.failed:
            counts.failed = 1
        raise
    finally:
        with make_session.begin() as session:
            run = session.get(IngestionRun, run_id)
            if run is None:
                raise RuntimeError(f"Ingestion run {run_id} is missing")
            run.finished_at = datetime.now(UTC)
            run.status = "failed" if error_summary else "succeeded"
            run.inserted_count = counts.inserted
            run.updated_count = counts.updated
            run.skipped_count = counts.skipped
            run.failed_count = counts.failed
            run.error_summary = error_summary


def import_snapshot(
    make_session: sessionmaker[Session],
    encoder: DocumentEncoder,
    path: Path,
    *,
    categories: frozenset[str],
    limit: int | None,
    batch_size: int,
    order: Literal["snapshot", "newest"] = "snapshot",
) -> dict:
    if order == "newest" and limit is None:
        raise ValueError("newest-first import requires a paper limit")
    started = perf_counter()
    counts, scan = RunCounts(), ScanCounts()
    with record_run(make_session, "kaggle_import", str(path), counts) as run_id:
        selected = (
            newest_papers(path, categories, scan, limit)
            if order == "newest" and limit is not None
            else islice(iter_papers(path, categories, scan), limit)
        )
        for batch in batched(selected, batch_size):
            try:
                with make_session.begin() as session:
                    result = store_batch(session, batch, encoder)
            except (Exception, KeyboardInterrupt):
                counts.failed += len(batch)
                raise
            counts.add(result, len(batch))
    return {
        **run_report(make_session, run_id, counts, encoder, started),
        "rows_read": scan.rows,
        "order": order,
        "category_filter": sorted(categories),
        "filtered": scan.filtered,
        "rejected_by_reason": dict(scan.rejected),
    }


def reindex(
    make_session: sessionmaker[Session],
    encoder: DocumentEncoder,
    *,
    arxiv_ids: tuple[str, ...],
    limit: int | None,
    batch_size: int,
    force: bool,
) -> dict:
    started = perf_counter()
    counts = RunCounts()
    after = 0
    with record_run(
        make_session, "minilm_reindex", ",".join(arxiv_ids) or "active", counts
    ) as run_id:
        while limit is None or counts.selected < limit:
            size = (
                batch_size
                if limit is None
                else min(batch_size, limit - counts.selected)
            )
            with make_session.begin() as session:
                after, result = reindex_batch(
                    session,
                    encoder,
                    after=after,
                    batch_size=size,
                    arxiv_ids=arxiv_ids,
                    force=force,
                )
            if not result.embedded:
                break
            counts.add(result, result.embedded)
    return run_report(make_session, run_id, counts, encoder, started)


def run_report(
    make_session: sessionmaker[Session],
    run_id: int,
    counts: RunCounts,
    encoder: DocumentEncoder,
    started: float,
) -> dict:
    with make_session() as session:
        storage = session.execute(
            text(
                "SELECT pg_total_relation_size('papers'), "
                "pg_total_relation_size('paper_embeddings_minilm')"
            )
        ).one()
    return {
        "run_id": run_id,
        **asdict(counts),
        "model_revision": encoder.model_revision,
        "preprocessing_version": encoder.preprocessing_version,
        "elapsed_seconds": round(perf_counter() - started, 3),
        "truncation_rate": counts.truncated / counts.embedded
        if counts.embedded
        else None,
        "storage_bytes": {"papers": storage[0], "paper_embeddings_minilm": storage[1]},
    }
