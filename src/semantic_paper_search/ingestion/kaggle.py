import csv
import json
import logging
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from email.utils import parsedate_to_datetime
from heapq import nsmallest
from pathlib import Path
from typing import BinaryIO

from pydantic import BaseModel

DEFAULT_CATEGORIES = frozenset(
    {"cs.AI", "cs.CL", "cs.CV", "cs.DB", "cs.IR", "cs.LG", "cs.SE"}
)
ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-zA-Z.-]+/\d{7})", re.ASCII)
CATEGORY = re.compile(r"[a-z][a-z-]*(?:\.[a-zA-Z][a-zA-Z-]*)?", re.ASCII)
VERSION = re.compile(r"v[1-9]\d{0,5}", re.ASCII)
MAX_LINE_BYTES = 2 * 1024 * 1024
SOURCE_FIELDS = (
    "id",
    "submitter",
    "authors",
    "title",
    "comments",
    "journal-ref",
    "doi",
    "report-no",
    "categories",
    "license",
    "abstract",
    "versions",
    "update_date",
    "authors_parsed",
)
log = logging.getLogger(__name__)


class Author(BaseModel):
    family: str | None = None
    given: str = ""
    suffix: str = ""
    display_name: str | None = None


class Version(BaseModel):
    version: str
    created: datetime


class NormalizedPaper(BaseModel):
    arxiv_id: str
    title: str
    abstract: str
    authors: list[Author]
    categories: list[str]
    primary_category: str
    submitted_at: datetime
    source_updated_at: datetime | None
    doi: str | None
    journal_ref: str | None
    license: str | None
    versions: list[Version]


class InvalidRecord(ValueError):
    """A row cannot be represented as a normalized paper."""


def clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    # PostgreSQL text rejects NUL. Keep scientific notation, Unicode and TeX intact.
    return " ".join(
        value.encode("utf-8", "replace").decode().replace("\x00", " ").split()
    )


def normalize(row: dict) -> NormalizedPaper:
    arxiv_id = clean_text(row.get("id"))
    if not ARXIV_ID.fullmatch(arxiv_id):
        raise InvalidRecord("invalid_id")
    title = clean_text(row.get("title"))
    abstract = clean_text(row.get("abstract"))
    if not title:
        raise InvalidRecord("missing_title")
    if not abstract:
        raise InvalidRecord("missing_abstract")
    categories = list(dict.fromkeys(clean_text(row.get("categories")).split()))
    if not categories or not all(CATEGORY.fullmatch(code) for code in categories):
        raise InvalidRecord("invalid_categories")

    versions = {}
    raw_versions = row.get("versions")
    for item in raw_versions if isinstance(raw_versions, list) else []:
        if not isinstance(item, dict):
            continue
        version = clean_text(item.get("version"))
        if not VERSION.fullmatch(version):
            continue
        try:
            created = parsedate_to_datetime(clean_text(item.get("created")))
            if created.tzinfo is None:
                created = created.replace(tzinfo=UTC)
            versions[version] = Version(
                version=version, created=created.astimezone(UTC)
            )
        except (ValueError, OverflowError):
            continue
    if "v1" not in versions:
        raise InvalidRecord("missing_or_invalid_first_submission")

    authors = []
    raw_authors = row.get("authors_parsed")
    if isinstance(raw_authors, list):
        for item in raw_authors:
            if isinstance(item, list) and item and (family := clean_text(item[0])):
                _, given, suffix = (item + ["", ""])[:3]
                authors.append(
                    Author(
                        family=family,
                        given=clean_text(given),
                        suffix=clean_text(suffix),
                    )
                )
    if not authors and (display := clean_text(row.get("authors"))):
        authors.append(Author(display_name=display))

    updated = clean_text(row.get("update_date"))
    try:
        source_updated_at = datetime.combine(date.fromisoformat(updated), time.min, UTC)
    except ValueError:
        source_updated_at = None

    return NormalizedPaper(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=authors,
        categories=categories,
        primary_category=categories[0],
        submitted_at=versions["v1"].created,
        source_updated_at=source_updated_at,
        doi=clean_text(row.get("doi")) or None,
        journal_ref=clean_text(row.get("journal-ref")) or None,
        license=clean_text(row.get("license")) or None,
        versions=sorted(versions.values(), key=lambda item: int(item.version[1:])),
    )


@dataclass
class ScanCounts:
    matched: set[str] = field(default_factory=set)
    rows: int = 0
    filtered: int = 0
    rejected: Counter[str] = field(default_factory=Counter)
    missing: Counter[str] = field(
        default_factory=lambda: Counter(dict.fromkeys(SOURCE_FIELDS, 0))
    )


def iter_papers(
    path: Path,
    categories: frozenset[str],
    counts: ScanCounts,
    *,
    collect_missing: bool = False,
) -> Iterator[NormalizedPaper]:
    with path.open("rb") as rows:
        for _, paper in scan_papers(rows, categories, counts, collect_missing):
            yield paper


def scan_papers(
    rows: BinaryIO,
    categories: frozenset[str],
    counts: ScanCounts,
    collect_missing: bool = False,
    requested: set[str] | None = None,
) -> Iterator[tuple[int, NormalizedPaper]]:
    while line := rows.readline(MAX_LINE_BYTES + 1):
        counts.rows += 1
        if len(line) > MAX_LINE_BYTES:
            while line and not line.endswith(b"\n"):
                line = rows.readline(MAX_LINE_BYTES + 1)
            counts.rejected["line_too_large"] += 1
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            counts.rejected["invalid_json"] += 1
            continue
        if not isinstance(row, dict):
            counts.rejected["invalid_json_object"] += 1
            continue
        if requested is not None:
            key = clean_text(row.get("id"))
            if key not in requested:
                counts.filtered += 1
                continue
            counts.matched.add(key)
        if collect_missing:
            for key in SOURCE_FIELDS:
                value = row.get(key)
                if (
                    value is None
                    or value == []
                    or (isinstance(value, str) and not value.strip())
                ):
                    counts.missing[key] += 1
        if categories and not categories.intersection(
            clean_text(row.get("categories")).split()
        ):
            counts.filtered += 1
            continue
        try:
            yield rows.tell() - len(line), normalize(row)
        except InvalidRecord as error:
            counts.rejected[str(error)] += 1


def newest_papers(
    path: Path, categories: frozenset[str], counts: ScanCounts, limit: int
) -> Iterator[NormalizedPaper]:
    log.info("Scanning the snapshot to select the %s newest eligible papers", limit)
    with path.open("rb") as rows:
        selected = nsmallest(limit, submission_positions(rows, categories, counts))
        log.info("Scanned %s rows. Selected %s papers.", counts.rows, len(selected))
        for _, arxiv_id, offset in selected:
            rows.seek(offset)
            paper = normalize(json.loads(rows.readline(MAX_LINE_BYTES + 1)))
            if paper.arxiv_id != arxiv_id:
                raise ValueError("snapshot changed during newest-first selection")
            yield paper


def submission_positions(
    rows: BinaryIO, categories: frozenset[str], counts: ScanCounts
) -> Iterator[tuple[float, str, int]]:
    next_progress = 500_000
    for offset, paper in scan_papers(rows, categories, counts):
        if counts.rows >= next_progress:
            log.info("Scanned %s snapshot rows", counts.rows)
            next_progress = counts.rows + 500_000
        # Keep offsets in the heap so memory does not scale with abstract length.
        yield -paper.submitted_at.timestamp(), paper.arxiv_id, offset


def read_ids(path: Path) -> set[str]:
    """Read a single ID column or a named column in a larger CSV."""
    ids = set()
    column = None
    with path.open(encoding="utf-8-sig", newline="") as file:
        for number, row in enumerate(csv.reader(file, strict=True), 1):
            if not row:
                continue
            if column is None:
                names = [field.strip().lower().replace(" ", "_") for field in row]
                for name in ("arxiv_id", "arxivid", "id"):
                    if name in names:
                        column = names.index(name)
                        break
                if column is not None:
                    continue
                if len(row) != 1:
                    raise ValueError("expected an arxiv_id column")
                column = 0
            value = row[column].strip() if column < len(row) else ""
            key = re.sub(r"v[1-9][0-9]*$", "", value.removeprefix("arXiv:"))
            if not ARXIV_ID.fullmatch(key):
                raise ValueError(f"invalid arXiv ID on row {number}: {value!r}")
            if key in ids:
                raise ValueError(f"duplicate arXiv ID on row {number}: {key}")
            ids.add(key)
    if not ids:
        raise ValueError("empty ID list")
    return ids


def targeted_papers(path: Path, requested: set[str], counts: ScanCounts):
    remaining = requested.copy()
    with path.open("rb") as rows:
        for _, paper in scan_papers(rows, frozenset(), counts, requested=remaining):
            remaining.remove(paper.arxiv_id)
            yield paper
            if not remaining:
                return
