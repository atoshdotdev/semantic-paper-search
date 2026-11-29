from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path

from semantic_paper_search.ingestion.kaggle import ScanCounts, iter_papers


@dataclass
class TextLengths:
    count: int = 0
    total: int = 0
    minimum: int | None = None
    maximum: int | None = None

    def add(self, text: str) -> None:
        length = len(text)
        self.minimum = length if self.minimum is None else min(length, self.minimum)
        self.maximum = length if self.maximum is None else max(length, self.maximum)
        self.total += length
        self.count += 1

    def report(self) -> dict:
        return {
            "min": self.minimum,
            "max": self.maximum,
            "mean": round(self.total / self.count, 2) if self.count else None,
        }


@dataclass
class DateRange:
    earliest: datetime | None = None
    latest: datetime | None = None

    def add(self, value: datetime | None) -> None:
        if value is not None:
            self.earliest = (
                value if self.earliest is None else min(value, self.earliest)
            )
            self.latest = value if self.latest is None else max(value, self.latest)

    def report(self) -> dict:
        return {
            "first": self.earliest.isoformat() if self.earliest else None,
            "last": self.latest.isoformat() if self.latest else None,
        }


def explore(path: Path, categories: frozenset[str], limit: int | None) -> dict:
    counts = ScanCounts()
    papers = 0
    category_counts = Counter()
    title, abstract = TextLengths(), TextLengths()
    submitted, updated = DateRange(), DateRange()
    for paper in islice(
        iter_papers(path, categories, counts, collect_missing=True), limit
    ):
        papers += 1
        category_counts.update(paper.categories)
        title.add(paper.title)
        abstract.add(paper.abstract)
        submitted.add(paper.submitted_at)
        updated.add(paper.source_updated_at)
    return {
        "source": str(path),
        "category_filter": sorted(categories),
        "rows_read": counts.rows,
        "selected": papers,
        "filtered": counts.filtered,
        "rejected_by_reason": dict(counts.rejected),
        "category_counts": dict(category_counts.most_common()),
        "submitted_at": submitted.report(),
        "source_updated_at": updated.report(),
        "text_length_characters": {
            "title": title.report(),
            "abstract": abstract.report(),
        },
        "missing_source_values": dict(counts.missing),
    }
