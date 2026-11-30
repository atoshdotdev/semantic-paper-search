from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from semantic_paper_search.ingestion.explore import explore
from semantic_paper_search.ingestion.kaggle import (
    DEFAULT_CATEGORIES,
    ScanCounts,
    iter_papers,
    newest_papers,
)

FIXTURE = Path(__file__).parent / "fixtures" / "arxiv.jsonl"


def test_snapshot_normalizes_cross_lists_and_legacy_ids() -> None:
    counts = ScanCounts()
    first, second = iter_papers(FIXTURE, DEFAULT_CATEGORIES, counts)

    assert first.categories == ["hep-ph", "cs.LG"]
    assert first.primary_category == "hep-ph"
    assert first.title == "A short paper on $E=mc^2$"
    assert first.abstract == "An abstract with mathematical notation."
    assert first.authors[0].family == "Researcher"
    assert first.submitted_at == datetime(2007, 4, 2, 19, 18, 42, tzinfo=UTC)
    assert second.arxiv_id == "cs/0601001"
    assert second.authors[0].display_name == "B. Lee"
    assert counts.filtered == 1
    assert counts.rejected == Counter(
        missing_abstract=1, missing_or_invalid_first_submission=1, invalid_json=1
    )


def test_exploration_reports_raw_missing_and_normalized_statistics() -> None:
    report = explore(FIXTURE, frozenset(), None)

    assert report["rows_read"] == 6
    assert report["selected"] == 3
    assert report["category_counts"]["physics.acc-ph"] == 1
    assert report["missing_source_values"]["abstract"] == 1
    assert report["submitted_at"]["first"] == "2006-01-02T10:00:00+00:00"
    assert report["text_length_characters"]["abstract"]["min"] == 18


def test_limit_counts_valid_records_in_snapshot_order() -> None:
    report = explore(FIXTURE, DEFAULT_CATEGORIES, 1)

    assert report["rows_read"] == 1
    assert report["category_counts"] == {"hep-ph": 1, "cs.LG": 1}


def test_newest_selection_scans_past_early_records_and_reports_invalid_rows() -> None:
    counts = ScanCounts()
    selected = list(newest_papers(FIXTURE, frozenset(), counts, 2))

    assert [paper.arxiv_id for paper in selected] == ["0704.0001", "0704.0003"]
    assert selected[0].submitted_at > selected[1].submitted_at
    assert counts.rows == 6
    assert counts.rejected["missing_or_invalid_first_submission"] == 1


def test_newest_selection_applies_category_filter_and_breaks_ties_by_id(
    tmp_path,
) -> None:
    source = FIXTURE.read_text().splitlines()
    third = source[2].replace("09:00:00", "19:18:42")
    tied = tmp_path / "tied.jsonl"
    tied.write_text("\n".join((third, source[1], source[0])) + "\n")

    selected = list(newest_papers(tied, frozenset(), ScanCounts(), 1))
    assert [paper.arxiv_id for paper in selected] == ["0704.0001"]

    counts = ScanCounts()
    filtered = list(newest_papers(tied, frozenset({"cs.IR"}), counts, 1))
    assert [paper.arxiv_id for paper in filtered] == ["cs/0601001"]
    assert counts.filtered == 2
