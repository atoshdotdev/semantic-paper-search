"""Run the evaluation questions through GraphRAG and the vector baseline.

Usage, from the project folder with Neo4j and Ollama running:

    uv run --locked python -m semantic_paper_search.graphrag.evaluate

For every question and system it saves the answer and the cited papers, and
measures automatically:
- recall: how many of the expected papers the answer cites;
- precision: how many of the cited papers are expected;
- admits_correctly: sufficient_data matches whether the question is answerable.
Whether each claim is supported by its source is scored by hand in the CSV.
"""

import argparse
import csv
import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal

import httpx
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import BaseModel, TypeAdapter

from semantic_paper_search.graphrag.llm import LLMError
from semantic_paper_search.graphrag.schemas import AskResponse

System = Callable[[str], AskResponse]
QUESTIONS = Path("evaluation/questions.json")
RESULTS = Path("evaluation/results")
MANUAL_COLUMN = "supported_manual"
# Failures of one question that should be recorded, not stop the run.
RUN_ERRORS = (LLMError, DriverError, Neo4jError, httpx.HTTPError, ValueError)


class Question(BaseModel):
    id: str
    type: Literal["T", "A", "I", "C", "N"]
    lang: Literal["mk", "en"]
    question: str
    answerable: bool
    expected_ids: list[str]
    expected_answer: str


class Result(BaseModel):
    question_id: str
    type: str
    lang: str
    system: str
    question: str
    search_terms: str = ""
    answer: str
    sufficient_data: bool | None
    cited_ids: list[str]
    expected_ids: list[str]
    found_ids: list[str]
    recall: float | None
    precision: float | None
    admits_correctly: bool | None
    seconds: float
    error: str | None = None


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    return TypeAdapter(list[Question]).validate_json(path.read_bytes())


def score(expected: list[str], cited: list[str]) -> dict:
    """Recall and precision of the cited papers; None when they are undefined."""
    found = [arxiv_id for arxiv_id in cited if arxiv_id in set(expected)]
    return {
        "found_ids": found,
        "recall": len(found) / len(expected) if expected else None,
        "precision": len(found) / len(cited) if cited else None,
    }


def run_one(question: Question, name: str, system: System) -> Result:
    """Ask one system one question; an error is recorded, not raised."""
    started = time.perf_counter()
    try:
        response = system(question.question)
    except RUN_ERRORS as error:
        return Result(
            question_id=question.id,
            type=question.type,
            lang=question.lang,
            system=name,
            question=question.question,
            answer="",
            sufficient_data=None,
            cited_ids=[],
            expected_ids=question.expected_ids,
            found_ids=[],
            recall=None,
            precision=None,
            admits_correctly=None,
            seconds=round(time.perf_counter() - started, 1),
            error=f"{type(error).__name__}: {error}",
        )
    cited = [publication.arxiv_id for publication in response.publications]
    return Result(
        question_id=question.id,
        type=question.type,
        lang=question.lang,
        system=name,
        question=question.question,
        search_terms=response.search_terms,
        answer=response.answer,
        sufficient_data=response.sufficient_data,
        cited_ids=cited,
        expected_ids=question.expected_ids,
        **score(question.expected_ids, cited),
        admits_correctly=response.sufficient_data == question.answerable,
        seconds=round(time.perf_counter() - started, 1),
    )


def run_all(
    questions: list[Question],
    systems: dict[str, System],
    progress: Callable[[str], None] = print,
) -> list[Result]:
    results = []
    for number, question in enumerate(questions, start=1):
        for name, system in systems.items():
            result = run_one(question, name, system)
            status = result.error or f"recall={result.recall} {result.seconds}s"
            progress(f"[{number}/{len(questions)}] {question.id} {name}: {status}")
            results.append(result)
    return results


def mean(values: list[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return round(sum(known) / len(known), 2) if known else None


def summarize(results: list[Result]) -> dict:
    """Averages per system, overall and per question type."""
    summary: dict = {}
    for name in dict.fromkeys(result.system for result in results):
        rows = [result for result in results if result.system == name]
        groups = {"all": rows}
        for row in rows:
            groups.setdefault(row.type, []).append(row)
        summary[name] = {
            group: {
                "questions": len(items),
                "recall": mean([item.recall for item in items]),
                "precision": mean([item.precision for item in items]),
                "admits_correctly": mean(
                    [
                        None
                        if item.admits_correctly is None
                        else float(item.admits_correctly)
                        for item in items
                    ]
                ),
                "errors": sum(item.error is not None for item in items),
            }
            for group, items in groups.items()
        }
    return summary


def save(results: list[Result], folder: Path = RESULTS) -> tuple[Path, Path]:
    """A JSON file with everything and a CSV with an empty column to score by hand."""
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    json_path = folder / f"run-{stamp}.json"
    csv_path = folder / f"run-{stamp}.csv"
    json_path.write_text(
        json.dumps(
            {
                "summary": summarize(results),
                "results": [result.model_dump() for result in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    fields = [*Result.model_fields, MANUAL_COLUMN]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            row = result.model_dump()
            for key in ("cited_ids", "expected_ids", "found_ids"):
                row[key] = " ".join(row[key])
            writer.writerow({**row, MANUAL_COLUMN: ""})
    return json_path, csv_path


def main() -> None:
    from semantic_paper_search.embeddings import search_encoder
    from semantic_paper_search.graphrag.answer import answer_question
    from semantic_paper_search.graphrag.baseline import answer_baseline
    from semantic_paper_search.graphrag.clients import get_neo4j, get_settings

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--only", nargs="*", help="Question IDs, e.g. q07 q14")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    if args.only:
        questions = [q for q in questions if q.id in set(args.only)]
    driver, settings = get_neo4j(), get_settings()
    with httpx.Client() as client:
        systems: dict[str, System] = {
            "graphrag": lambda q: answer_question(driver, client, settings, q),
            "baseline": lambda q: answer_baseline(
                driver, client, settings, search_encoder, q
            ),
        }
        results = run_all(questions, systems)
    json_path, csv_path = save(results)
    print(json.dumps(summarize(results)["graphrag"]["all"], indent=2))
    print(json.dumps(summarize(results)["baseline"]["all"], indent=2))
    print(f"Saved {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
