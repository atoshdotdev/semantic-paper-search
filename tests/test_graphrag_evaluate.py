import csv
import json

import pytest

from semantic_paper_search.graphrag.evaluate import (
    MANUAL_COLUMN,
    Question,
    load_questions,
    run_all,
    run_one,
    save,
    score,
    summarize,
)
from semantic_paper_search.graphrag.llm import LLMError
from semantic_paper_search.graphrag.schemas import AskResponse, PublicationRef

ANSWERABLE = Question(
    id="q07",
    type="A",
    lang="en",
    question="Which papers did Giovanni Apruzzese co-author?",
    answerable=True,
    expected_ids=["2106.07961", "2106.09380"],
    expected_answer="Two papers.",
)
UNANSWERABLE = Question(
    id="q21",
    type="N",
    lang="en",
    question="Which papers use blockchain?",
    answerable=False,
    expected_ids=[],
    expected_answer="None.",
)


def reply(*arxiv_ids: str, sufficient: bool = True) -> AskResponse:
    return AskResponse(
        answer="Answer [1].",
        sufficient_data=sufficient,
        search_terms="terms",
        publications=[
            PublicationRef(
                number=n, arxiv_id=a, title=a, url=f"https://arxiv.org/abs/{a}"
            )
            for n, a in enumerate(arxiv_ids, start=1)
        ],
    )


def test_the_project_questions_file_is_valid() -> None:
    questions = load_questions()

    assert len(questions) >= 20
    assert len({q.id for q in questions}) == len(questions)
    assert {q.lang for q in questions} == {"mk", "en"}
    for question in questions:
        assert question.answerable == bool(question.expected_ids)
        assert question.answerable == (question.type != "N")


@pytest.mark.parametrize(
    ("expected", "cited", "recall", "precision"),
    [
        (["a", "b"], ["a", "x"], 0.5, 0.5),
        (["a", "b"], ["a", "b"], 1.0, 1.0),
        (["a", "b"], [], 0.0, None),
        ([], ["x"], None, 0.0),
        ([], [], None, None),
    ],
)
def test_score(expected, cited, recall, precision) -> None:
    result = score(expected, cited)

    assert result["recall"] == recall
    assert result["precision"] == precision


def test_run_one_scores_the_cited_papers() -> None:
    result = run_one(ANSWERABLE, "graphrag", lambda q: reply("2106.07961", "x"))

    assert result.found_ids == ["2106.07961"]
    assert result.search_terms == "terms"
    assert (result.recall, result.precision) == (0.5, 0.5)
    assert result.admits_correctly is True


def test_run_one_rewards_admitting_missing_data() -> None:
    result = run_one(UNANSWERABLE, "baseline", lambda q: reply(sufficient=False))

    assert result.admits_correctly is True
    assert result.recall is None


def test_run_one_records_an_error_instead_of_stopping() -> None:
    def broken(question: str) -> AskResponse:
        raise LLMError("Ollama is not running")

    result = run_one(ANSWERABLE, "graphrag", broken)

    assert result.error == "LLMError: Ollama is not running"
    assert result.admits_correctly is None


def test_run_all_asks_every_system_every_question() -> None:
    lines: list[str] = []
    asked: list[tuple[str, str]] = []

    def system(name: str):
        def ask(question: str) -> AskResponse:
            asked.append((name, question))
            return reply()

        return ask

    results = run_all(
        [ANSWERABLE, UNANSWERABLE],
        {"graphrag": system("graphrag"), "baseline": system("baseline")},
        progress=lines.append,
    )

    assert len(results) == len(asked) == len(lines) == 4
    assert lines[0].startswith("[1/2] q07 graphrag")


def test_summarize_groups_by_system_and_type() -> None:
    results = [
        run_one(ANSWERABLE, "graphrag", lambda q: reply("2106.07961", "2106.09380")),
        run_one(UNANSWERABLE, "graphrag", lambda q: reply("x")),
    ]

    summary = summarize(results)["graphrag"]

    assert summary["all"]["questions"] == 2
    assert summary["all"]["admits_correctly"] == 0.5
    assert summary["A"]["recall"] == 1.0
    assert summary["N"]["precision"] == 0.0


def test_save_writes_json_and_a_csv_for_manual_scoring(tmp_path) -> None:
    results = [run_one(ANSWERABLE, "graphrag", lambda q: reply("2106.07961"))]

    json_path, csv_path = save(results, tmp_path)

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["results"][0]["question_id"] == "q07"
    with csv_path.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["cited_ids"] == "2106.07961"
    assert rows[0][MANUAL_COLUMN] == ""
