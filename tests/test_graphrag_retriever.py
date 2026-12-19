from unittest.mock import Mock

from neo4j import Driver

from semantic_paper_search.graphrag.retriever import (
    AUTHOR_INDEX,
    FULLTEXT_INDEX,
    INSTITUTION_INDEX,
    MAX_PAPERS,
    QueryPlan,
    all_terms,
    lucene_query,
    retrieve,
)

ROW = {
    "arxiv_id": "2306.06029",
    "title": "HiTZ@Antidote: Argumentation-driven Explainable AI for Digital Medicine",
    "year": 2023,
    "url": "https://arxiv.org/abs/2306.06029",
    "abstract": "Explanations for clinical decisions.",
    "authors": [
        {"id": "A3", "name": "Last Author", "position": "last", "institutions": []},
        {
            "id": "A5087067510",
            "name": "Rodrigo Agerri",
            "position": "first",
            "institutions": ["University of the Basque Country"],
        },
        {"id": "A2", "name": "Middle Author", "position": "middle", "institutions": []},
    ],
    "topics": ["Explainable Artificial Intelligence (XAI)"],
    "cites": [{"arxiv_id": "2211.09317", "title": "Explainable AI in Medicine"}],
}


def driver_returning(*rows: dict, ids: dict[str, list[str]] | None = None) -> Mock:
    """A fake Neo4j: search queries return IDs per index, the facts query `rows`."""
    found = ids if ids is not None else {FULLTEXT_INDEX: [r["arxiv_id"] for r in rows]}

    def execute_query(cypher: str, **kwargs):
        if "UNWIND" in cypher:
            data = [row for row in rows if row["arxiv_id"] in kwargs["ids"]]
        else:
            matches = found.get(kwargs["index"], [])[: kwargs["limit"]]
            data = [{"id": arxiv_id} for arxiv_id in matches]
        return [Mock(data=Mock(return_value=item)) for item in data], None, None

    driver = Mock(spec=Driver)
    driver.execute_query.side_effect = execute_query
    return driver


def searches(driver: Mock) -> list[tuple[str, str]]:
    return [
        (call.kwargs["index"], call.kwargs["query"])
        for call in driver.execute_query.call_args_list
        if "index" in call.kwargs
    ]


def test_lucene_query_escapes_special_characters() -> None:
    assert lucene_query("Who works on XAI?") == "who works on xai\\?"
    assert (
        lucene_query('AND "C++" (2023): a/b') == 'and \\"c\\+\\+\\" \\(2023\\)\\: a\\/b'
    )
    assert lucene_query("  many   spaces ") == "many spaces"


def test_all_terms_requires_every_word() -> None:
    assert all_terms("Giovanni Apruzzese") == "+giovanni +apruzzese"
    assert all_terms("  ") == ""


def test_retrieve_returns_papers_with_their_graph_facts() -> None:
    driver = driver_returning(ROW)

    papers = retrieve(driver, QueryPlan(keywords="explainable AI medicine?"), limit=3)

    assert len(papers) == 1
    paper = papers[0]
    assert paper.arxiv_id == "2306.06029"
    assert [author.name for author in paper.authors] == [
        "Rodrigo Agerri",
        "Middle Author",
        "Last Author",
    ]
    assert paper.authors[0].institutions == ["University of the Basque Country"]
    assert paper.topics == ["Explainable Artificial Intelligence (XAI)"]
    assert paper.cites[0].arxiv_id == "2211.09317"
    first = driver.execute_query.call_args_list[0].kwargs
    assert first == {
        "index": FULLTEXT_INDEX,
        "query": "explainable ai medicine\\?",
        "limit": 3,
    }


def test_retrieve_enters_the_graph_at_authors_institutions_and_titles() -> None:
    other = {**ROW, "arxiv_id": "2211.09317", "authors": []}
    driver = driver_returning(
        ROW,
        other,
        ids={
            FULLTEXT_INDEX: ["2306.06029", "2211.09317"],
            AUTHOR_INDEX: ["2306.06029"],
            INSTITUTION_INDEX: ["2306.06029"],
        },
    )
    plan = QueryPlan(
        keywords="medicine",
        authors=["Rodrigo Agerri"],
        institutions=["University of the Basque Country"],
        titles=["HiTZ@Antidote"],
    )

    papers = retrieve(driver, plan)

    assert searches(driver) == [
        (FULLTEXT_INDEX, "+hitz@antidote"),
        (AUTHOR_INDEX, "+rodrigo +agerri"),
        (INSTITUTION_INDEX, "+university +of +the +basque +country"),
        (FULLTEXT_INDEX, "medicine"),
    ]
    # Entity matches come before keyword matches, and each paper only once.
    assert driver.execute_query.call_args_list[-1].kwargs["ids"] == [
        "2306.06029",
        "2211.09317",
    ]
    assert len(papers) == 2


def test_retrieve_keeps_at_most_max_papers() -> None:
    driver = driver_returning(
        ids={
            AUTHOR_INDEX: [f"2401.{n:05d}" for n in range(5)],
            FULLTEXT_INDEX: [f"2402.{n:05d}" for n in range(5)],
        }
    )

    retrieve(driver, QueryPlan(keywords="x", authors=["A B"]), limit=5)

    assert len(driver.execute_query.call_args_list[-1].kwargs["ids"]) == MAX_PAPERS


def test_retrieve_skips_the_database_for_an_empty_plan() -> None:
    driver = driver_returning()

    assert retrieve(driver, QueryPlan(keywords="   ")) == []
    driver.execute_query.assert_not_called()


def test_retrieve_returns_nothing_when_no_paper_matches() -> None:
    assert retrieve(driver_returning(), QueryPlan(keywords="quantum gastronomy")) == []


def test_query_plan_describe_lists_keywords_and_entities() -> None:
    plan = QueryPlan(keywords="xai", authors=["A B", "C D"], titles=["T"])

    assert plan.describe() == "xai | authors: A B; C D | titles: T"
