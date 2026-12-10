from unittest.mock import Mock

from neo4j import Driver

from semantic_paper_search.graphrag.retriever import (
    FULLTEXT_INDEX,
    lucene_query,
    retrieve,
)

ROW = {
    "arxiv_id": "2306.06029",
    "title": "HiTZ@Antidote: Argumentation-driven Explainable AI for Digital Medicine",
    "year": 2023,
    "url": "https://arxiv.org/abs/2306.06029",
    "abstract": "Explanations for clinical decisions.",
    "score": 3.62,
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


def driver_returning(*rows: dict) -> Mock:
    driver = Mock(spec=Driver)
    records = [Mock(data=Mock(return_value=row)) for row in rows]
    driver.execute_query.return_value = (records, None, None)
    return driver


def test_lucene_query_escapes_special_characters() -> None:
    assert lucene_query("Who works on XAI?") == "who works on xai\\?"
    assert (
        lucene_query('AND "C++" (2023): a/b') == 'and \\"c\\+\\+\\" \\(2023\\)\\: a\\/b'
    )
    assert lucene_query("  many   spaces ") == "many spaces"


def test_retrieve_returns_papers_with_their_graph_facts() -> None:
    driver = driver_returning(ROW)

    papers = retrieve(driver, "explainable AI medicine?", limit=3)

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
    kwargs = driver.execute_query.call_args.kwargs
    assert kwargs == {
        "index": FULLTEXT_INDEX,
        "query": "explainable ai medicine\\?",
        "limit": 3,
    }


def test_retrieve_skips_the_database_for_empty_questions() -> None:
    driver = driver_returning()

    assert retrieve(driver, "   ") == []
    driver.execute_query.assert_not_called()


def test_retrieve_returns_nothing_when_no_paper_matches() -> None:
    assert retrieve(driver_returning(), "quantum gastronomy") == []
