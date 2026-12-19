from unittest.mock import Mock

import httpx
from neo4j import Driver

from semantic_paper_search.graphrag.seed import (
    abstract_text,
    arxiv_id,
    fetch_works,
    graph_rows,
    load_graph,
    parse_work,
)

WORK = {
    "id": "https://openalex.org/W4361285006",
    "doi": "https://doi.org/10.1109/jas.2023.123123",
    "title": "Explainable, Domain-Adaptive, and Federated Artificial Intelligence in Medicine",
    "publication_year": 2023,
    "ids": {
        "openalex": "https://openalex.org/W4361285006",
        "arxiv": "https://arxiv.org/abs/2211.09317",
    },
    "authorships": [
        {
            "author_position": "first",
            "author": {
                "id": "https://openalex.org/A5024700033",
                "display_name": "Ahmad Chaddad",
                "orcid": "https://orcid.org/0000-0003-3402-9576",
            },
            "institutions": [
                {
                    "id": "https://openalex.org/I9736820",
                    "display_name": "École de Technologie Supérieure",
                    "ror": "https://ror.org/0020snb74",
                    "country_code": "CA",
                }
            ],
        }
    ],
    "topics": [
        {
            "id": "https://openalex.org/T12026",
            "display_name": "Explainable Artificial Intelligence (XAI)",
            "score": 0.99,
            "field": {"display_name": "Computer Science"},
        }
    ],
    "abstract_inverted_index": {"in": [1], "Trust": [0], "medicine": [2]},
    "cited_by_count": 144,
    "referenced_works": ["https://openalex.org/W1", "https://openalex.org/W2"],
}


def test_arxiv_id_handles_new_and_old_identifiers() -> None:
    assert arxiv_id("https://arxiv.org/abs/2211.09317") == "2211.09317"
    assert arxiv_id("http://arxiv.org/abs/cs/0112017") == "cs/0112017"
    assert arxiv_id("https://doi.org/10.1/x") is None
    assert arxiv_id(None) is None


def test_abstract_text_restores_word_order() -> None:
    assert abstract_text({"in": [1], "Trust": [0], "medicine": [2]}) == (
        "Trust in medicine"
    )
    assert abstract_text(None) == ""


def test_parse_work_keeps_graph_fields_with_short_ids() -> None:
    paper = parse_work(WORK)

    assert paper is not None
    assert paper["arxiv_id"] == "2211.09317"
    assert paper["openalex_id"] == "W4361285006"
    assert paper["doi"] == "10.1109/jas.2023.123123"
    assert paper["url"] == "https://arxiv.org/abs/2211.09317"
    assert paper["abstract"] == "Trust in medicine"
    assert paper["authors"][0]["id"] == "A5024700033"
    assert paper["authors"][0]["orcid"] == "0000-0003-3402-9576"
    assert paper["authors"][0]["institutions"][0]["ror"] == "0020snb74"
    assert paper["topics"][0] == {
        "id": "T12026",
        "name": "Explainable Artificial Intelligence (XAI)",
        "field": "Computer Science",
        "score": 0.99,
    }
    assert paper["references"] == ["W1", "W2"]


def test_parse_work_skips_papers_without_arxiv_id() -> None:
    assert parse_work({**WORK, "ids": {"openalex": WORK["id"]}}) is None


def test_graph_rows_flattens_one_row_per_relationship() -> None:
    rows = graph_rows([parse_work(WORK)])

    assert len(rows["publications"]) == 1
    assert "authors" not in rows["publications"][0]
    assert rows["authorships"][0]["arxiv_id"] == "2211.09317"
    assert rows["affiliations"][0]["author_id"] == "A5024700033"
    assert rows["affiliations"][0]["year"] == 2023
    assert rows["topics"][0]["arxiv_id"] == "2211.09317"
    assert rows["citations"] == [
        {"arxiv_id": "2211.09317", "cited": "W1"},
        {"arxiv_id": "2211.09317", "cited": "W2"},
    ]


def test_load_graph_runs_constraints_then_merges() -> None:
    driver = Mock(spec=Driver)

    counts = load_graph(driver, [parse_work(WORK)])

    statements = [call.args[0] for call in driver.execute_query.call_args_list]
    assert sum("CREATE CONSTRAINT" in s for s in statements) == 4
    assert sum("CREATE FULLTEXT INDEX" in s for s in statements) == 3
    assert all("CREATE (" not in s for s in statements)
    assert counts == {
        "publications": 1,
        "authorships": 1,
        "affiliations": 1,
        "topics": 1,
        "citations": 2,
    }


def test_fetch_works_asks_openalex_for_arxiv_papers() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"results": [WORK]})

    client = httpx.Client(transport=httpx.MockTransport(handler))

    works = fetch_works(client, "explainable ai", 30, "secret")

    assert works == [WORK]
    params = seen[0].url.params
    assert params["filter"] == "indexed_in:arxiv"
    assert params["per_page"] == "30"
    assert params["api_key"] == "secret"
