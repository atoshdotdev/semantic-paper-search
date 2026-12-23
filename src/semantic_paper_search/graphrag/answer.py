"""Answer a question from the knowledge graph: GraphRAG from end to end.

1. The LLM turns the question (Macedonian or English) into a search plan:
   English keywords plus the authors, institutions and titles it names.
2. The retriever finds papers for that plan and their facts in the graph.
3. The LLM answers from those facts only, citing each one by its number.
"""

import re

import httpx
from neo4j import Driver
from pydantic import BaseModel

from semantic_paper_search.graphrag.config import GraphRAGSettings
from semantic_paper_search.graphrag.llm import LLMError, chat_json
from semantic_paper_search.graphrag.retriever import (
    CitedPaper,
    PaperFacts,
    QueryPlan,
    retrieve,
)
from semantic_paper_search.graphrag.schemas import (
    AskResponse,
    AuthorRef,
    PublicationRef,
)

ABSTRACT_CHARS = 1200
MAX_AUTHORS = 3
CYRILLIC = re.compile(r"[\u0400-\u04ff]")
CITATION = re.compile(r"\[(\d+)\]")
# At most this many papers per "Cites" or "Cited by" line.
MAX_LINKS = 12
# A title quoted in the question: „…“ in Macedonian, "…" or “…” in English.
QUOTED = re.compile(r'[„“"]([^„“”"]{8,})[“”"]')

SEARCH_SYSTEM = """\
You turn a question about scientific papers into a search plan.
The question may be in Macedonian or in English.
Fields:
- keywords: English search keywords for the subject of the question.
- authors: names of people that the question mentions.
- institutions: universities, institutes or companies that the question mentions.
- titles: paper titles that the question quotes.
- follow_citations: true when the question asks which papers cite, are cited
  by, build on, or share references with a paper or an author; otherwise false.
Rules:
1. Keep every subject term from the question in keywords, including adjectives
   such as explainable, federated, or deep. They narrow the search.
2. Leave out question words and generic words such as who, which, works,
   researchers, scientists, papers, studies, authors, cite, cited, collection.
3. Translate Macedonian subject terms to English. Keep acronyms such as AI or XAI.
4. Copy names and titles exactly as the question writes them. Never translate
   them, and never put them in keywords.
5. Leave a list empty when the question names nothing of that kind.
Example question: Кои истражувачи работат на објаснива вештачка интелигенција
во медицината?
Example plan: {"keywords": "explainable artificial intelligence medicine",
"authors": [], "institutions": [], "titles": [], "follow_citations": false}
Example question: Which papers did Jane Doe from Example University write?
Example plan: {"keywords": "", "authors": ["Jane Doe"],
"institutions": ["Example University"], "titles": [], "follow_citations": false}
Example question: Кои трудови го цитираат трудот „Graphs for Everyone“?
Example plan: {"keywords": "", "authors": [], "institutions": [],
"titles": ["Graphs for Everyone"], "follow_citations": true}"""

ANSWER_SYSTEM = """\
You answer questions about scientific papers using only the numbered sources
given to you.
Rules:
1. Use only facts that appear in the sources. Never add names, institutions,
   numbers, or papers from your own memory.
2. Use only the sources that are relevant to the question. Ignore the others.
3. Write one sentence per relevant paper and cite it right after that sentence,
   like [1]. Do not put all citations together at the end.
4. Name at most three authors per paper, then write "et al." (in Macedonian,
   "и др.").
5. Keep the names of people and institutions and the titles of papers exactly
   as they are written in the sources. Never translate or transliterate them.
6. If the sources do not answer the question, set sufficient_data to false and
   say briefly what is missing.
7. Write the answer in the same language as the question.
8. Keep the answer short: at most six sentences. A list of papers may go in one
   sentence, each paper followed by its own citation.
9. "Cites" lists the papers that this paper cites; "Cited by" lists the papers
   that cite this paper. A number there, like [2], means that paper is also a
   source: cite that number whenever you name that paper."""


NO_PAPERS = {
    "mk": "Нема доволно податоци: во графот не најдов трудови за ова прашање.",
    "en": "Not enough data: I found no papers in the graph for this question.",
}


class LLMAnswer(BaseModel):
    answer: str
    sufficient_data: bool


def language(text: str) -> str:
    return "mk" if CYRILLIC.search(text) else "en"


def plan_query(
    client: httpx.Client, settings: GraphRAGSettings, question: str
) -> QueryPlan:
    """A search plan from the LLM; the question itself as keywords if it fails.

    Titles in quotation marks are also taken from the question by code, so a
    quoted title is searched even if the LLM leaves it out.
    """
    try:
        plan = chat_json(client, settings, SEARCH_SYSTEM, question, QueryPlan)
    except LLMError:
        plan = QueryPlan(keywords=question)
    plan.keywords = " ".join(plan.keywords.split())
    plan.titles = list(dict.fromkeys([*plan.titles, *QUOTED.findall(question)]))
    if not (plan.keywords or plan.authors or plan.institutions or plan.titles):
        plan.keywords = question
    return plan


def shorten(text: str, limit: int = ABSTRACT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " …"


def links(papers: list[CitedPaper], numbers: dict[str, int]) -> str:
    """Linked papers by title, with their source number when they are a source."""
    names = [
        f"[{numbers[paper.arxiv_id]}] {paper.title}"
        if paper.arxiv_id in numbers
        else paper.title
        for paper in papers[:MAX_LINKS]
    ]
    if len(papers) > MAX_LINKS:
        names.append(f"and {len(papers) - MAX_LINKS} more")
    return "; ".join(names)


def build_context(papers: list[PaperFacts]) -> str:
    """Number each paper and write its graph facts as plain text for the LLM."""
    numbers = {paper.arxiv_id: n for n, paper in enumerate(papers, start=1)}
    blocks = []
    for number, paper in enumerate(papers, start=1):
        authors = "; ".join(
            f"{author.name} ({', '.join(author.institutions)})"
            if author.institutions
            else author.name
            for author in paper.authors[:MAX_AUTHORS]
        )
        if len(paper.authors) > MAX_AUTHORS:
            authors += f"; and {len(paper.authors) - MAX_AUTHORS} more"
        year = paper.year or "year unknown"
        lines = [
            f"[{number}] {paper.title} ({year}), arXiv:{paper.arxiv_id}",
            f"Authors: {authors or 'unknown'}",
            f"Topics: {', '.join(paper.topics) or 'none'}",
        ]
        if paper.cites:
            lines.append(f"Cites: {links(paper.cites, numbers)}")
        if paper.cited_by:
            lines.append(f"Cited by: {links(paper.cited_by, numbers)}")
        if paper.abstract:
            lines.append(f"Abstract: {shorten(paper.abstract)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def cited_numbers(reply: LLMAnswer, count: int) -> list[int]:
    """Sources cited in the answer text as [n], in order, without duplicates.

    Only a citation in the text counts: a source the answer never cites does not
    support any claim, even if the model says it used it.
    """
    numbers = {int(n) for n in CITATION.findall(reply.answer)}
    return sorted(number for number in numbers if 1 <= number <= count)


def graph_paths(numbered: list[tuple[int, PaperFacts]]) -> list[str]:
    """The graph relationships behind the cited papers, as readable lines."""
    cited_ids = {paper.arxiv_id for _, paper in numbered}
    paths = []
    for _, paper in numbered:
        for author in paper.authors:
            paths.append(f"({author.name})-[:AUTHORED]->({paper.arxiv_id})")
            for institution in author.institutions:
                paths.append(f"({author.name})-[:AFFILIATED_WITH]->({institution})")
        for topic in paper.topics:
            paths.append(f"({paper.arxiv_id})-[:HAS_TOPIC]->({topic})")
        for cited in paper.cites:
            if cited.arxiv_id in cited_ids:
                paths.append(f"({paper.arxiv_id})-[:CITES]->({cited.arxiv_id})")
    return list(dict.fromkeys(paths))


def answer_question(
    driver: Driver,
    client: httpx.Client,
    settings: GraphRAGSettings,
    question: str,
    limit: int = 5,
) -> AskResponse:
    plan = plan_query(client, settings, question)
    terms = plan.describe()
    papers = retrieve(driver, plan, limit=limit)
    if not papers:
        return AskResponse(
            answer=NO_PAPERS[language(question)],
            sufficient_data=False,
            search_terms=terms,
        )

    user = f"Sources:\n\n{build_context(papers)}\n\nQuestion: {question}"
    reply = chat_json(client, settings, ANSWER_SYSTEM, user, LLMAnswer)

    numbered = [(n, papers[n - 1]) for n in cited_numbers(reply, len(papers))]
    authors = {
        author.id: AuthorRef(id=author.id, name=author.name)
        for _, paper in numbered
        for author in paper.authors
    }
    return AskResponse(
        answer=reply.answer,
        sufficient_data=reply.sufficient_data and bool(numbered),
        search_terms=terms,
        publications=[
            PublicationRef(
                number=number,
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                year=paper.year,
                url=paper.url,
            )
            for number, paper in numbered
        ],
        authors=list(authors.values()),
        graph_paths=graph_paths(numbered),
    )
