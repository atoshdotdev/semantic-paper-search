"""Answer a question from the knowledge graph: GraphRAG from end to end.

1. The LLM turns the question (Macedonian or English) into English keywords.
2. The retriever finds papers for those keywords and their facts in the graph.
3. The LLM answers from those facts only, citing each one by its number.
"""

import re

import httpx
from neo4j import Driver
from pydantic import BaseModel

from semantic_paper_search.graphrag.config import GraphRAGSettings
from semantic_paper_search.graphrag.llm import LLMError, chat_json
from semantic_paper_search.graphrag.retriever import PaperFacts, retrieve
from semantic_paper_search.graphrag.schemas import (
    AskResponse,
    AuthorRef,
    PublicationRef,
)

ABSTRACT_CHARS = 1200
MAX_AUTHORS = 3
CYRILLIC = re.compile(r"[\u0400-\u04ff]")
CITATION = re.compile(r"\[(\d+)\]")

SEARCH_SYSTEM = """\
You turn a question about scientific papers into English search keywords.
The question may be in Macedonian or in English.
Rules:
1. Keep every subject term from the question, including adjectives such as
   explainable, federated, or deep. They narrow the search.
2. Leave out question words and generic words such as who, which, works,
   researchers, scientists, papers, studies.
3. Translate Macedonian terms to English. Keep acronyms such as AI or XAI.
Example question: Кои истражувачи работат на објаснива вештачка интелигенција
во медицината?
Example keywords: explainable artificial intelligence medicine"""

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
8. Keep the answer short: at most six sentences."""


NO_PAPERS = {
    "mk": "Нема доволно податоци: во графот не најдов трудови за ова прашање.",
    "en": "Not enough data: I found no papers in the graph for this question.",
}


class SearchTerms(BaseModel):
    keywords: str


class LLMAnswer(BaseModel):
    answer: str
    sufficient_data: bool


def language(text: str) -> str:
    return "mk" if CYRILLIC.search(text) else "en"


def search_terms(
    client: httpx.Client, settings: GraphRAGSettings, question: str
) -> str:
    """English keywords for the retriever; the question itself if the LLM fails."""
    try:
        terms = chat_json(client, settings, SEARCH_SYSTEM, question, SearchTerms)
    except LLMError:
        return question
    return " ".join(terms.keywords.split()) or question


def shorten(text: str, limit: int = ABSTRACT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " …"


def build_context(papers: list[PaperFacts]) -> str:
    """Number each paper and write its graph facts as plain text for the LLM."""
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
            lines.append("Cites: " + "; ".join(cited.title for cited in paper.cites))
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
    terms = search_terms(client, settings, question)
    papers = retrieve(driver, terms, limit=limit)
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
