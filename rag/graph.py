"""
LangGraph RAG pipeline: retrieve → grade → generate | refuse.
"""
from __future__ import annotations

import json
from typing import Optional

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from typing_extensions import TypedDict

import config
from rag.retrieve import hybrid, dense
from rag.prompts import (
    GRADE_SYSTEM, GRADE_HUMAN,
    GENERATE_SYSTEM, GENERATE_HUMAN,
    REFUSE_TEMPLATE,
)


class RAGState(TypedDict, total=False):
    question: str
    mode: str
    chunks: list[dict]
    graded_chunks: list[dict]
    answer: str
    citations: list[dict]
    route: str


def _llm(temperature: float = 0) -> ChatOpenAI:
    return ChatOpenAI(
        model=config.CHAT_MODEL or "openai/gpt-4o-mini",
        api_key=config.OPENROUTER_API_KEY,
        base_url=config.OPENROUTER_BASE_URL,
        temperature=temperature,
    )


# --- nodes ---

def retrieve_node(state: RAGState) -> dict:
    q = state["question"]
    if state.get("mode") == "dense":
        chunks = dense(q)
    else:
        chunks = hybrid(q)
    return {"chunks": chunks}


def grade_node(state: RAGState) -> dict:
    q = state["question"]
    chunks = state["chunks"]

    formatted = "\n\n".join(
        f"[{i + 1}] {c['text'][:600]}" for i, c in enumerate(chunks)
    )
    prompt = GRADE_HUMAN.format(question=q, chunks=formatted)
    response = _llm().invoke([
        {"role": "system", "content": GRADE_SYSTEM},
        {"role": "user", "content": prompt},
    ])

    try:
        grades = json.loads(response.content)
        relevant_set = {g["index"] - 1 for g in grades if g.get("relevant")}
    except (json.JSONDecodeError, KeyError, TypeError):
        relevant_set = set(range(len(chunks)))  # keep all on parse failure

    graded = [chunks[i] for i in sorted(relevant_set) if i < len(chunks)]
    return {"graded_chunks": graded, "route": "generate" if graded else "refuse"}


def generate_node(state: RAGState) -> dict:
    q = state["question"]
    chunks = state["graded_chunks"]

    formatted = "\n\n".join(
        f"[{i + 1}] (source: {c['title']} — {c['section']})\n{c['text'][:800]}"
        for i, c in enumerate(chunks)
    )
    citations = [
        {"index": i + 1, "url": c["url"], "title": c["title"], "section": c["section"]}
        for i, c in enumerate(chunks)
    ]

    prompt = GENERATE_HUMAN.format(question=q, chunks=formatted)
    response = _llm(temperature=0).invoke([
        {"role": "system", "content": GENERATE_SYSTEM},
        {"role": "user", "content": prompt},
    ])

    sources = "\n\nSources:\n" + "\n".join(
        f"[{c['index']}] {c['title']}{' — ' + c['section'] if c['section'] else ''}\n    {c['url']}"
        for c in citations
    )
    return {"answer": response.content + sources, "citations": citations}


def refuse_node(state: RAGState) -> dict:
    chunks = state.get("chunks", [])
    seen, titles = set(), []
    for c in chunks:
        if c["title"] not in seen:
            seen.add(c["title"])
            titles.append(c["title"])
        if len(titles) == 2:
            break
    while len(titles) < 2:
        titles.append("(no page found)")
    answer = REFUSE_TEMPLATE.format(title1=titles[0], title2=titles[1])
    return {"answer": answer, "citations": []}


def _router(state: RAGState) -> str:
    return state.get("route", "refuse")


# --- build ---

def build_graph():
    builder = StateGraph(RAGState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("generate", generate_node)
    builder.add_node("refuse", refuse_node)

    builder.set_entry_point("retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade", _router, {"generate": "generate", "refuse": "refuse"}
    )
    builder.add_edge("generate", END)
    builder.add_edge("refuse", END)

    return builder.compile()


graph = build_graph()
