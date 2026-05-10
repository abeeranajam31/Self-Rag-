"""
tools.py
========
LangChain @tool definitions for the Self-RAG University Course Advisory Agent.

Tools
-----
search_university_kb  – semantic search over the FAISS vector store.
web_search_tool        – Tavily web search fallback.

Each tool uses Pydantic for input validation and has a thorough docstring
so the LLM can decide when to use it (ReAct-style) and so that humans
reading the code understand its role in the Self-RAG pipeline.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel, Field

load_dotenv()

logger = logging.getLogger("tools")

# ---------------------------------------------------------------------------
# Pydantic input schemas
# ---------------------------------------------------------------------------


class UniversityKBInput(BaseModel):
    """Input schema for the university knowledge-base search tool."""

    query: str = Field(
        ...,
        min_length=3,
        max_length=512,
        description=(
            "Natural-language question to search the university knowledge base. "
            "Should be specific enough to retrieve relevant course, policy, or "
            "faculty information."
        ),
    )
    k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of documents to retrieve.",
    )


class WebSearchInput(BaseModel):
    """Input schema for the Tavily web search fallback tool."""

    query: str = Field(
        ...,
        min_length=3,
        max_length=512,
        description=(
            "Search query to send to Tavily. Use when the university knowledge "
            "base does not contain relevant information."
        ),
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of web results to return.",
    )


# ---------------------------------------------------------------------------
# Lazy vector-store retriever (built on first call)
# ---------------------------------------------------------------------------

_retriever_cache: Any = None


def _get_retriever(k: int = 5) -> Any:
    global _retriever_cache
    if _retriever_cache is None:
        # Import here to avoid circular imports
        from vectorstore import get_retriever

        _retriever_cache = get_retriever(k=k)
    return _retriever_cache


# ---------------------------------------------------------------------------
# Tool: search_university_kb
# ---------------------------------------------------------------------------


@tool("search_university_kb", args_schema=UniversityKBInput)
def search_university_kb(query: str, k: int = 5) -> list[dict]:
    """
    Search the XYZ National University knowledge base using semantic similarity.

    **When to use:**
    Use this tool whenever the user's question relates to:
    - Specific courses (course codes, credits, prerequisites, descriptions)
    - Department offerings in CS, EE, or BBA
    - University academic policies (grading, attendance, graduation requirements)
    - Faculty members (name, department, contact, specialisation)

    **When NOT to use:**
    - Greetings or general conversation
    - Questions about external universities or topics outside XYZ National University

    **Returns:**
    A list of document dicts, each with:
      - ``content``: the chunk text
      - ``metadata``: department, doc_type, course_code, level, section
      - ``score``: cosine similarity score (higher = more relevant)
    """
    logger.info("[TOOL] search_university_kb called | query=%r | k=%d", query, k)

    try:
        retriever = _get_retriever(k=k)
        # Use similarity_search_with_relevance_scores for grading
        vs = retriever.vectorstore  # type: ignore[attr-defined]
        results = vs.similarity_search_with_relevance_scores(query, k=k)

        docs = []
        for doc, score in results:
            docs.append(
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": round(float(score), 4),
                }
            )
        logger.info(
            "[TOOL] search_university_kb returned %d docs (top score=%.4f).",
            len(docs),
            docs[0]["score"] if docs else 0.0,
        )
        return docs

    except Exception as exc:
        logger.error("[TOOL] search_university_kb error: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Tool: web_search_tool
# ---------------------------------------------------------------------------


@tool("web_search_tool", args_schema=WebSearchInput)
def web_search_tool(query: str, max_results: int = 5) -> list[dict]:
    """
    Perform a web search using Tavily to find information not in the university
    knowledge base.

    **When to use:**
    Use this tool ONLY as a fallback when:
    1. The query was classified as requiring university retrieval, AND
    2. All retrieved documents from the university knowledge base were graded
       as irrelevant, AND
    3. The web may contain useful supplementary information (e.g., accreditation
       details, general academic standards, computing curricula standards).

    **When NOT to use:**
    - As a first resort — always try the university knowledge base first.
    - For general chitchat.

    **Returns:**
    A list of result dicts, each with:
      - ``content``: the snippet / page content
      - ``url``: source URL
      - ``title``: page title
      - ``score``: Tavily relevance score
    """
    logger.info(
        "[TOOL] web_search_tool called | query=%r | max_results=%d",
        query,
        max_results,
    )

    tavily_api_key = os.getenv("TAVILY_API_KEY", "")
    if not tavily_api_key:
        logger.warning(
            "[TOOL] TAVILY_API_KEY not set – returning empty web results."
        )
        return []

    try:
        from tavily import TavilyClient  # type: ignore

        client = TavilyClient(api_key=tavily_api_key)
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
        )

        results = []
        for r in response.get("results", []):
            results.append(
                {
                    "content": r.get("content", ""),
                    "url": r.get("url", ""),
                    "title": r.get("title", ""),
                    "score": round(float(r.get("score", 0.0)), 4),
                }
            )

        logger.info(
            "[TOOL] web_search_tool returned %d results.", len(results)
        )
        return results

    except Exception as exc:
        logger.error("[TOOL] web_search_tool error: %s", exc)
        return []
