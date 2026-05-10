"""
graph.py
========
LangGraph StateGraph implementation for the Self-RAG University Course
Advisory Agent at XYZ National University.

Self-RAG Nodes
--------------
1. decide_retrieval     – classify query as "general" or "university"
2. retrieve_documents   – semantic search via FAISS
3. grade_relevance      – LLM-based per-document relevance grading
4. web_search           – Tavily fallback
5. generate_answer      – grounded answer generation
6. hallucination_check  – verify claims against context

Conditional Edges
-----------------
ENTRY → decide_retrieval
decide_retrieval → generate_answer (general) | retrieve_documents (university)
retrieve_documents → grade_relevance
grade_relevance → generate_answer (relevant docs) | web_search (no relevant docs)
web_search → generate_answer
generate_answer → hallucination_check
hallucination_check → END (grounded) | generate_answer (retry) | END + disclaimer (max retries)
"""

from __future__ import annotations

import logging
import os
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

load_dotenv()

logger = logging.getLogger("graph")

MAX_RETRIES = 3
RELEVANCE_THRESHOLD = 0.15   # Lowered to ensure short, dense faculty directory chunks (scoring ~0.18) are captured

# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------


class SelfRAGState(TypedDict):
    query: str
    retrieval_needed: bool
    retrieved_docs: list
    relevant_docs: list
    web_results: list
    answer: str
    retry_count: int
    trace: list       # execution trace messages (for logging / display)


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------


def _get_llm() -> Any:
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=0)  # type: ignore[call-arg]
    elif provider == "openrouter":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            openai_api_key=os.getenv("OPENROUTER_API_KEY"),
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0,
            default_headers={
                "HTTP-Referer": "https://github.com/google/antigravity", # Optional
                "X-Title": "Self-RAG University Advisor",
            }
        )
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


def _llm() -> Any:
    """Cached LLM singleton."""
    if not hasattr(_llm, "_instance"):
        _llm._instance = _get_llm()  # type: ignore[attr-defined]
    return _llm._instance  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Trace helper
# ---------------------------------------------------------------------------


def _trace(state: SelfRAGState, msg: str) -> list:
    """Append a trace message and log it."""
    logger.info("[TRACE] %s", msg)
    return state.get("trace", []) + [msg]


# ===========================================================================
# Node implementations
# ===========================================================================


# ---------------------------------------------------------------------------
# Node 1 – decide_retrieval
# ---------------------------------------------------------------------------

_CLASSIFY_SYSTEM = """You are a query classifier for a university advisory chatbot.

Classify the user's question into exactly one of two categories:

- "general"    : greetings, casual conversation, definitions of common terms,
                 questions that do NOT require looking up university-specific
                 data (courses, faculty, policies).
- "university" : anything that requires looking up XYZ National University's
                 specific courses, programs, policies, faculty, or regulations.

Reply with ONLY the single word: general  OR  university.
No explanation, no punctuation, no extra words.
"""


def decide_retrieval(state: SelfRAGState) -> SelfRAGState:
    """
    Classify the query and set ``retrieval_needed``.

    Routing:
        "general"    → generate_answer (skip retrieval)
        "university" → retrieve_documents
    """
    query = state["query"]
    trace = _trace(state, f"[decide_retrieval] Classifying query: {query!r}")

    llm = _llm()
    response = llm.invoke(
        [
            SystemMessage(content=_CLASSIFY_SYSTEM),
            HumanMessage(content=query),
        ]
    )
    classification = response.content.strip().lower()

    # Normalise in case LLM adds punctuation
    if "university" in classification:
        classification = "university"
    else:
        classification = "general"

    retrieval_needed = classification == "university"
    trace = _trace(
        {**state, "trace": trace},
        f"[decide_retrieval] Decision → retrieval_needed={retrieval_needed} "
        f"(classification={classification!r})",
    )

    return {
        **state,
        "retrieval_needed": retrieval_needed,
        "retrieved_docs": [],
        "relevant_docs": [],
        "web_results": [],
        "retry_count": state.get("retry_count", 0),
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Node 2 – retrieve_documents
# ---------------------------------------------------------------------------


def retrieve_documents(state: SelfRAGState) -> SelfRAGState:
    """
    Query the FAISS knowledge base and populate ``retrieved_docs``.
    """
    from tools import search_university_kb

    query = state["query"]
    trace = _trace(state, f"[retrieve_documents] Querying KB for: {query!r}")

    docs = search_university_kb.invoke({"query": query, "k": 15})

    trace = _trace(
        {**state, "trace": trace},
        f"[retrieve_documents] Retrieved {len(docs)} documents from KB.",
    )

    return {**state, "retrieved_docs": docs, "trace": trace}


# ---------------------------------------------------------------------------
# Node 3 – grade_relevance
# ---------------------------------------------------------------------------

_GRADE_SYSTEM = """You are a relevance grader for a university advisory system.

Given a user question and a document excerpt, decide if the document is
RELEVANT to answering the question.

Relevance criteria:
1. The document contains direct or indirect information that helps answer the query.
2. Even if the document is only partially relevant, mark it as 'relevant' so the generator has context.
3. If the document is completely unrelated (e.g., asking about courses and the doc is about fees), mark it as 'irrelevant'.

Respond with ONLY one word: relevant OR irrelevant.
"""


def grade_relevance(state: SelfRAGState) -> SelfRAGState:
    """
    Grade each retrieved document individually.

    Documents with similarity score below RELEVANCE_THRESHOLD are immediately
    discarded without calling the LLM (saves tokens).
    For the remaining docs, the LLM decides relevance based on content.
    """
    query = state["query"]
    retrieved_docs = state.get("retrieved_docs", [])
    trace = _trace(
        state,
        f"[grade_relevance] Grading {len(retrieved_docs)} retrieved documents …",
    )

    llm = _llm()
    relevant: list[dict] = []

    for i, doc in enumerate(retrieved_docs):
        score = doc.get("score", 0.0)
        content_preview = doc["content"][:120].replace("\n", " ")

        # Fast-path: low similarity score → skip LLM call
        if score < RELEVANCE_THRESHOLD:
            trace = _trace(
                {**state, "trace": trace},
                f"[grade_relevance]   Doc {i+1}: score={score:.4f} < threshold "
                f"→ IRRELEVANT (fast-path). Preview: {content_preview!r}",
            )
            continue

        # LLM-based grading
        prompt = (
            f"User question: {query}\n\n"
            f"Document excerpt:\n{doc['content'][:800]}"
        )
        response = llm.invoke(
            [
                SystemMessage(content=_GRADE_SYSTEM),
                HumanMessage(content=prompt),
            ]
        )
        verdict = response.content.strip().lower()

        if "relevant" in verdict and "irrelevant" not in verdict:
            relevant.append(doc)
            trace = _trace(
                {**state, "trace": trace},
                f"[grade_relevance]   Doc {i+1}: score={score:.4f} → RELEVANT. "
                f"Preview: {content_preview!r}",
            )
        else:
            trace = _trace(
                {**state, "trace": trace},
                f"[grade_relevance]   Doc {i+1}: score={score:.4f} → IRRELEVANT. "
                f"Preview: {content_preview!r}",
            )

    trace = _trace(
        {**state, "trace": trace},
        f"[grade_relevance] {len(relevant)}/{len(retrieved_docs)} docs passed grading.",
    )

    return {**state, "relevant_docs": relevant, "trace": trace}


# ---------------------------------------------------------------------------
# Node 4 – web_search
# ---------------------------------------------------------------------------


def web_search(state: SelfRAGState) -> SelfRAGState:
    """
    Fallback: query Tavily when no relevant KB documents were found.
    """
    from tools import web_search_tool

    query = state["query"]
    trace = _trace(
        state,
        "[web_search] No relevant KB docs → triggering web search fallback.",
    )

    results = web_search_tool.invoke({"query": query, "max_results": 5})

    trace = _trace(
        {**state, "trace": trace},
        f"[web_search] Web search returned {len(results)} results.",
    )

    return {**state, "web_results": results, "trace": trace}


# ---------------------------------------------------------------------------
# Node 5 – generate_answer
# ---------------------------------------------------------------------------

_GENERATE_SYSTEM = """You are a helpful course advisory assistant for XYZ National University.

CRITICAL INSTRUCTION:
- You must ONLY provide information for XYZ National University. 
- If you are using 'Web Search Results', ensure they actually refer to XYZ National University. If they refer to other universities (like Purdue or Georgia Tech), DISCARD them and say you don't have the info for XYZ.
- Cite your sources clearly: e.g., [Doc 1 | CS Catalog] or [Web 2 | Source Name].
- If the context is insufficient, say: "I don't have enough information for XYZ National University in my sources."
"""


def _build_context(state: SelfRAGState) -> str:
    """Combine relevant docs and/or web results into a context string."""
    parts = []

    relevant_docs = state.get("relevant_docs", [])
    if relevant_docs:
        parts.append("=== University Knowledge Base ===")
        for i, doc in enumerate(relevant_docs, 1):
            meta = doc.get("metadata", {})
            dept = meta.get("department", "Unknown")
            sec = meta.get("section", "")
            course = meta.get("course_code", "")
            label = f"[Doc {i} | {dept} | {sec}" + (f" | {course}" if course else "") + "]"
            parts.append(f"{label}\n{doc['content'][:1200]}")

    web_results = state.get("web_results", [])
    if web_results:
        parts.append("\n=== Web Search Results (Fallback) ===")
        for i, r in enumerate(web_results, 1):
            parts.append(f"[Web {i} | {r.get('title', '')} | {r.get('url', '')}]\n{r.get('content', '')[:600]}")

    if not parts:
        return "No context available."

    return "\n\n".join(parts)


def generate_answer(state: SelfRAGState) -> SelfRAGState:
    """
    Generate a grounded answer using relevant docs and/or web results.
    """
    query = state["query"]
    retry_count = state.get("retry_count", 0)
    trace = _trace(
        state,
        f"[generate_answer] Generating answer (attempt {retry_count + 1}/{MAX_RETRIES}) …",
    )

    context = _build_context(state)
    llm = _llm()

    prompt = f"Context:\n{context}\n\nUser Question: {query}"
    response = llm.invoke(
        [
            SystemMessage(content=_GENERATE_SYSTEM),
            HumanMessage(content=prompt),
        ]
    )
    answer = response.content.strip()

    trace = _trace(
        {**state, "trace": trace},
        f"[generate_answer] Answer generated ({len(answer)} chars).",
    )

    return {**state, "answer": answer, "trace": trace}


# ---------------------------------------------------------------------------
# Node 6 – hallucination_check
# ---------------------------------------------------------------------------

_HALLUCINATION_SYSTEM = """You are a helpful and objective fact-checker.

Your goal is to determine if the "Generated Answer" is supported by the "Context".

Criteria for 'grounded':
1. The main facts in the answer (course codes, names, policies) are mentioned in or can be reasonably inferred from the context.
2. Minor differences in wording or the use of citations (like [Doc 1]) are acceptable.
3. If the answer says "I don't have enough information," that is also 'grounded'.

Criteria for 'hallucinated':
1. The answer invents specific data (like a fee amount) that is nowhere in the context.
2. The answer directly contradicts the context.

Reply with ONLY: grounded OR hallucinated.
"""


def hallucination_check(state: SelfRAGState) -> SelfRAGState:
    """
    Verify that the generated answer is grounded in the provided context.
    If not, increment ``retry_count`` so the conditional edge can re-route
    to generate_answer (up to MAX_RETRIES times).
    """
    answer = state.get("answer", "")
    retry_count = state.get("retry_count", 0)
    trace = _trace(
        state,
        f"[hallucination_check] Verifying answer (retry_count={retry_count}) …",
    )

    if not answer:
        trace = _trace(
            {**state, "trace": trace},
            "[hallucination_check] Empty answer – marking as hallucinated.",
        )
        return {
            **state,
            "retry_count": retry_count + 1,
            "trace": trace,
        }

    # If it's a general query (no retrieval), skip hallucination check
    # since there's no context to ground it against.
    if not state.get("retrieval_needed", True):
        trace = _trace(
            {**state, "trace": trace},
            "[hallucination_check] ✅ Answer is GROUNDED (general query) – routing to END.",
        )
        return {**state, "trace": trace}

    context = _build_context(state)
    llm = _llm()

    prompt = (
        f"Context:\n{context[:3000]}\n\n"
        f"Generated Answer:\n{answer}"
    )
    response = llm.invoke(
        [
            SystemMessage(content=_HALLUCINATION_SYSTEM),
            HumanMessage(content=prompt),
        ]
    )
    verdict = response.content.strip().lower()

    if "grounded" in verdict:
        trace = _trace(
            {**state, "trace": trace},
            "[hallucination_check] ✅ Answer is GROUNDED – routing to END.",
        )
        return {**state, "trace": trace}
    else:
        new_retry = retry_count + 1
        trace = _trace(
            {**state, "trace": trace},
            f"[hallucination_check] ⚠️  Answer is HALLUCINATED "
            f"(retry {new_retry}/{MAX_RETRIES}).",
        )
        if new_retry >= MAX_RETRIES:
            disclaimer = (
                "I could not verify this information from trusted sources. "
                "Please consult the university directly for accurate details."
            )
            trace = _trace(
                {**state, "trace": trace},
                "[hallucination_check] ❌ Max retries reached – returning disclaimer.",
            )
            return {
                **state,
                "answer": disclaimer,
                "retry_count": new_retry,
                "trace": trace,
            }
        return {
            **state,
            "retry_count": new_retry,
            "trace": trace,
        }


# ===========================================================================
# Conditional edge routing functions
# ===========================================================================


def route_after_decide(state: SelfRAGState) -> Literal["retrieve_documents", "generate_answer"]:
    if state.get("retrieval_needed", False):
        return "retrieve_documents"
    return "generate_answer"


def route_after_grading(state: SelfRAGState) -> Literal["generate_answer", "web_search"]:
    if state.get("relevant_docs"):
        return "generate_answer"
    return "web_search"


def route_after_hallucination(state: SelfRAGState) -> Literal["generate_answer", "__end__"]:
    retry_count = state.get("retry_count", 0)
    answer = state.get("answer", "")

    # If max retries reached (disclaimer already set) → END
    if retry_count >= MAX_RETRIES:
        return "__end__"

    # Detect if hallucination_check bumped the retry count without changing answer
    # → the answer needs to be regenerated
    # We store the "pre-check" retry count in the node result;
    # if retry_count was incremented it means hallucination was detected.
    # Heuristic: grounded answers don't change retry_count.
    # We check by comparing retry_count to the value from before the check.
    # Since we don't have direct access to the pre-check value here,
    # we use a simple rule: if the answer contains the disclaimer, end.
    if "could not verify" in answer:
        return "__end__"

    # If retry_count > 0 and we haven't hit max, regenerate
    if retry_count > 0:
        return "generate_answer"

    return "__end__"


# ===========================================================================
# Graph construction
# ===========================================================================


def build_graph() -> Any:
    """
    Construct and compile the Self-RAG LangGraph StateGraph.

    Returns
    -------
    CompiledGraph – ready to invoke with a SelfRAGState dict.
    """
    builder = StateGraph(SelfRAGState)

    # Add nodes
    builder.add_node("decide_retrieval", decide_retrieval)
    builder.add_node("retrieve_documents", retrieve_documents)
    builder.add_node("grade_relevance", grade_relevance)
    builder.add_node("web_search", web_search)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("hallucination_check", hallucination_check)

    # Entry point
    builder.set_entry_point("decide_retrieval")

    # Conditional: after classify
    builder.add_conditional_edges(
        "decide_retrieval",
        route_after_decide,
        {
            "retrieve_documents": "retrieve_documents",
            "generate_answer": "generate_answer",
        },
    )

    # Fixed: retrieve → grade
    builder.add_edge("retrieve_documents", "grade_relevance")

    # Conditional: after grading
    builder.add_conditional_edges(
        "grade_relevance",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "web_search": "web_search",
        },
    )

    # Fixed: web_search → generate
    builder.add_edge("web_search", "generate_answer")

    # Fixed: generate → hallucination check
    builder.add_edge("generate_answer", "hallucination_check")

    # Conditional: after hallucination check
    builder.add_conditional_edges(
        "hallucination_check",
        route_after_hallucination,
        {
            "generate_answer": "generate_answer",
            "__end__": END,
        },
    )

    graph = builder.compile()
    logger.info("[graph] Self-RAG graph compiled successfully.")
    return graph


# Singleton compiled graph
_graph_cache: Any = None


def get_graph() -> Any:
    global _graph_cache
    if _graph_cache is None:
        _graph_cache = build_graph()
    return _graph_cache
