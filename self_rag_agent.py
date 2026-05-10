"""
self_rag_agent.py
=================
Main runner for the Self-RAG University Course Advisory Agent.

Usage
-----
# Interactive REPL:
    python self_rag_agent.py

# Single query:
    python self_rag_agent.py --query "What courses does the CS department offer?"

# Run all evaluation test cases:
    python self_rag_agent.py --evaluate

# Rebuild the vector store before running:
    python self_rag_agent.py --rebuild-index

Environment
-----------
Copy .env.example to .env and fill in your API keys before running.

Required keys:
    OPENAI_API_KEY   (or ANTHROPIC_API_KEY if using Anthropic)
    TAVILY_API_KEY   (for web search fallback)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging setup (MUST happen before importing project modules)
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("self_rag_agent")


# ---------------------------------------------------------------------------
# Validate required env vars early
# ---------------------------------------------------------------------------
def _check_env() -> None:
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        logger.error(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
        sys.exit(1)
    if provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        logger.error(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )
        sys.exit(1)
    if provider == "openrouter" and not os.getenv("OPENROUTER_API_KEY"):
        logger.error(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
        sys.exit(1)
    if not os.getenv("TAVILY_API_KEY"):
        logger.warning(
            "TAVILY_API_KEY not set. Web search fallback will return empty results."
        )


# ---------------------------------------------------------------------------
# Evaluation test cases
# ---------------------------------------------------------------------------
TEST_CASES = [
    {
        "id": 1,
        "name": "General query – no retrieval needed",
        "query": "Hello! What is your name and what can you help me with?",
        "expected_behavior": (
            "Query classified as 'general'. No retrieval triggered. "
            "Agent answers directly from its built-in knowledge."
        ),
    },
    {
        "id": 2,
        "name": "University query – retrieval with relevant documents",
        "query": "What are the core CS courses required in the Computer Science department and what are their credit hours?",
        "expected_behavior": (
            "Query classified as 'university'. KB retrieval triggered. "
            "At least one relevant document found. Answer generated from KB context."
        ),
    },
    {
        "id": 3,
        "name": "University query – web search fallback",
        "query": "What is the international accreditation status of XYZ National University according to global ranking agencies?",
        "expected_behavior": (
            "Query classified as 'university'. KB retrieval triggered. "
            "No relevant documents found (this info is not in PDFs). "
            "Web search fallback triggered. Answer from web results or disclaimer."
        ),
    },
    {
        "id": 4,
        "name": "Hallucination retry scenario",
        "query": "List all faculty members in the Electrical Engineering department with their PhD thesis titles.",
        "expected_behavior": (
            "Query classified as 'university'. KB retrieval triggered. "
            "Answer generated from limited context. Hallucination check may flag "
            "invented thesis titles. Retry loop engages up to 3 times."
        ),
    },
    {
        "id": 5,
        "name": "Creative / cross-department query",
        "query": "I want to pursue a double major in Computer Science and Business Administration. What courses overlap between the two programs, and what is the university's policy on double majors?",
        "expected_behavior": (
            "Query classified as 'university'. KB retrieval triggered. "
            "Both CS catalog and BBA catalog + academic policy docs may be relevant. "
            "Graded docs from multiple departments used in generation."
        ),
    },
]


# ---------------------------------------------------------------------------
# Core run function
# ---------------------------------------------------------------------------

def log_result_to_md(state: dict, elapsed: float, filename: str = "evaluation_results.md") -> None:
    """Append a structured log of a single query result to the markdown file."""
    path = Path(filename)
    
    # Create file with header if it doesn't exist
    if not path.exists():
        path.write_text("# Self-RAG Agent — Execution Logs\n\n", encoding="utf-8")
    
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"## Query: {state['query']}\n\n")
        f.write(f"**Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  \n")
        f.write(f"**Elapsed:** {elapsed:.2f}s | **Retries:** {state.get('retry_count', 0)}  \n")
        f.write(f"**Retrieval Needed:** `{state.get('retrieval_needed')}` | **Relevant Docs:** `{len(state.get('relevant_docs', []))}` | **Web Fallback:** `{len(state.get('web_results', [])) > 0}`\n\n")
        
        f.write("### 📋 Trace\n```text\n")
        for msg in state.get("trace", []):
            f.write(f"{msg}\n")
        f.write("```\n\n")
        
        f.write("### 💡 Final Answer\n")
        f.write(f"{state.get('answer', '*(no answer)*')}\n\n")
        f.write("---\n\n")


def run_query(query: str, verbose: bool = True) -> dict:
    """
    Run a single query through the Self-RAG pipeline and log it.
    """
    from graph import get_graph

    graph = get_graph()

    initial_state = {
        "query": query,
        "retrieval_needed": False,
        "retrieved_docs": [],
        "relevant_docs": [],
        "web_results": [],
        "answer": "",
        "retry_count": 0,
        "trace": [],
    }

    start = time.perf_counter()
    final_state = graph.invoke(initial_state)
    elapsed = time.perf_counter() - start

    if verbose:
        _print_result(final_state, elapsed)
    
    # Auto-log to markdown
    log_result_to_md(final_state, elapsed)

    return {**final_state, "_elapsed_seconds": round(elapsed, 2)}


def _print_result(state: dict, elapsed: float) -> None:
    sep = "─" * 70
    print(f"\n{sep}")
    print(f"  QUERY: {state['query']}")
    print(sep)
    print("\n📋 EXECUTION TRACE:")
    for msg in state.get("trace", []):
        print(f"   {msg}")
    print(f"\n💡 ANSWER:\n{textwrap.fill(state.get('answer', ''), width=70)}")
    print(f"\n⏱  Elapsed: {elapsed:.2f}s | Retries: {state.get('retry_count', 0)}")
    print(sep)


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation(output_file: str = "evaluation_results.md") -> None:
    """
    Run all test cases and write results to evaluation_results.md.
    """
    from graph import get_graph  # ensure graph is ready

    results = []
    for tc in TEST_CASES:
        print(f"\n{'='*70}")
        print(f"  TEST {tc['id']}: {tc['name']}")
        print(f"{'='*70}")

        result = run_query(tc["query"], verbose=True)
        results.append(
            {
                "test_case": tc,
                "result": result,
            }
        )

    _write_markdown_report(results, output_file)
    print(f"\n✅ Evaluation complete. Results saved to {output_file}")


def _write_markdown_report(results: list[dict], output_file: str) -> None:
    """Write a rich Markdown evaluation report."""
    lines = [
        "# Self-RAG Agent — Evaluation Results",
        "",
        f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"> University: **XYZ National University**  ",
        f"> Agent: Self-RAG with LangGraph  ",
        "",
        "---",
        "",
        "## Summary Table",
        "",
        "| # | Test Name | Retrieval | Relevant Docs | Web Fallback | Retries | Elapsed (s) |",
        "|---|-----------|-----------|---------------|--------------|---------|-------------|",
    ]

    for r in results:
        tc = r["test_case"]
        state = r["result"]
        retrieval = "✅" if state.get("retrieval_needed") else "⛔"
        n_relevant = len(state.get("relevant_docs", []))
        web = "✅" if state.get("web_results") else "⛔"
        retries = state.get("retry_count", 0)
        elapsed = state.get("_elapsed_seconds", "?")
        lines.append(
            f"| {tc['id']} | {tc['name']} | {retrieval} | {n_relevant} | {web} | {retries} | {elapsed} |"
        )

    lines += ["", "---", ""]

    for r in results:
        tc = r["test_case"]
        state = r["result"]

        lines += [
            f"## Test {tc['id']}: {tc['name']}",
            "",
            f"**Query:** `{tc['query']}`",
            "",
            f"**Expected Behavior:**",
            f"> {tc['expected_behavior']}",
            "",
            "### Routing Decisions",
            "",
            f"- Retrieval needed: `{state.get('retrieval_needed')}`",
            f"- Retrieved docs: `{len(state.get('retrieved_docs', []))}`",
            f"- Relevant docs: `{len(state.get('relevant_docs', []))}`",
            f"- Web results: `{len(state.get('web_results', []))}`",
            f"- Retry count: `{state.get('retry_count', 0)}`",
            f"- Elapsed: `{state.get('_elapsed_seconds', '?')}s`",
            "",
            "### Execution Trace",
            "",
            "```",
        ]
        for msg in state.get("trace", []):
            lines.append(msg)
        lines += [
            "```",
            "",
            "### Final Answer",
            "",
            state.get("answer", "*(no answer)*"),
            "",
            "---",
            "",
        ]

    output_path = Path(output_file)
    output_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Interactive REPL
# ---------------------------------------------------------------------------

def interactive_repl() -> None:
    """Simple interactive loop for manual testing."""
    print("\n🎓 XYZ National University — Course Advisory Agent (Self-RAG)")
    print("   Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        if not query:
            continue

        run_query(query, verbose=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    _check_env()

    parser = argparse.ArgumentParser(
        description="Self-RAG University Course Advisory Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            Examples:
              python self_rag_agent.py
              python self_rag_agent.py --query "What courses are in the CS department?"
              python self_rag_agent.py --evaluate
              python self_rag_agent.py --rebuild-index --evaluate
            """
        ),
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Run a single query and exit.",
    )
    parser.add_argument(
        "--evaluate", "-e",
        action="store_true",
        help="Run all 5 evaluation test cases and write evaluation_results.md.",
    )
    parser.add_argument(
        "--rebuild-index", "-r",
        action="store_true",
        help="Force rebuild the FAISS vector index before running.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="evaluation_results.md",
        help="Output file for evaluation results (default: evaluation_results.md).",
    )

    args = parser.parse_args()

    # Optionally rebuild the vector store
    if args.rebuild_index:
        from vectorstore import build_vectorstore
        logger.info("Rebuilding vector store …")
        build_vectorstore(force_rebuild=True)

    if args.query:
        run_query(args.query, verbose=True)
    elif args.evaluate:
        run_evaluation(output_file=args.output)
    else:
        interactive_repl()


if __name__ == "__main__":
    main()
