"""
vectorstore.py
==============
PDF ingestion and FAISS vector-store builder for the Self-RAG University
Course Advisory Agent.

Key design decisions
--------------------
* Structure-aware chunking: one chunk per course, policy section, or faculty
  member — never splitting mid-rule or mid-course.
* Rich metadata per chunk: department, doc_type, course_code, level, section.
* Embeddings: OpenAI text-embedding-3-small (cheap, accurate).
* Index: FAISS with cosine similarity (IndexFlatIP after L2-normalising).
* The index is persisted to disk so the build step runs only once.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger("vectorstore")

# ---------------------------------------------------------------------------
# Constants / env
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", "./Data_share"))
VECTORSTORE_PATH = Path(os.getenv("VECTORSTORE_PATH", "./vectorstore_index"))
EMBEDDING_MODEL = "text-embedding-3-small"

# Map PDF stem → metadata defaults
PDF_META: dict[str, dict[str, str]] = {
    "CS_Department_Catalog":    {"department": "CS",  "doc_type": "catalog"},
    "EE_Department_Catalog":    {"department": "EE",  "doc_type": "catalog"},
    "BBA_Department_Catalog (1)": {"department": "BBA", "doc_type": "catalog"},
    "University_Academic_Policies": {"department": "University", "doc_type": "policy"},
    "Faculty_Directory":        {"department": "University", "doc_type": "faculty"},
}


# ---------------------------------------------------------------------------
# Lazy imports (only needed during build)
# ---------------------------------------------------------------------------
def _imports() -> tuple[Any, Any, Any, Any]:
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_openai import OpenAIEmbeddings
        from langchain_core.documents import Document
        import pypdf
    except ImportError as exc:
        logger.error("Missing dependency: %s", exc)
        sys.exit(1)
    return FAISS, OpenAIEmbeddings, Document, pypdf


# ===========================================================================
# PDF extraction
# ===========================================================================

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Return the full text of a PDF as a single string."""
    _, _, _, pypdf = _imports()
    reader = pypdf.PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)


# ===========================================================================
# Structure-aware chunking helpers
# ===========================================================================

def _clean(text: str) -> str:
    """Normalise whitespace."""
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_catalog(text: str, meta_base: dict[str, str]) -> list[dict]:
    """
    Chunk a department catalog so that each course becomes one chunk.

    Courses are identified by lines matching patterns like:
      CS101 Introduction to Programming  (3 credits)
      EE 201 – Circuit Theory            3 cr
    """
    chunks: list[dict] = []
    department = meta_base.get("department", "Unknown")

    # Split on course-header pattern: [DEPT][-][digits]: at line start
    # Matches: CS-101:, BBA-202:, EE-301:, CS 101, CS101, etc.
    course_pattern = re.compile(
        r"(?m)^([A-Z]{2,4}[\s\-]?\d{3,4}[A-Z]?):?\s+(.+)",
    )
    matches = list(course_pattern.finditer(text))

    if not matches:
        # Fall back: one big chunk per catalog if no courses detected
        logger.warning(
            "No course headers detected in %s catalog – using full-text chunk.",
            department,
        )
        chunks.append(
            {
                "text": _clean(text),
                "metadata": {
                    **meta_base,
                    "course_code": "",
                    "level": "",
                    "section": "full_catalog",
                },
            }
        )
        return chunks

    # Add the department introduction text (before first course) as its own chunk
    intro_text = _clean(text[: matches[0].start()])
    if intro_text and len(intro_text) > 50:
        chunks.append(
            {
                "text": intro_text,
                "metadata": {
                    **meta_base,
                    "course_code": "",
                    "level": "",
                    "section": "department_overview",
                },
            }
        )

    for i, match in enumerate(matches):
        course_code = match.group(1).replace(" ", "").upper()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk_text = _clean(text[start:end])

        # Derive level from course number
        num_match = re.search(r"\d+", course_code)
        level = ""
        if num_match:
            num = int(num_match.group())
            if num < 200:
                level = "freshman"
            elif num < 300:
                level = "sophomore"
            elif num < 400:
                level = "junior"
            elif num < 500:
                level = "senior"
            else:
                level = "graduate"

        chunks.append(
            {
                "text": chunk_text,
                "metadata": {
                    **meta_base,
                    "course_code": course_code,
                    "level": level,
                    "section": "course_entry",
                },
            }
        )

    logger.info(
        "  Catalog %s: extracted %d course chunks.", department, len(chunks)
    )
    return chunks


def chunk_policies(text: str, meta_base: dict[str, str]) -> list[dict]:
    """
    Chunk academic-policy documents by numbered / titled sections.

    Detects headers like:
      1. Grading Policy
      Section 3: Academic Integrity
      CHAPTER 4 – Graduation Requirements
    """
    chunks: list[dict] = []

    # Pattern: section header on its own line
    section_pattern = re.compile(
        r"(?m)^(?:(?:Section|CHAPTER|ARTICLE)\s+)?(\d+(?:\.\d+)?)[.\-:)]\s+([A-Z][^\n]+)",
    )
    matches = list(section_pattern.finditer(text))

    # Prepend a synthetic "intro" chunk for everything before the first section
    sections = []
    if matches:
        intro_text = _clean(text[: matches[0].start()])
        if intro_text:
            sections.append(("0", "Introduction", intro_text))
        for i, match in enumerate(matches):
            sec_num = match.group(1)
            sec_title = match.group(2).strip()
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            sections.append((sec_num, sec_title, _clean(text[start:end])))
    else:
        logger.warning(
            "No section headers detected in policy doc – using paragraph split."
        )
        paragraphs = re.split(r"\n{2,}", text)
        for j, para in enumerate(paragraphs):
            if para.strip():
                sections.append((str(j), f"Paragraph {j}", _clean(para)))

    for sec_num, sec_title, chunk_text in sections:
        chunks.append(
            {
                "text": chunk_text,
                "metadata": {
                    **meta_base,
                    "course_code": "",
                    "level": "",
                    "section": f"{sec_num} {sec_title}",
                },
            }
        )

    logger.info("  Policies: extracted %d section chunks.", len(chunks))
    return chunks


def chunk_faculty(text: str, meta_base: dict[str, str]) -> list[dict]:
    """
    Chunk the faculty directory so each faculty member is one chunk.

    Detects entries starting with patterns like:
      Dr. John Smith
      Prof. Jane Doe, PhD
      Mr. / Ms. / Mrs.
    """
    chunks: list[dict] = []

    faculty_pattern = re.compile(
        r"(?m)^((?:Dr\.|Prof\.|Professor|Mr\.|Ms\.|Mrs\.)\s+[A-Za-z]+(?:\s+[A-Za-z]+)*)",
    )
    matches = list(faculty_pattern.finditer(text))

    if not matches:
        logger.warning(
            "No faculty entries detected – using paragraph split for Faculty_Directory."
        )
        paragraphs = re.split(r"\n{2,}", text)
        for para in paragraphs:
            if para.strip():
                chunks.append(
                    {
                        "text": _clean(para),
                        "metadata": {
                            **meta_base,
                            "course_code": "",
                            "level": "",
                            "section": "faculty_entry",
                        },
                    }
                )
        logger.info(
            "  Faculty: extracted %d paragraph chunks.", len(chunks)
        )
        return chunks

    for i, match in enumerate(matches):
        name = match.group(1)
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk_text = _clean(text[start:end])
        chunks.append(
            {
                "text": chunk_text,
                "metadata": {
                    **meta_base,
                    "course_code": "",
                    "level": "",
                    "section": f"faculty:{name}",
                },
            }
        )

    logger.info("  Faculty: extracted %d faculty-member chunks.", len(chunks))
    return chunks


# ===========================================================================
# Main ingestion pipeline
# ===========================================================================

def ingest_pdfs() -> list[dict]:
    """
    Read all PDFs from DATA_DIR, chunk them with appropriate strategy,
    and return a flat list of {"text": ..., "metadata": ...} dicts.
    """
    all_chunks: list[dict] = []

    for pdf_path in DATA_DIR.glob("*.pdf"):
        stem = pdf_path.stem
        meta_base = PDF_META.get(stem)
        if meta_base is None:
            logger.warning("Unknown PDF '%s' – skipping.", stem)
            continue

        logger.info("Processing: %s", pdf_path.name)
        text = extract_text_from_pdf(pdf_path)

        doc_type = meta_base["doc_type"]
        if doc_type == "catalog":
            chunks = chunk_catalog(text, meta_base)
        elif doc_type == "policy":
            chunks = chunk_policies(text, meta_base)
        elif doc_type == "faculty":
            chunks = chunk_faculty(text, meta_base)
        else:
            chunks = [
                {
                    "text": _clean(text),
                    "metadata": {
                        **meta_base,
                        "course_code": "",
                        "level": "",
                        "section": "full_doc",
                    },
                }
            ]

        all_chunks.extend(chunks)
        logger.info("  → %d chunks produced.", len(chunks))

    logger.info("Total chunks across all PDFs: %d", len(all_chunks))
    return all_chunks


def build_vectorstore(force_rebuild: bool = False) -> Any:
    """
    Build (or load) the FAISS vector store.

    Parameters
    ----------
    force_rebuild : bool
        If True, always re-ingest PDFs and rebuild the index even if a
        persisted index already exists on disk.

    Returns
    -------
    FAISS vector store instance.
    """
    FAISS, OpenAIEmbeddings, Document, _ = _imports()

    index_marker = VECTORSTORE_PATH / "index.faiss"
    if index_marker.exists() and not force_rebuild:
        logger.info(
            "Loading existing FAISS index from %s …", VECTORSTORE_PATH
        )
        embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            openai_api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"),
            openai_api_base="https://openrouter.ai/api/v1" if not os.getenv("OPENAI_API_KEY") else None
        )
        vs = FAISS.load_local(
            str(VECTORSTORE_PATH),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("Index loaded successfully.")
        return vs

    logger.info("Building FAISS index from PDFs …")
    chunks = ingest_pdfs()

    documents = []
    for chunk in chunks:
        if not chunk["text"].strip():
            continue
        doc = Document(page_content=chunk["text"], metadata=chunk["metadata"])
        documents.append(doc)

    logger.info("Embedding %d documents …", len(documents))
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1" if not os.getenv("OPENAI_API_KEY") else None
    )

    VECTORSTORE_PATH.mkdir(parents=True, exist_ok=True)
    vs = FAISS.from_documents(documents, embeddings)
    vs.save_local(str(VECTORSTORE_PATH))
    logger.info("FAISS index saved to %s", VECTORSTORE_PATH)

    # Also persist chunk metadata as JSON for inspection
    meta_path = VECTORSTORE_PATH / "chunk_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            [c["metadata"] for c in chunks], f, indent=2, ensure_ascii=False
        )
    logger.info("Chunk metadata saved to %s", meta_path)

    return vs


def get_retriever(k: int = 5) -> Any:
    """
    Return a LangChain retriever backed by the FAISS index.

    Parameters
    ----------
    k : int
        Number of nearest-neighbour documents to retrieve per query.
    """
    vs = build_vectorstore()
    return vs.as_retriever(search_kwargs={"k": k})


# ===========================================================================
# CLI entry point
# ===========================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build the FAISS vector store from the university PDFs."
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="Force a fresh re-index."
    )
    args = parser.parse_args()

    build_vectorstore(force_rebuild=args.rebuild)
    print("\n✅ Vector store ready.")
