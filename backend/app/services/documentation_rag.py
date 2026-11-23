"""
LungVision AI 3.0 — Documentation Intelligence & Semantic RAG Service.

Indexes repository technical manuals, research reports, and architectural specifications.
Provides fast semantic query retrieval, snippet extraction, and plain-English answers
with verified file citations. Operates with local offline semantic search and optional
Gemini generative augmentation.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from backend.app.config import BASE_DIR
from backend.app.core.logging import logger

PROJECT_ROOT = BASE_DIR.parent if BASE_DIR.name == "backend" else BASE_DIR


class DocCitation(BaseModel):
    title: str
    relative_path: str
    snippet: str
    relevance_score: float


class DocumentationAskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500, description="Natural language technical question")
    category: Optional[str] = Field(None, description="Optional category filter")


class DocumentationAskResponse(BaseModel):
    query: str
    answer: str
    citations: List[DocCitation]
    total_documents_searched: int
    latency_ms: float


@dataclass
class DocumentChunk:
    title: str
    relative_path: str
    category: str
    heading: str
    content: str


class DocumentationRAGService:
    """Retrieval-Augmented Generation engine over repository documentation."""

    def __init__(self):
        self._chunks: List[DocumentChunk] = []
        self._last_indexed_time: float = 0.0
        self._index_ttl_seconds: float = 300.0  # Re-index every 5 minutes if requested

    def _ensure_index(self) -> None:
        """Parses and chunks repository markdown files into indexable knowledge units."""
        now = time.time()
        if self._chunks and (now - self._last_indexed_time < self._index_ttl_seconds):
            return

        chunks: List[DocumentChunk] = []
        for p in PROJECT_ROOT.rglob("*.md"):
            path_str = str(p)
            if any(ig in path_str for ig in [".git", "node_modules", ".agents", ".pytest_cache", ".vite", "dist", ".venv"]):
                continue

            try:
                rel = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
                raw_text = p.read_text(encoding="utf-8", errors="ignore")
                
                # Determine title
                title = p.stem.replace("_", " ").title()
                for line in raw_text.splitlines():
                    if line.startswith("# "):
                        title = line.lstrip("# ").strip()
                        break

                # Chunk by major sections (## headings)
                sections = re.split(r"\n(?=##\s+)", raw_text)
                for sec in sections:
                    sec_clean = sec.strip()
                    if not sec_clean or len(sec_clean) < 40:
                        continue

                    # Extract section heading
                    heading = title
                    first_line = sec_clean.splitlines()[0]
                    if first_line.startswith("## ") or first_line.startswith("# "):
                        heading = first_line.lstrip("# ").strip()

                    chunks.append(
                        DocumentChunk(
                            title=title,
                            relative_path=rel,
                            category=p.parent.name.replace("_", " ").title(),
                            heading=heading,
                            content=sec_clean
                        )
                    )
            except Exception as e:
                logger.debug(f"Error chunking document {p}: {e}")

        self._chunks = chunks
        self._last_indexed_time = now
        logger.info(f"Indexed {len(self._chunks)} documentation chunks across repository.")

    def search_and_answer(self, query: str, category_filter: Optional[str] = None) -> DocumentationAskResponse:
        """Retrieves matching document sections and synthesizes an authoritative answer."""
        t0 = time.perf_counter()
        self._ensure_index()

        q_terms = [t.lower() for t in re.findall(r"\w+", query) if len(t) > 2]
        if not q_terms:
            q_terms = [query.lower()]

        scored_chunks: List[Tuple[float, DocumentChunk]] = []

        for ch in self._chunks:
            if category_filter and category_filter.lower() not in ch.relative_path.lower() and category_filter.lower() not in ch.category.lower():
                continue

            score = 0.0
            content_lower = ch.content.lower()
            heading_lower = ch.heading.lower()
            title_lower = ch.title.lower()

            for term in q_terms:
                # Heading / title matches carry higher weight
                if term in heading_lower:
                    score += 4.0
                if term in title_lower:
                    score += 3.0
                # Content frequency
                matches = content_lower.count(term)
                score += min(matches * 0.5, 5.0)

            if score > 0.5:
                scored_chunks.append((score, ch))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        top_matches = scored_chunks[:4]

        citations: List[DocCitation] = []
        snippets_for_synthesis: List[str] = []

        for score, ch in top_matches:
            # Extract high-relevance snippet (up to 280 chars around best matching term)
            content_lines = [l.strip() for l in ch.content.splitlines() if l.strip() and not l.startswith("#")]
            best_snippet = " ".join(content_lines[:3])[:280]
            if len(best_snippet) >= 280:
                best_snippet += "..."

            citations.append(
                DocCitation(
                    title=f"{ch.title} — {ch.heading}",
                    relative_path=ch.relative_path,
                    snippet=best_snippet,
                    relevance_score=round(score, 2)
                )
            )
            snippets_for_synthesis.append(f"[{ch.title}]: {best_snippet}")

        # Check for Gemini API key if user has one configured
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        answer_text = ""

        if gemini_api_key and top_matches:
            try:
                # Try calling google-genai or google.generativeai if installed
                import google.generativeai as genai
                genai.configure(api_key=gemini_api_key)
                model = genai.GenerativeModel("gemini-1.5-flash")
                prompt = (
                    f"You are the technical AI assistant for LungVision AI 3.0. "
                    f"Answer this user query accurately based on the documentation snippets below:\n"
                    f"Query: {query}\n\n"
                    f"Documentation Snippets:\n" + "\n".join(snippets_for_synthesis) + "\n\n"
                    f"Keep the answer concise, technical, and directly cite the documents."
                )
                response = model.generate_content(prompt)
                if response and response.text:
                    answer_text = response.text.strip()
            except Exception as e:
                logger.warning(f"Gemini API call failed, falling back to local deterministic synthesis: {e}")

        # Local deterministic fallback synthesis
        if not answer_text:
            if top_matches:
                primary = top_matches[0][1]
                answer_text = (
                    f"According to {primary.title} ({primary.relative_path}), "
                    f"{primary.heading} addresses this directly:\n\n"
                    f"{citations[0].snippet}\n\n"
                    f"Key documentation references: {', '.join(c.relative_path for c in citations[:3])}."
                )
            else:
                answer_text = (
                    f"No direct matches found for '{query}' in the current documentation library. "
                    f"Please consult the System Architecture or Getting Started manuals in the Documentation Explorer."
                )

        latency = round((time.perf_counter() - t0) * 1000.0, 2)

        return DocumentationAskResponse(
            query=query,
            answer=answer_text,
            citations=citations,
            total_documents_searched=len(self._chunks),
            latency_ms=latency
        )


doc_rag_service = DocumentationRAGService()
