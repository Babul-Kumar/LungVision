import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from backend.app.config import BASE_DIR
from backend.app.core.logging import logger

router = APIRouter(prefix="/documentation", tags=["Documentation Library"])

# Root of the project repository (parent of backend)
PROJECT_ROOT = BASE_DIR.parent if BASE_DIR.name == "backend" else BASE_DIR

CATEGORIES = [
    "Getting Started",
    "Installation and Setup",
    "System Architecture",
    "2D X-ray Screening",
    "Dual-View CXR Reconstruction",
    "3D CT Explorer",
    "MPR and Visualization",
    "Segmentation Pipeline",
    "AI/ML Model Documentation",
    "Model Registry",
    "Research Benchmarks",
    "Statistical Validation",
    "API Reference",
    "System Diagnostics",
    "Troubleshooting",
    "Privacy and Data Handling",
    "Research Reports and Technical Audits",
]


class DocMetadata(BaseModel):
    id: str
    title: str
    filename: str
    relative_path: str
    category: str
    size_bytes: int
    last_modified: str
    summary: str


class DocDetailResponse(BaseModel):
    id: str
    title: str
    filename: str
    relative_path: str
    category: str
    size_bytes: int
    last_modified: str
    content: str
    word_count: int


class DocLibraryResponse(BaseModel):
    total_documents: int
    categories: List[Dict[str, Any]]
    documents: List[DocMetadata]


def _classify_document(rel_path: str, filename: str) -> str:
    """Classifies a real repository file into one of the 17 standardized categories."""
    path_lower = (rel_path + "/" + filename).lower()

    if filename.lower() in ("readme.md", "contributing.md") and "backend" not in path_lower:
        return "Getting Started"
    if "install" in path_lower or "requirement" in path_lower or "environment" in path_lower or "setup" in path_lower:
        return "Installation and Setup"
    if "api_documentation" in path_lower or "api_inventory" in path_lower or "endpoint" in path_lower:
        return "API Reference"
    if "architecture" in path_lower or ("system" in path_lower and "diag" not in path_lower):
        return "System Architecture"
    if "densenet" in path_lower or "cxr_model" in path_lower or "xray" in path_lower or "chestx" in path_lower:
        return "2D X-ray Screening"
    if "reconstruction" in path_lower or "ssm" in path_lower or "dual_view" in path_lower or "shape_predictor" in path_lower:
        return "Dual-View CXR Reconstruction"
    if "ct_" in path_lower or "luna16" in path_lower or "nodule" in path_lower or "3d_viewer" in path_lower or "coordinate" in path_lower:
        return "3D CT Explorer"
    if "drr" in path_lower or "mpr" in path_lower or "visualization" in path_lower or "viewport" in path_lower:
        return "MPR and Visualization"
    if "segmentation" in path_lower or "volumetry" in path_lower or "mesh" in path_lower or "marching_cubes" in path_lower:
        return "Segmentation Pipeline"
    if "model_inventory" in path_lower or "checkpoint" in path_lower or "model_selection" in path_lower:
        return "AI/ML Model Documentation"
    if "model_registry" in path_lower or "experiment_registry" in path_lower or "capability_matrix" in path_lower:
        return "Model Registry"
    if "benchmark" in path_lower or "external_validation" in path_lower or "loss_function" in path_lower:
        return "Research Benchmarks"
    if "statistical" in path_lower or "bootstrap" in path_lower or "calibration" in path_lower or "subgroup" in path_lower or "uncertainty" in path_lower:
        return "Statistical Validation"
    if "diagnostic" in path_lower or "hardware" in path_lower or "latency" in path_lower or "telemetry" in path_lower:
        return "System Diagnostics"
    if "failure" in path_lower or "error" in path_lower or "critical_issue" in path_lower or "root_cause" in path_lower or "troubleshoot" in path_lower:
        return "Troubleshooting"
    if "privacy" in path_lower or "dataset" in path_lower or "provenance" in path_lower or "governance" in path_lower or "prd" in path_lower:
        return "Privacy and Data Handling"
    
    return "Research Reports and Technical Audits"


def _extract_title_and_summary(file_path: Path) -> tuple[str, str]:
    """Extracts the first markdown heading or clean title, and a concise summary paragraph."""
    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        
        # 1. Title from first H1 or H2
        title = ""
        for line in lines:
            if line.startswith("# "):
                title = line.lstrip("# ").strip()
                break
            elif line.startswith("## ") and not title:
                title = line.lstrip("# ").strip()
        
        if not title:
            # Format filename as title: e.g. "ARCHITECTURE_OVERVIEW.md" -> "Architecture Overview"
            title = file_path.stem.replace("_", " ").replace("-", " ").title()

        # 2. Summary from first non-heading, non-badge paragraph
        summary = ""
        for line in lines:
            if (
                not line.startswith("#")
                and not line.startswith("!")
                and not line.startswith("[")
                and not line.startswith("|")
                and not line.startswith("```")
                and len(line) > 20
            ):
                summary = line[:240].strip()
                if len(line) > 240:
                    summary += "..."
                break

        if not summary:
            summary = f"Technical documentation and research report for {title}."

        return title, summary
    except Exception:
        clean_name = file_path.stem.replace("_", " ").title()
        return clean_name, f"Reference technical document for {clean_name}."


def _resolve_safe_path(rel_path: str) -> Path:
    """Ensures requested path resolves strictly inside project root to prevent path traversal."""
    cleaned = rel_path.replace("\\", "/").strip("/.")
    target = (PROJECT_ROOT / cleaned).resolve()
    
    # Must be subpath of PROJECT_ROOT
    try:
        target.relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Access denied: path outside repository root.")
    
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Document '{rel_path}' not found.")
        
    return target


@router.get("", response_model=DocLibraryResponse)
def list_documentation_library():
    """Discovers and categorizes all real technical documentation, research reports, and audits in the repository."""
    documents: List[DocMetadata] = []
    category_counts: Dict[str, int] = {c: 0 for c in CATEGORIES}

    # Discover .md and .txt files, ignoring node_modules, .git, .pytest_cache
    for p in PROJECT_ROOT.rglob("*.md"):
        path_str = str(p)
        if any(ignored in path_str for ignored in [".git", "node_modules", ".agents", ".pytest_cache", ".vite", "dist"]):
            continue

        try:
            rel = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
            stat = p.stat()
            from datetime import datetime, timezone
            last_mod = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            
            cat = _classify_document(rel, p.name)
            category_counts[cat] = category_counts.get(cat, 0) + 1
            
            title, summary = _extract_title_and_summary(p)
            doc_id = rel.replace("/", "_").replace(".", "_")

            documents.append(
                DocMetadata(
                    id=doc_id,
                    title=title,
                    filename=p.name,
                    relative_path=rel,
                    category=cat,
                    size_bytes=stat.st_size,
                    last_modified=last_mod,
                    summary=summary
                )
            )
        except Exception as e:
            logger.debug(f"Skipped document {p}: {e}")

    # Sort documents: Primary guides first, then alphabetical by category and title
    documents.sort(key=lambda d: (CATEGORIES.index(d.category) if d.category in CATEGORIES else 99, d.title))

    category_list = [
        {"name": c, "count": category_counts.get(c, 0)}
        for c in CATEGORIES
        if category_counts.get(c, 0) > 0
    ]

    return DocLibraryResponse(
        total_documents=len(documents),
        categories=category_list,
        documents=documents
    )


@router.get("/document", response_model=DocDetailResponse)
def get_document_content(path: str = Query(..., description="Relative file path within repository")):
    """Retrieves full markdown content and metadata for a specific document."""
    target_file = _resolve_safe_path(path)
    
    try:
        content = target_file.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read file: {e}")

    rel = str(target_file.relative_to(PROJECT_ROOT)).replace("\\", "/")
    stat = target_file.stat()
    from datetime import datetime, timezone
    last_mod = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
    title, _ = _extract_title_and_summary(target_file)
    cat = _classify_document(rel, target_file.name)
    doc_id = rel.replace("/", "_").replace(".", "_")
    word_count = len(re.findall(r"\w+", content))

    return DocDetailResponse(
        id=doc_id,
        title=title,
        filename=target_file.name,
        relative_path=rel,
        category=cat,
        size_bytes=stat.st_size,
        last_modified=last_mod,
        content=content,
        word_count=word_count
    )


@router.get("/raw")
def download_raw_document(path: str = Query(..., description="Relative file path within repository")):
    """Streams the raw file for download or browser display."""
    target_file = _resolve_safe_path(path)
    return FileResponse(
        path=str(target_file),
        filename=target_file.name,
        media_type="text/markdown" if target_file.suffix.lower() == ".md" else "text/plain"
    )


@router.post("/ask")
def ask_documentation(payload: dict):
    """
    RAG-powered technical question answering over the complete documentation repository.
    Returns synthesized plain-English explanations with file-level citations.
    """
    from backend.app.services.documentation_rag import doc_rag_service
    raw_query = payload.get("query")
    query = raw_query.strip() if isinstance(raw_query, str) else ""
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    raw_category = payload.get("category")
    category = raw_category if isinstance(raw_category, str) and raw_category.strip() else None
    return doc_rag_service.search_and_answer(query, category_filter=category)

