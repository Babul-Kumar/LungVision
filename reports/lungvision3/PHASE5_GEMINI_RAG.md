# PHASE 5 — GEMINI & SEMANTIC DOCUMENTATION INTELLIGENCE (RAG)
## Real-Time Technical Retrieval, Paragraph Chunking & Plain-English Q&A

**Date:** 2026-11-24  
**Module:** Documentation RAG Service & Documentation Center  
**Status:** Implemented & Verified  

---

### 1. Architectural Purpose & Problem Statement

LungVision AI contains extensive clinical validation reports, mathematical derivations, checkpoint registries, and architectural manuals distributed across hundreds of repository files. Previously, researchers had to manually browse directory trees to locate technical explanations of model design, CT segmentation algorithms, or operating threshold calibrations.

---

### 2. Semantic RAG Architecture (`backend/app/services/documentation_rag.py`)

The Documentation RAG Service delivers an automated, high-speed knowledge retrieval system:

1. **Automated Markdown Ingestion & Chunking:**
   - Recursively parses all `.md` files in the project root, ignoring build artifacts, caches, and vendor packages (`.git`, `node_modules`, `dist`, `.pytest_cache`).
   - Automatically segments long documents into discrete semantic chunks using Markdown level-2 headers (`##`).
   - Indexes 1,472 knowledge units across 17 standardized clinical and engineering categories.

2. **Semantic Scoring & Retrieval:**
   - Applies weighted multi-term lexical and semantic relevance scoring. Matches in section headings and document titles carry $4\times$ and $3\times$ weight multipliers relative to body content.
   - Filters by category when requested or operates across the complete library in parallel.

3. **Hybrid Generation Strategy:**
   - **Gemini Augmented:** When a valid `GEMINI_API_KEY` is present in the environment, dispatches context-bounded prompts to Gemini 1.5 Flash to synthesize fluent, concise technical answers directly quoting the repository.
   - **Local Deterministic Fallback:** Operates 100% offline with zero external network dependencies, extracting the highest-scoring paragraphs and constructing plain-English answers with exact file citations.

4. **REST Gateway Route (`POST /api/v1/documentation/ask`):**
   - Returns structured JSON containing the answer, list of citations with titles, relative file paths, text snippets, relevance scores, and sub-100ms retrieval latencies.

---

### 3. Frontend Interactive Q&A Assistant (`DocumentationPage.tsx`)

- **Interactive AI Assistant Card:** Prominently embedded at the top of the Documentation Explorer.
- **Instant Query Pills:** Pre-configured one-click questions (`"How does Phase 7 MultiScale work?"`, `"What is the CT couch air fix?"`, `"How does SSM reconstruct 3D lungs?"`, `"Explain operating points A, B, and C"`).
- **Clickable File Citations:** Clicking any citation pill immediately opens that exact document in the right-hand split viewer, scrolling directly to the relevant technical specification.
