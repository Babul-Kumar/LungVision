# PHASE 1 — MULTI-MODEL ML ORCHESTRATION ARCHITECTURE
## Dynamic Model Discovery, Fault Isolation & Unified Screening Pipeline

**Date:** 2026-11-24  
**Architecture:** FastAPI + PyTorch Inference Orchestration  
**Status:** Implemented & Verified (3/3 Tests Passing)  

---

### 1. Architectural Purpose & Problem Statement

Prior to Phase 1, chest radiograph screening in LungVision AI operated in siloed modes:
- Single model inference via `POST /api/v1/xray/predict` (either Phase 7, Phase 10A, or DenseNet-121).
- Binary Normal/Abnormal inference via `POST /api/v1/xray/predict-binary` (ResNet-18).
- Two-way comparative inference via `POST /api/v1/xray/compare` (strictly Phase 7 vs Phase 10A).

This fragmented workflow forced clinical researchers to execute multiple requests to assess a single radiograph across diverse neural architectures, and a failure in one model could abort the entire analysis.

---

### 2. Multi-Model Orchestrator Implementation (`backend/app/services/model_orchestrator.py`)

The `ModelOrchestrator` service implements an enterprise-grade multi-model execution pipeline:

1. **Automatic Neural Architecture Discovery:**
   Discovers and initializes all registered models in the repository:
   - `Phase 7 MultiScaleDenseNet121` (Baseline Default, 8.07M parameters)
   - `Phase 10A MultiScaleDenseNet121` (Sensitivity Fine-Tuned, 8.07M parameters)
   - `DenseNet121 NIH 6-Disease` (Frozen NIH Baseline, 6.96M parameters)
   - `Original ResNet-18` (CheXpert Baseline Binary Normal/Abnormal, 11.18M parameters)
   - `Blur-Augmented ResNet-18` (Perturbation Robustness Binary Normal/Abnormal, 11.18M parameters)

2. **Per-Model Fault Isolation:**
   Each model execution is wrapped in an independent `try ... except Exception as e` boundary. If any model encounters missing dependencies, corrupted tensor inputs, or runtime errors, the orchestrator logs the exception with full stack trace and records `status: "FAILED"`, while the remaining models continue execution uninterrupted.

3. **Standardized Telemetry & Unified Schema:**
   Every executing model emits structured results containing:
   - Architecture type and parameter count
   - Checkpoint SHA-256 cryptographic digest
   - Per-pathology raw logits, calibrated probabilities, and operating thresholds
   - Latency in milliseconds
   - Optional Grad-CAM visual explainability heatmap overlay

4. **REST Gateway Endpoint (`POST /api/v1/xray/orchestrate`):**
   Accepts standard multipart image uploads (`PNG`, `JPEG`, `DICOM`), validates MIME and file size limits, and dispatches to background worker threads via `starlette.concurrency.run_in_threadpool`.

---

### 3. Verification & Performance Metrics

- **Unit and Integration Suite:** `backend/tests/test_model_orchestrator.py` (Passed).
- **Execution Latency:** Total multi-model orchestration on CPU completes in ~3.8 seconds across all 5 neural networks.
- **Fault Resilience:** Verified with mock model exceptions; remaining models successfully synthesize clinical findings.
