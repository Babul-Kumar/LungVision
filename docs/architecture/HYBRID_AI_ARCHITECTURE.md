# LungVision AI — Hybrid Clinical AI Architecture & API Specification

**Version:** 1.0  
**Branch:** `feature/lungvision-hybrid-clinical-ai`  
**Policy Version:** `hybrid_rules_v1`

---

## 1. High-Level System Architecture

```
                        +-------------------------------+
                        | React / TypeScript Workstation|
                        |  (2D X-ray, Patient / Doctor) |
                        +---------------+---------------+
                                        | HTTPS REST (Bearer JWT / Multipart)
                        +---------------v---------------+
                        | FastAPI Router & Security Gate|
                        |  - auth.py (HMAC JWT + RBAC)  |
                        |  - validate_image_file()      |
                        +---------------+---------------+
                                        |
                        +---------------v---------------+
                        |   HybridOrchestratorService   |
                        |  (Idempotency, Provenance,    |
                        |   Cancel/Background Tracking) |
                        +-------+---------------+-------+
                                |               | (asyncio.gather parallel branches)
             +------------------+               +------------------+
             |                                                     |
+------------v-------------+                         +-------------v-------------+
| ML Inference Branch      |                         | Secondary Clinical AI     |
| ModelOrchestrator (CPU/GPU)                        | ClinicalProviderFactory   |
| - Phase 7 MSD121  (6 dis)|                         | - default: DISABLED       |
| - Phase 10A MSD121 (6 dis)                         | - approved_enterprise_cxr |
| - DenseNet121 NIH (6 dis)|                         | - mock_sandbox (isolated) |
| - ResNet18 Orig (Binary) |                         | - General LLMs BLOCKED    |
| - ResNet18 Aug (Binary)  |                         +-------------+-------------+
+------------+-------------+                                       |
             |                                                     |
             +------------------+               +------------------+
                                |               |
                        +-------v---------------v-------+
                        |     HybridEvidenceEngine      |
                        |  - CapabilityResolver         |
                        |  - FindingNormalizer          |
                        |  - Deterministic Rules Matrix |
                        +---------------+---------------+
                                        |
                        +---------------v---------------+
                        |  Encrypted HybridAuditStore   |
                        |  (SQLite + Fernet + AccessLog)|
                        +-------------------------------+
```

---

## 2. Package Layout

- **`backend/services/clinical_ai/`**
  - `base.py`: Abstract `ClinicalImagingProvider` contract (`analyze_image()`, `health_check()`).
  - `schemas.py`: PHI-minimized `ExaminationContext`, `ClinicalAIProviderMetadata`, qualitative states (`SUPPORTS`, `DOES_NOT_SUPPORT`, `UNCERTAIN`, `NOT_MENTIONED`, `UNABLE_TO_ASSESS`), `ClinicalAIAnalysisResult`.
  - `exceptions.py`: Typed exception taxonomy (`ProviderDisabledError`, `ProviderNotConfiguredError`, `ProviderAuthError`, `ProviderTimeoutError`, `ProviderUnavailableError`, `ProviderRateLimitError`, `ProviderInvalidResponseError`, `ProviderPolicyViolationError`).
  - `provider_registry.py` & `provider_factory.py`: Sanitized capability directory; enforces fail-closed ban on consumer/general LLMs (`gemini*`, `openai-gpt4o`, etc.) and isolates `mock_sandbox_provider`.
  - `providers/approved_provider.py`: Async `httpx` enterprise SaMD REST adapter with TLS verification, bearer auth, timeout control, and exponential-backoff retries on transient 429/5xx/timeouts.
  - `providers/mock_provider.py`: Test-only deterministic scenario adapter gated behind `allow_simulated=True` and `clinical_mode=False`, stamped `SIMULATED TEST DATA — NOT FOR CLINICAL USE`.
- **`backend/services/hybrid_evidence/`**
  - `capability_resolver.py`: Resolves per-disease eligible models strictly within verified 6-disease heads; explicitly excludes binary ResNet-18 models and failed models without polluting negative counts; preserves SHA-256 hashes, unmodified probabilities, and threshold provenance.
  - `finding_normalizer.py`: Controlled synonym mapping into the 6 verified ML categories while isolating all unsupported findings (`Pleural Effusion`, `Pulmonary Nodule`, etc.) into `external_observations` (`UNMAPPED_FINDING`).
  - `rules.py` & `engine.py`: Produces all 10 comparison outcomes (`AGREEMENT`, `AGREEMENT_NEGATIVE`, `DISAGREEMENT_ML_POSITIVE`, `DISAGREEMENT_AI_POSITIVE`, `ML_POSITIVE_AI_UNCERTAIN`, `ML_NEGATIVE_AI_UNCERTAIN`, `SECONDARY_AI_UNAVAILABLE_FOR_FINDING`, `ML_EVIDENCE_INCOMPLETE`, `BOTH_UNAVAILABLE`, `UNMAPPED_FINDING`), preserves `clinical_status="NOT_CONFIRMED"`, and enforces branch/review state enums (`ML_COMPLETE_AI_COMPLETE`, `ML_COMPLETE_AI_FAILED`, `ML_FAILED_AI_COMPLETE`, `BOTH_FAILED`, `COMPARISON_COMPLETE`, `COMPARISON_INCOMPLETE`, `REVIEW_PENDING`, `REVIEW_COMPLETED`).
  - `validation_benchmark.py`: 4-arm research comparative evaluator (`ml_only`, `ai_only`, `agreement_only`, `full_hybrid_policy`) with patient-cluster bootstrapping and split-leakage validation.
- **`backend/app/services/` & `backend/app/api/v1/`**
  - `hybrid_orchestrator.py`: Async concurrent branch orchestrator, image provenance extractor, EXIF tag stripper, idempotency replay guard, and background task cancellation manager.
  - `audit_store.py`: Encrypted SQLite persistence (`Fernet`) and `audit_access_log` auditability.
  - `auth.py` (core & v1) and `hybrid.py`: Bearer JWT session issuance, RBAC enforcement, examination isolation, clinician review sign-off, cancellation, and record erasure.

---

## 3. REST API Contract Reference

| Endpoint | Auth / Role | Purpose |
|---|---|---|
| `POST /api/v1/auth/session` | Public (token issuance) | Issues signed HS256 bearer token for `patient`, `clinician`, `researcher`, or `admin`. |
| `GET /api/v1/auth/me` | Authenticated | Returns verified caller identity & role claims. |
| `GET /api/v1/hybrid/providers` | Authenticated | Lists sanitized clinical AI provider capabilities and disabled/enabled status (no secrets). |
| `POST /api/v1/hybrid/examinations` | Authenticated (`patient` blocked from `use_mock_sandbox`) | Runs ML & secondary AI asynchronously; supports `Idempotency-Key` and `run_in_background=true` (`202 Accepted`). |
| `GET /api/v1/hybrid/examinations/{id}` | Owner or clinical staff | Retrieves encrypted examination payload, comparison synthesis, image provenance, and access audit trail. |
| `POST /api/v1/hybrid/examinations/{id}/review` | `clinician`, `researcher`, `admin` | Marks `review_status = "REVIEW_COMPLETED"` with reviewer attribution. |
| `POST /api/v1/hybrid/examinations/{id}/cancel` | Owner or clinical staff | Cancels an in-flight background hybrid examination. |
| `DELETE /api/v1/hybrid/examinations/{id}` | Owner or clinical staff | Removes encrypted examination record per privacy/retention request. |
| `POST /api/v1/xray/orchestrate` | Backward compatible | Preserves existing 5-model workflow while attaching `hybrid_evidence` (default `DISABLED` secondary policy) and `image_provenance`. |

---

## 4. Environment Configuration & Developer Setup

See [backend/.env.example](../../backend/.env.example) for all configuration keys:
- **Safe Clinical Default:** `CLINICAL_AI_ENABLED=false`, `CLINICAL_AI_PROVIDER="disabled"`, `CLINICAL_AI_APPROVED=false`, `CLINICAL_AI_ALLOW_MOCK=false`.
- **Enabling Approved Enterprise Provider (Only After Regulatory/Legal Approval):** Set `CLINICAL_AI_ENABLED=true`, `CLINICAL_AI_APPROVED=true`, `CLINICAL_AI_PROVIDER="approved_enterprise_cxr"`, `CLINICAL_AI_API_URL="https://..."`, and `CLINICAL_AI_API_KEY` solely inside backend environment secrets.
- **Developer Startup:**
  - Backend: `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`
  - Frontend: `npm --prefix frontend run dev`
- **Verification Suites:**
  - Backend: `python -m pytest backend/tests/test_hybrid_clinical_ai.py backend/tests/test_model_orchestrator.py -v`
  - Frontend: `npm --prefix frontend test -- tests/features/HybridEvidencePresentation.test.tsx tests/features/ConsensusMatrixView.test.tsx`
