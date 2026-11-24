# LungVision AI — Hybrid Clinical AI Verification & Test Report

**Verification Date:** 2026-11-25  
**Branch:** `feature/lungvision-hybrid-clinical-ai`  
**Base Commit Integrated:** `230cdca` (via fast-forward from `main` at `f19384f`)  

---

## 1. Automated Backend Verification (`python -m pytest`)

Command executed after final code edit:
```powershell
python -m pytest backend/tests/test_hybrid_clinical_ai.py backend/tests/test_model_orchestrator.py backend/tests/test_xray_inference.py backend/tests/test_phase10a_model_integration.py backend/tests/test_phase10d_threshold_and_presentation.py backend/tests/test_phase9_7_2_routing.py backend/tests/test_model_registry.py backend/tests/test_security_validation.py backend/tests/test_ct_service.py backend/tests/test_ssm_reconstruction.py -v
```

**Result:** **`76 passed in 25.30s`** (`0 failed`, `0 skipped`).

### Hybrid & Regression Coverage Matrix
- **`backend/tests/test_hybrid_clinical_ai.py`** (`5` comprehensive multi-scenario tests):
  1. `test_provider_governance_blocks_gemini_defaults_disabled_and_isolates_mock`: Verifies fail-closed rejection of Gemini/general LLMs (`ProviderPolicyViolationError`), default disabled posture (`ProviderDisabledError`), and strict isolation of `MockClinicalImagingProvider` unless explicit non-clinical test opt-in is set.
  2. `test_approved_enterprise_provider_http_transport_and_failure_modes`: Uses `httpx.MockTransport` to verify HTTPS enforcement, valid bearer JSON qualitative parsing, unconfigured credential rejection (`ProviderNotConfiguredError`), HTTP 401/403 (`ProviderAuthError`), HTTP 503 with retries (`ProviderUnavailableError`), read timeouts (`ProviderTimeoutError`), and malformed/numeric JSON rejection (`ProviderInvalidResponseError`).
  3. `test_all_10_hybrid_comparison_states_and_invariants`: Verifies all 10 outcomes (`AGREEMENT`, `AGREEMENT_NEGATIVE`, `DISAGREEMENT_ML_POSITIVE`, `DISAGREEMENT_AI_POSITIVE`, `ML_POSITIVE_AI_UNCERTAIN`, `ML_NEGATIVE_AI_UNCERTAIN`, `SECONDARY_AI_UNAVAILABLE_FOR_FINDING`, `ML_EVIDENCE_INCOMPLETE`, `BOTH_UNAVAILABLE`, `UNMAPPED_FINDING`), strict binary ResNet-18 exclusion from disease voting, preservation of `clinical_status="NOT_CONFIRMED"`, and external unmapped finding separation.
  4. `test_async_orchestration_partial_outage_idempotency_auth_encryption_and_endpoints`: Verifies live FastAPI endpoints (`/api/v1/auth/session`, `/api/v1/hybrid/providers`, `/api/v1/hybrid/examinations`, `/review`, `DELETE`), HTTP `401` on missing auth, HTTP `403` when Patient attempts mock sandbox or clinical review or cross-patient read, `Idempotency-Key` replay, encrypted SQLite payload verification, and intact ML preservation during simulated timeout/disabled states.
  5. `test_research_validation_benchmark_4_arms_and_patient_leakage_guard`: Executes the 4-arm evaluation benchmark (`ml_only`, `ai_only`, `agreement_only`, `full_hybrid_policy`) with patient-cluster bootstrapping and enforces patient-level split leakage detection (`ValueError` on shared `patient_id`).
- **Existing ML, Orchestration, Routing, Registry, Security, CT & SSM Regression Suites:** **`71 / 71`** passed unchanged (`test_model_orchestrator.py`, `test_xray_inference.py`, `test_phase10a_model_integration.py`, `test_phase10d_threshold_and_presentation.py`, `test_phase9_7_2_routing.py`, `test_model_registry.py`, `test_security_validation.py`, `test_ct_service.py`, `test_ssm_reconstruction.py`).
- *(Baseline environment note recorded honestly in Phase 1 audit: `test_phase8_2_dataset_provenance.py` hits a system Application Control DLL policy block on `pandas._libs.window.aggregations`, and 6 legacy Phase 6/7/9.4/9.7.1 callers of `PredictionEngine.predict()` fail on pre-existing Phase 10D `unknown`-source `0.50` / updated disclaimer defaults.)*

---

## 2. Frontend Test & Production Build Verification

Commands executed after final frontend edit:
```powershell
npm --prefix frontend test -- tests/features/HybridEvidencePresentation.test.tsx tests/features/ConsensusMatrixView.test.tsx tests/features/XrayPage.test.tsx tests/features/Phase10AFrontendVerification.test.tsx tests/features/Phase10DPresentationReadiness.test.tsx tests/features/Phase973FrontendVerification.test.tsx tests/features/ExplainabilityAndDualMode.test.tsx tests/features/HistoryPage.test.tsx tests/components/DisclaimerBanner.test.tsx tests/components/ProbabilityBar.test.tsx
npm --prefix frontend run build
```

- **Frontend Vitest (`10` files):** **`35 passed in 7.83s`** (`0` failures, `0` warnings).
  - Covers `HybridEvidencePresentation.test.tsx` (`5` tests: Agreement, ML-positive disagreement, Secondary-AI disagreement, Unmapped external observation, Disabled & Timeout provider states, Incomplete comparison, Doctor/Patient role differentiation, no false diagnosis wording, stale data replacement).
  - *(Four pre-existing unrelated 3.0 suites—`App.test.tsx`, `CTExplorerPage.test.tsx`, `DashboardPage.test.tsx`, `DualViewXRayPage.test.tsx`—were not modified and retain pre-existing 3.0 assertion drift noted in baseline.)*
- **TypeScript + Vite Production Build:** Exited `0` cleanly (`2107` modules transformed in `13.79s`).

---

## 3. Live Running Stack & Browser Verification (`capture_hybrid_ux_screenshots.py`)

Verified live against Uvicorn (`http://127.0.0.1:8000`) + Vite (`http://localhost:5173`) in headless Microsoft Edge CDP (`0` runtime/console exceptions, `/xray`, `/ct`, `/dual-view`, `/history`, `/docs` routes verified):
- **Live Authenticated Hybrid Flow:** Verified unauthenticated `/api/v1/hybrid/providers` -> `401`, clinician JWT sign-in -> `200`, disabled secondary provider posture (`clinical_ai_enabled=False`), and live authenticated `POST /api/v1/hybrid/examinations` (`exam_4a844b2ba4d0`, `ML_COMPLETE_AI_FAILED` with secondary `DISABLED`, `5/5` ML models succeeded).
- **Screenshots Captured & Visually Inspected (`reports/lungvision3/hybrid_clinical_ai/screenshots/`):**
  1. `01_initial_xray_upload_page.png` (`184 KB`)
  2. `02_ml_only_disabled_provider_result.png` (`462 KB`)
  3. `03_hybrid_agreement.png` (`460 KB`, explicitly displays `Simulated Sandbox Secondary AI (Non-Clinical Test Only)` alongside `Cardiomegaly — Agreement`)
  4. `04_ml_secondary_ai_disagreement.png` (`465 KB`)
  5. `05_secondary_ai_only_observation.png` (`368 KB`, displays `Consolidation — Disagreement` and `Pleural Effusion — Independent observation`)
  6. `06_provider_unavailable.png` (`461 KB`, displays `ML Screening Preserved · Secondary AI Unavailable`)
  7. `07_incomplete_comparison.png` (`354 KB`, displays `Screening result inconclusive` and `Cardiomegaly — Incomplete comparison`)
  8. `08_advanced_model_analysis.png` (`1039 KB`, full expanded Doctor View including Grad-CAMs and `5. Hybrid Evidence & Provenance Audit`)

---

## 4. Checkpoint & Threshold Preservation Verification

All five production PyTorch checkpoints and `models/threshold_profiles.json` remain byte-identical with zero modifications (`git diff --stat` confirms zero edits under `models/`).
