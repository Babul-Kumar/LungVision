# LungVision AI 3.1.2 — Automated Regression & Verification Results

**Verification Run Timestamp:** 2026-11-25  
**Branch:** `feature/lungvision-ai-3.1.2-model-capability-consensus`  
**Execution Command Environment:** Windows 11, Python 3.14.7 (`python -m pytest`), Node.js / Vitest 2.1.9, TypeScript (`tsc`) + Vite 6.4.6

---

## 1. Backend Regression Suite (`python -m pytest`)

Command executed:
```powershell
python -m pytest backend/tests/test_model_orchestrator.py backend/tests/test_xray_inference.py backend/tests/test_phase10a_model_integration.py backend/tests/test_phase10d_threshold_and_presentation.py backend/tests/test_phase9_7_2_routing.py backend/tests/test_model_registry.py backend/tests/test_security_validation.py backend/tests/test_ct_service.py backend/tests/test_ssm_reconstruction.py -v
```

**Observed Outcome:** **`71 passed in 21.31s`** (`0 failed`, `0 skipped`).

| Test File | Scope Covered | Result |
|---|---|---|
| `backend/tests/test_model_orchestrator.py` | 10 tests: empty/all-failed inconclusive, quality-gate inconclusive, negative state without fabricated probability, positive agreement, binary-abnormal-without-disease-match, failed/NaN exclusion, strict threshold inequality, explanation catalogue lookup, end-to-end Grad-CAM & provenance, API `/orchestrate` + `/explanations` + `/gradcam` | PASSED |
| `backend/tests/test_xray_inference.py` | Multi-label PNG/JPEG/real radiograph + Original/Blur-Augmented ResNet-18 binary inference | PASSED |
| `backend/tests/test_phase10a_model_integration.py` | Phase 10A checkpoint SHA-256, architecture, params, preprocessing parity, quality checker, rollback, registry, endpoints | PASSED |
| `backend/tests/test_phase10d_threshold_and_presentation.py` | Phase 7 & 10A SHA-256, `threshold_profiles.json` validation, `unknown` 0.50 reference vs NIH/CheXpert thresholds, 6-disease ordering, non-averaging compare | PASSED |
| `backend/tests/test_phase9_7_2_routing.py` | Explicit checkpoint/preprocessing/threshold routing, fail-closed unknown rejection, determinism | PASSED |
| `backend/tests/test_model_registry.py` | Model list, lookup by ID, 404 on unknown, research metrics | PASSED |
| `backend/tests/test_security_validation.py` | Non-image, bad extension, corrupted image, empty file, invalid binary ID, fake CT zip archive | PASSED |
| `backend/tests/test_ct_service.py` | 3D CT coordinate transforms, upload, slices, nodule annotations, mesh stream/quality, measurements, segmentation | PASSED |
| `backend/tests/test_ssm_reconstruction.py` | 3D SSM model info, default/frontal/landmark fitting, template OBJ, export OBJ, deform endpoints | PASSED |

### Known Pre-Existing Unrelated Baseline Failure (Unmodified File)
- `backend/tests/test_phase7_model_integration.py::test_prediction_engine_inference_and_uncertainty` fails in the baseline repository (`assert 0.5 == 0.87`) because it invokes `PredictionEngine.predict()` with the default `image_source="unknown"`, which intentionally resolves the `0.50` unvalidated reference cutoff verified by `test_phase10d_threshold_and_presentation.py`.

---

## 2. Frontend X-Ray & Workstation Suite (`vitest`)

Command executed:
```powershell
npm --prefix frontend test -- tests/features/ConsensusMatrixView.test.tsx tests/features/XrayPage.test.tsx tests/features/Phase10AFrontendVerification.test.tsx tests/features/Phase10DPresentationReadiness.test.tsx tests/features/Phase973FrontendVerification.test.tsx tests/features/ExplainabilityAndDualMode.test.tsx tests/features/HistoryPage.test.tsx tests/components/DisclaimerBanner.test.tsx tests/components/ProbabilityBar.test.tsx
```

**Observed Outcome:** **`9 test files passed (9), 30 tests passed (30)`** in `7.87s`.

| Test File | Tests | Scope Verified |
|---|---|---|
| `tests/features/ConsensusMatrixView.test.tsx` | 6 | 3.1.2 clinical hierarchy, collapsed initial details/advanced analysis, `Load More Details ↓` -> `Hide Details ↑`, Doctor-only `Advanced Model Analysis` & Grad-CAM selector, Patient-mode hiding of technical sections, binary-abnormal-without-disease notice, `inconclusive` & negative states, Print/Report Preview sync |
| `tests/features/XrayPage.test.tsx` | 3 | View switching, Advanced Model Details in Doctor Mode, workflow actions |
| `tests/features/Phase973FrontendVerification.test.tsx` | 3 | Automated 5-model orchestration flow and full state reset on Replace Image |
| `tests/features/Phase10AFrontendVerification.test.tsx` | 4 | Dataset source context & Phase 10A/Phase 7 capability display |
| `tests/features/Phase10DPresentationReadiness.test.tsx` | 3 | 6-disease NIH capability governance & cohort presentation checks |
| `tests/features/ExplainabilityAndDualMode.test.tsx` | 4 | Dual-mode clinical framing and medical glossary/explainability modals |
| `tests/features/HistoryPage.test.tsx` | 2 | Multi-modality session history recording, filtering, and clearing |
| `tests/components/DisclaimerBanner.test.tsx` | 2 | Research/non-diagnostic disclaimer rendering |
| `tests/components/ProbabilityBar.test.tsx` | 3 | Probability threshold bar indicators |

### Pre-Existing Unrelated Frontend Test Drift (Unmodified Files)
- Four non-Xray test suites from 3.0 (`tests/App.test.tsx`, `tests/features/CTExplorerPage.test.tsx`, `tests/features/DashboardPage.test.tsx`, `tests/features/DualViewXRayPage.test.tsx`) contain pre-existing label/text expectations predating this change and were not modified in 3.1.2.

---

## 3. Production TypeScript & Bundle Verification

Command executed:
```powershell
npm --prefix frontend run build
```

**Observed Outcome:** `tsc && vite build` succeeded cleanly in `17.80s` (`2107 modules transformed`, zero TypeScript or bundler errors).

---

## 4. Live Server & Session History End-to-End Check

Verified against live Uvicorn (`127.0.0.1:8000`) and Vite (`localhost:5173`):
- `GET /api/v1/health` → `200 OK`
- `GET /api/v1/ready` → `200 OK`
- `GET /api/v1/xray/explanations` → `200 OK` (`catalog_version: "3.1.2-reviewed"`)
- `GET /api/v1/ct/reference/mesh` → `200 OK`
- `GET /api/v1/reconstruction/ssm/model-info` → `200 OK`
- Live Microsoft Edge CDP Session History flow: Analyzed non-demo studies (`00000032_035.png`, `00000947_001.png`), navigated to `/history` (`history_has_study=True`), clicked **`Reopen`**, and confirmed `/xray` restored `Chest X-ray Analysis` (`restored_ok=True`).
