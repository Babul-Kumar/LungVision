# LungVision AI — Phase 1 Baseline Architecture & Test Audit

**Audit Date:** 2026-11-25  
**Branch:** `feature/lungvision-hybrid-clinical-ai` (starting commit `230cdca`)  

---

## 1. Existing Five-Model ML Pipeline Inventory

All five physical checkpoints on disk were verified via SHA-256 (`Get-FileHash`) and model registry configuration (`backend/app/core/model_registry.py`):

| # | Model ID | Architecture | Disk Checkpoint Path | Verified SHA-256 | Output Dimensions | Supported Panel & Ordering | Preprocessing Config | Operating Thresholds & Calibration |
|---|---|---|---|---|---|---|---|---|
| 1 | `lungvision_phase7_msd121_224_direct` | `Phase7MultiScaleDenseNet121` (8,071,942 params) | `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth` | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` | 6 decoupled heads | `Cardiomegaly`, `Edema`, `Consolidation`, `Pneumonia`, `Atelectasis`, `Pneumothorax` | RGB `224x224` Bilinear direct resize, ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` | Raw sigmoid thresholded against `threshold_profiles.json` (`nih_chestxray14`: `0.87, 0.94, 0.79, 0.55, 0.67, 0.77`; `stanford_chexpert` Youden; `unknown` unvalidated `0.50`); per-class temperature vector available in `calibration.py` (`Macro AUROC 0.8197` NIH val) |
| 2 | `lungvision_phase10a_msd121_224_direct` | `Phase7MultiScaleDenseNet121` (8,071,942 params) | `models/multiscale_densenet121/phase10A_best.pth` | `cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e` | 6 decoupled heads | `Cardiomegaly`, `Edema`, `Consolidation`, `Pneumonia`, `Atelectasis`, `Pneumothorax` | RGB `224x224` Bilinear direct resize, ImageNet mean/std | Cohort thresholded (`nih_chestxray14` / `stanford_chexpert` or unvalidated `0.50` on `unknown`); uncalibrated sigmoid (`Macro AUROC 0.9522` pooled NIH+CheXpert val) |
| 3 | `densenet121_nih_6disease` | `DenseNet121` (6,959,750 params) | `models/densenet121/densenet121_nih_best.pth` | `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af` | `nn.Linear(1024, 6)` | `Cardiomegaly`, `Edema`, `Consolidation`, `Pneumonia`, `Atelectasis`, `Pneumothorax` | RGB `224x224` Bilinear resize, ImageNet mean/std (`preprocessing.py`) | NIH Youden legacy thresholds (`0.9502, 0.8770, 0.7329, 0.7529, 0.7495, 0.5825`) or `0.50` (`unknown`); uncalibrated sigmoid (`Macro AUROC 0.8206` NIH held-out) |
| 4 | `original_resnet18` | `ResNet18` (11,177,025 params) | `models/resnet18/original_resnet18.pth` | `a293bd9e441b2713e62b7de208611bf7cc97676ea1291ce2818ff3a497528b2f` | `nn.Linear(512, 1)` | Binary (`Normal` / `Abnormal`) — **excluded from disease voting** | RGB `224x224` Bilinear resize, ImageNet mean/std | Locked IN-CXR 90%-sensitivity threshold `0.1764627248048782` (`Val AUC 0.9332`) |
| 5 | `blur_augmented_resnet18` | `ResNet18` (11,177,025 params) | `models/resnet18/blur_augmented_resnet18.pth` | `7d8634454d1ac0dfa2c2dbc8d0b08155512fb52b65c9db5a9171a5b59c7d3f24` | `nn.Linear(512, 1)` | Binary (`Normal` / `Abnormal`) — **excluded from disease voting** | RGB `224x224` Bilinear resize, ImageNet mean/std | Locked IN-CXR 90%-sensitivity threshold `0.187923327088356` (`Val AUC 0.9380`) |

---

## 2. Existing Prediction Workflow & Integration Points

1. **Upload & Validation:** `POST /api/v1/xray/orchestrate` (`backend/app/api/v1/xray.py`) invokes `validate_image_file()` (`backend/app/core/security.py`, 20 MB cap, `.png/.jpg/.jpeg/.webp` magic-byte check) before calling `model_orchestrator.orchestrate()`.
2. **Quality Screening & Orchestration:** `ModelOrchestrator.orchestrate()` (`backend/app/services/model_orchestrator.py`) validates image contrast/signal via `quality_checker.evaluate()`, runs the 3 multi-label classifiers + 2 binary ResNet-18 classifiers sequentially in fault-isolated `try/except` blocks, generates per-model Grad-CAMs when requested, and delegates aggregation to `ConsensusEngine`.
3. **Aggregation & Capability Registry:** `ConsensusEngine.compute_consensus()` (`backend/app/services/consensus_engine.py`) filters disease denominators strictly to succeeded eligible multi-label models (`3` max), prevents ResNet-18 binary classifiers from voting on individual diseases, determines the 3-state overall verdict (`abnormal`, `no_abnormal_pattern`, `inconclusive`), and omits all 8 unsupported labels (`excluded_capabilities`).
4. **Explanations, UI & History:** Static medically reviewed prose (`backend/app/core/disease_catalog.py` & `frontend/src/data/diseaseCatalog.ts`) powers `ScreeningResultHeader`, `DetectedFindingsSection`, `AdvancedModelAnalysis`, `PrintableScreeningReport`, and Zustand session persistence (`useHistoryStore.ts`).
5. **Hybrid Integration Extension Points:** Wrap/extend execution in an async hybrid orchestration layer (`backend/services/hybrid_evidence/` + `backend/services/clinical_ai/` + `/api/v1/hybrid/*` endpoints) without modifying existing ML checkpoints, preprocessing transforms, or validated threshold profiles.

---

## 3. Baseline Test & Build Run (Recorded Prior to Hybrid Edits)

### 3.1 Backend Test Suite (`python -m pytest`)
- **Collection Constraint Observed:** `backend/tests/test_phase8_2_dataset_provenance.py` (`4` test functions) failed collection with `ImportError: DLL load failed while importing aggregations` (Windows Application Control policy blocking `pandas._libs.window.aggregations`).
- **Runnable Backend Suite (`--ignore=backend/tests/test_phase8_2_dataset_provenance.py`):**
  - **Collected / Executed:** **`471` tests**
  - **Passed:** **`465` passed**
  - **Failed:** **`6` failed** (pre-existing legacy Phase 6/7/9.4/9.7.1 `PredictionEngine.predict()` callers expecting NIH `0.87` cutoff / uppercase `"RESEARCH USE ONLY"` disclaimer rather than Phase 10D `unknown` `0.50` cutoff / 3.1 wording):
    - `test_forensic_regression.py::test_returned_thresholds_equal_applied_thresholds`
    - `test_forensic_regression.py::test_bug002_flag_uses_is_positive_from_prediction_engine`
    - `test_phase6_failure_audit.py::test_phase6_six_test_images_reproducibility`
    - `test_phase7_model_integration.py::test_prediction_engine_inference_and_uncertainty`
    - `test_phase9_4_independent_audit.py::test_prediction_engine_safety_disclaimers`
    - `test_phase9_7_1_audit.py::TestPhase971RegressionSuite::test_api_output_labels_and_schema_conformance`
  - **Skipped:** `0`
  - **Warnings:** `44` deprecation warnings (`pydicom.pixel_data_handlers`, `FileDataset` flags, Starlette `HTTP_422_UNPROCESSABLE_ENTITY`)
  - **Execution Time:** `85.82s`

### 3.2 Frontend Vitest Suite (`npm --prefix frontend test`)
- **Total Files / Tests:** **`19` files, `59` tests**
- **Passed:** **`15` files, `52` tests** (all X-ray, ConsensusMatrixView, Explainability, History, Research, and Component suites passed `30/30` in targeted X-ray run + remaining passing feature suites)
- **Failed:** **`4` files, `7` failed** (pre-existing 3.0 text expectations in unmodified non-Xray suites: `tests/App.test.tsx`, `tests/features/CTExplorerPage.test.tsx` [4 tests], `tests/features/DashboardPage.test.tsx`, `tests/features/DualViewXRayPage.test.tsx`)
- **Skipped:** `0`

### 3.3 Frontend Build (`npm --prefix frontend run build`)
- **`tsc && vite build`:** Passed (`0` TypeScript or bundler errors, `2107` modules transformed in `15.16s`).
