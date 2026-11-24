# LUNGVISION AI 3.1.2 — PHASE 0 PREDICTION UX & RESULT ARCHITECTURE BASELINE AUDIT

**Audit Date:** 2026-11-25  
**Target Release:** 3.1.2 (Clinical Prediction UX Modernization)  
**Branch:** `feature/lungvision-ai-3.1.2-model-capability-consensus` (base commit `d6e7f24`)  
**Methodology:** Direct code inspection + live Python orchestrator execution across real radiographs (`frontend/public/samples/sample_frontal.png`, `sample data/*.png`) + screenshot inspection (`reports/lungvision3/modernization312/screenshots/`).

---

## 1. Executive Summary of Current State

Commit `d6e7f24` resolved the 14-disease synthetic `Not Evaluated` row defect by filtering `ConsensusEngine` and `ConsensusMatrixView.tsx` down to the **6 genuinely evaluated diseases**. However, inspecting the running code and UI screenshots (`03_xray_analyzed_patient_view.png`, `04_xray_analyzed_doctor_view.png`) reveals critical **clinical UX, decision-logic, and presentation defects**:

1. **Contradictory / Unsafe "Normal" Determination:** On `sample_frontal.png`, both calibrated binary Normal/Abnormal models (`original_resnet18` = 0.5491 vs τ=0.1765; `blur_augmented_resnet18` = 0.9025 vs τ=0.1879) vote **Abnormal (`2/2 Abnormal`)**, yet `ConsensusEngine` ignores them and emits `"NORMAL: Unanimous Multi-Model Negative Concurrence"`, and Patient View displays `"The heart size, lung fields, and pleural spaces appear normal"`.
2. **Fabricated Probability Metric:** `ConsensusEngine` computes `normal_study_probability = 1.0 - max_prob_overall` (capped to `[0.02, 0.98]`), and `ConsensusMatrixView.tsx` displays it prominently as `"Estimated Normal Probability: 66.7%"` with a progress bar.
3. **Failure-to-Normal Hazard:** When `ConsensusEngine.compute_consensus({})` receives zero active models (`0` succeeded), it still outputs `"NORMAL: Unanimous Multi-Model Negative Concurrence"` instead of an inconclusive status.
4. **Silently Bypassed Image Quality Gate:** `model_orchestrator.py` calls `quality_checker.check_bytes(image_bytes)`, which raises `AttributeError: 'ImageQualityChecker' object has no attribute 'check_bytes'` on every request, silently skipping quality checks (`image_quality = None`).
5. **Technical Overload First (Inverted Information Hierarchy):** Immediately after inference, the UI displays all 6 evaluated pathologies (including negatives), raw mean activation bars, individual model probability/threshold badges, `"NORMAL: Unanimous Multi-Model Negative Concurrence"`, raw `MULTI-MODEL SYNTHESIS REPORT` monospace dumps, and `66.7% Estimated Normal Probability`, rather than leading with clear clinical screening results and progressive `"Load More Details ↓"` disclosure.
6. **Model Label Truncation & Disconnected Components:** `c.model_name.split(' ')[0]` renders `"Phase"` for both Phase 7 and Phase 10A. Meanwhile `PatientFriendlyXRayView.tsx` and `DoctorResearcherXRayView.tsx` are disconnected legacy views not wired to `/xray`, Grad-CAM is never requested (`generateCam=false`) or rendered on the active `/xray` view, and `Print Report` calls bare `window.print()` with zero print stylesheet or structured medical report formatting.

---

## 2. Phase 0 Audit Findings (All 10 Investigation Points)

### 2.1 How the Overall Normal/Abnormal Result Is Currently Calculated
In `backend/app/services/consensus_engine.py` (lines 258–296):
- Binary Normal/Abnormal votes (`binary_abnormal_votes`, `binary_total_votes`) are counted in lines 259–265 and inserted only as a text line inside `doctor_technical_summary`.
- `overall_clinical_status` and `patient_friendly_summary` **ignore** binary votes completely and branch exclusively on multi-label consensus counts:
  - `primary_findings` present (`agreement >= 0.66`) -> `"ALERT: {N} Primary Consensus Pathology Detected"`
  - `additional_findings` or `disagreements` present (`0 < agreement < 0.66`) -> `"REVIEW: {N} Borderline / Split Finding(s)"`
  - Otherwise -> `"NORMAL: Unanimous Multi-Model Negative Concurrence"` (and `"The heart size, lung fields, and pleural spaces appear normal..."`)
- This creates two dangerous failure modes:
  1. When `original_resnet18` and `blur_augmented_resnet18` detect `Abnormal` (`2/2 Abnormal` on `sample_frontal.png` and `sample data/0002182_003.png`) while the 6 multi-label diseases are below threshold, the UI reports **"Normal Screening"**.
  2. When all models fail (`0` succeeded), it still defaults to **"NORMAL"**.

### 2.2 Models Supporting Binary Normal/Abnormal Classification
Verified on disk (`models/resnet18/`):
1. `original_resnet18` — `ResNet18` (`fc: Linear(512, 1)`), 11,177,025 params (`11,176,512` listed in orchestrator tuple), SHA-256 `a293bd9e441b2713e62b7de208611bf7cc97676ea1291ce2818ff3a497528b2f`, locked threshold `0.1764627248048782` (90.0% sensitivity, 79.5% specificity on IN-CXR, Val AUC `0.9332`).
2. `blur_augmented_resnet18` — `ResNet18` (`fc: Linear(512, 1)`), 11,177,025 params, SHA-256 `7d8634454d1ac0dfa2c2dbc8d0b08155512fb52b65c9db5a9171a5b59c7d3f24`, locked threshold `0.187923327088356` (90.0% sensitivity, 82.2% specificity on IN-CXR, Val AUC `0.9380`).
- **Audit Note:** `backend/app/core/model_registry.py` lines 27–28 contain outdated SHA constants (`b7a0fba...` and `3c3182...`) also copied into frontend `XrayPage.tsx`, whereas `registry_service.py`, `xray_service.py`, and actual disk checkpoints match `a293bd9e...` and `7d863445...`.

### 2.3 Models Supporting Individual Disease Classification
Verified on disk:
1. `lungvision_phase7_msd121_224_direct` — `Phase7MultiScaleDenseNet121` (`8,071,942` params, SHA-256 `7dc735ee...`, 6 decoupled heads).
2. `lungvision_phase10a_msd121_224_direct` — `Phase7MultiScaleDenseNet121` (`8,071,942` params, SHA-256 `cbea088f...`, 6 decoupled heads).
3. `densenet121_nih_6disease` — `DenseNet121` (`6,959,750` params computed vs `6,960,006` in registry metrics, SHA-256 `8d3690cd...`, `nn.Linear(1024, 6)`).

### 2.4 Diseases Genuinely Supported
- **Supported (6):** `Cardiomegaly`, `Edema`, `Consolidation`, `Pneumonia`, `Atelectasis`, `Pneumothorax`.
- **Unsupported (8):** `Infiltration`, `Effusion`, `Nodule`, `Mass`, `Emphysema`, `Fibrosis`, `Pleural_Thickening`, `Hernia` (0 model heads across all checkpoints).

### 2.5 How Disease-Specific Thresholds Are Applied
- Governed by `ThresholdManager.resolve_profile(model_id, image_source, operating_point)` (`models/threshold_profiles.json` + `backend/app/inference/threshold_manager.py`):
  - **`image_source="unknown"` (default in `XrayPage.tsx`):** Applies flat `0.50` unvalidated reference cutoff for all 6 diseases across Phase 7, Phase 10A, and DenseNet121 with `is_source_validated=False`. In `prediction_engine.py`, `is_above_threshold = (p >= 0.50)` while `is_positive = False` and `classification_status = "UNVALIDATED_THRESHOLD_REFERENCE"`. However, `xray_service.py` sets `experimental_flag = is_above` and `consensus_engine.py` uses `is_above_threshold` for positive voting.
  - **`image_source="nih_chestxray14"`:**
    - Phase 7 (`phase7_nih_f1_optimal`): `Cardiomegaly 0.87`, `Edema 0.94`, `Consolidation 0.79`, `Pneumonia 0.55`, `Atelectasis 0.67`, `Pneumothorax 0.77`.
    - Phase 10A (`phase10a_pooled_f1_optimal`): uses the same `[0.87, 0.94, 0.79, 0.55, 0.67, 0.77]` thresholds in `threshold_profiles.json` (whereas `model_registry.py` lists `0.50` under `operating_point_A_f1_optimal`; `xray_service.py` uses `threshold_manager` `profile.disease_thresholds`).
    - DenseNet121 (`densenet121_legacy_nih_default`): `0.9502, 0.8770, 0.7329, 0.7529, 0.7495, 0.5825`.
  - **`image_source="stanford_chexpert"`:** Phase 7 Youden transfer (`0.3750, 0.0790, 0.3162, 0.1126, 0.4114, 0.2410`), Phase 10A pooled F1-optimal (or high-sensitivity `0.35, 0.30, 0.40, 0.30, 0.45, 0.40`).
  - **Binary ResNet-18:** Always applies IN-CXR 90%-sensitivity thresholds (`0.1765`, `0.1879`).

### 2.6 How Consensus Is Calculated
- `ConsensusEngine` filters `model_results` to `status == "SUCCESS"`, non-empty `predictions`, `is_consensus_eligible == True`, and `model_type == "MULTILABEL_DISEASE_CLASSIFIER"`.
- Binary ResNet-18 models are excluded from per-disease denominators (`eligible_models_count`).
- For each disease evaluated by $\ge 1$ eligible model:
  - `positive_models_count` = models where `is_above_threshold` is True.
  - `agreement_score = positive_models_count / eligible_models_count`.
  - `mean_probability` = arithmetic mean of raw model probabilities (computed for display only, not used for voting).
  - Status assignment: `PRIMARY_CONSENSUS` ($\ge 0.66$), `CONCURRENCE_NEGATIVE` ($= 0$), `ADDITIONAL_FINDINGS` ($0 < \text{ag} < 0.66$ and $\max p \ge 0.60$), `DISAGREEMENT` (otherwise).

### 2.7 Whether Probabilities Are Calibrated
- **Multi-Label Classification & Thresholding:** `prediction_engine.py` and `xray_service.py` compute raw sigmoid probabilities ($\sigma(z)$) for `findings[d]["probability"]`, and compare raw sigmoid against threshold profiles tuned on validation cohorts.
- **Post-Hoc Temperature Scaling:** `calibration.py` stores per-class temperatures validated for Phase 7 on NIH (`PHASE7_PER_CLASS_TEMPERATURES`: Cardiomegaly `1.5219`, Edema `1.3017`, Consolidation `1.3429`, Pneumonia `0.8307`, Atelectasis `1.4699`, Pneumothorax `1.0028`). `xray_service.py` populates `calibrated_probabilities` using Phase 7 temperatures for both Phase 7 and Phase 10A (Phase 10A has no separate fitted temperature vector), and echoes raw probabilities as `calibrated_probabilities` for DenseNet121.
- **Orchestrator Response:** Currently exposes only raw probabilities inside `model_results[m].predictions`, omitted from consensus calibration metadata.
- **ResNet-18 Binary:** Outputs uncalibrated sigmoid probabilities with threshold-calibrated ROC operating points (`90%` sensitivity).

### 2.8 What Results Are Actually Returned by the Backend
`POST /api/v1/xray/orchestrate` returns `XRayOrchestrationResponse`:
- Top-level: `request_id`, `total_latency_ms`, `models_executed`, `models_succeeded`, `models_failed`, `model_summary`, `evaluated_diseases`, `excluded_capabilities`.
- `model_results`: per-model `status`, `latency_ms`, `model_type`, `is_consensus_eligible`, `supported_diseases`, `predictions` (for multi-label), `binary_classification` / `binary_probability` (for binary), `thresholds`, `error`, `gradcam` (present only on Phase 7 when `generate_cam=True`).
- `consensus_matrix`: 6 evaluated `DiseaseConsensusItem` records.
- `summary`: `StudyConsensusSummary` (`primary_consensus_findings`, `additional_findings`, `disagreements`, `concurrence_negatives`, `normal_study_probability`, `overall_clinical_status`, `patient_friendly_summary`, `doctor_technical_summary`).
- `image_quality`: Currently `None` due to `quality_checker.check_bytes` AttributeError in `model_orchestrator.py`.

### 2.9 Existing Disease Descriptions
- `backend/app/services/consensus_engine.py`: `DISEASE_METADATA` (one-line clinical definition, anatomical system, severity tag for all 14 diseases).
- `frontend/src/types/explainability.ts`: `DISEASE_CLINICAL_PROFILES` (`name`, `patientFriendlyName`, `whatItIs`, `clinicalMeaning`, `modelScoreMeaning`, `thresholdMeaning`, `diagnosticCaveat`, `radiographicSigns`, `calibratedThreshold`) for the 6 supported diseases, plus `MEDICAL_GLOSSARY`.
- Currently **not structured around** the 3-heading patient-understandable format (`What it means`, `Why it matters`, `AI screening interpretation`) or unified across backend & frontend.

### 2.10 Hardcoded UI Parts
- `XrayPage.tsx`: `REGISTERED_MODELS` array (hardcodes 5 model specs & outdated ResNet18 SHA-256 strings in left sidebar accordion instead of reading from backend response); hardcoded `Evaluating with 5 Deep Neural Networks...`; hardcoded `'5 Models Active'`; duplicates Patient/Doctor toggle with Navbar and `ConsensusMatrixView`.
- `ConsensusMatrixView.tsx`:
  - Renders `Estimated Normal Probability` card unconditionally.
  - Renders all 6 pathologies upfront regardless of whether any finding crossed threshold.
  - Hardcodes `c.model_name.split(' ')[0]` (collapsing Phase 7 & Phase 10A to `"Phase"`).
  - Hardcodes `Level 3: Research Architecture Lineage & Model Execution Telemetry` instead of `Advanced Model Analysis` with per-model probability/threshold breakdown, calibration provenance, consensus votes, and Grad-CAM explainability.
  - `Print Report` invokes raw `window.print()` with zero `@media print` CSS or clinical report layout, printing navigation chrome alongside partial UI state.
  - `PatientFriendlyXRayView.tsx` and `DoctorResearcherXRayView.tsx` are orphaned components from an earlier iteration.

---

## 3. Baseline Defect Summary Matrix for 3.1.2 Redesign

| Area | Current Behavior | Required Target Behavior |
|---|---|---|
| Information Hierarchy | Technical matrix + 6 rows + `Estimated Normal Probability` + raw synthesis immediately | 1. Overall Screening Result (`Chest X-ray Analysis`) -> 2. Detected Screening Findings -> 3. `Load More Details ↓` / `Hide Details ↑` -> 4. Detailed Explanations -> 5. `Advanced Model Analysis` (collapsed) |
| Overall Screening Decision | Ignores Binary ResNet-18 `Abnormal`, fabricates `66.7%` normal probability, defaults to `NORMAL` on 0 models | Validated 3-state screening (`abnormal`, `no_abnormal_pattern`, `inconclusive`); preserves binary 90%-sens thresholds & multi-label thresholds; never averages or hides binary abnormal signals |
| Quality Check | Silently crashes (`check_bytes` missing) | Uses `quality_checker.evaluate()`; insufficient quality -> `inconclusive` |
| Findings Display | Shows all 6 conditions upfront (mostly negative rows) | Shows ONLY positive evaluated findings exceeding configured thresholds; explicit distinct wording for binary abnormal with no specific disease match vs no high-confidence finding |
| Explanations | Separate modal only; generic prose | Centralized medically reviewed catalogue (`What it means`, `Why it matters`, `AI screening interpretation`, `Important limitations`) revealed strictly via `Load More Details ↓` |
| Advanced Analysis & Grad-CAM | Not wired to active view; Grad-CAM never requested/shown in `/xray` | Dedicated collapsed `Advanced Model Analysis` with model probabilities/thresholds/calibration/failure provenance, consensus votes, and real model-specific Grad-CAMs |
| Printable Report | Raw `window.print()` dumps whole web chrome | Dedicated `@media print` Clinical Screening Report matching exact inference payload (+ Technical Appendix for Doctor/Researcher Mode) |
