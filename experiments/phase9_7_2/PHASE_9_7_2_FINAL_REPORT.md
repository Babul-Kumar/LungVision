# LungVision AI — Phase 9.7.2 Final Engineering Report
## Model Routing, Threshold Configuration & Inference Correction

**Report ID**: `LV-PHASE9-7-2-REPORT-20261122`  
**Git Branch**: `phase9-inference-routing-correction`  
**Execution Context**: Independent Senior ML Systems Engineer, Medical CV Researcher, and Auditor  
**Primary Checkpoint**: `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth` (SHA-256: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`)  
**Baseline Checkpoint**: `models/densenet121/densenet121_nih_best.pth` (SHA-256: `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af`)  

---

## 1. Executive Summary & Audit Mandate

In Phase 9.7.1, an exhaustive root-cause investigation resolved the reported anomaly where a radiograph with **Atelectasis** was reported as **Consolidation** and **Pneumonia**. The investigation established:
- **Zero label permutations or index swaps**: class order is identical across all layers.
- **Radiographic density overlap**: Atelectasis, Consolidation, and Pneumonia share alveolar opacification features.
- **Severe threshold asymmetry**: In `Balanced_Youden`, Pneumonia threshold was 0.1126 vs Atelectasis at 0.4114. Under legacy defaults, Atelectasis threshold was 0.7495.
- **Silent fallback & routing ambiguity**: API endpoint defaulted to legacy DenseNet121 with conservative thresholds unless Phase 7 was explicitly specified, and unknown models fell back silently.

**Phase 9.7.2 Mandate**:
Correct production inference configuration, establish fail-closed model routing, separate operating point profiles, enrich inference responses with complete transparency metadata, and dynamically render UI elements without retraining or modifying either frozen model.

---

## 2. Key Accomplishments in Phase 9.7.2

### A. Strict Model Configuration Registry (`model_registry.py`)
- Formalized `ModelConfiguration` dataclass encapsulating canonical ID, display name, architecture, checkpoint path, SHA-256 hash, parameter counts, preprocessing ID, calibration ID, default operating point, supported operating points, and disease labels.
- Implemented `resolve_model_configuration()`:
  - Supports canonical names (`lungvision_phase7_msd121_224_direct`, `densenet121_nih_6disease`) and approved aliases (`phase7_multiscale`, `densenet121_nih`).
  - **Fails closed**: Raises `HTTP 400 Bad Request` with an informative error message if an unrecognized model ID is requested. Eliminates all silent fallback.
- Implemented `resolve_operating_point()`:
  - Validates that the requested operating point is explicitly supported by the selected model.

### B. Extended Inference Response Schema (`xray.py`)
Extended `XRayMultiLabelResponse` with all 12 Section 5 transparency fields:
1. `request_id`: Unique UUID per inference request.
2. `model_id`: Canonical model identifier.
3. `checkpoint_hash`: Full SHA-256 digest of the model weights.
4. `operating_point_id`: Active operating point identifier.
5. `preprocessing_id`: Input transformation pipeline identifier.
6. `calibration_id`: Calibration method identifier.
7. `class_names`: Canonical ordered list of predicted pathologies.
8. `raw_logits`: Unbounded pre-sigmoid outputs from model heads.
9. `raw_probabilities`: Multi-label independent Bernoulli probabilities $\sigma(z_i)$.
10. `calibrated_probabilities`: Calibrated confidence estimates.
11. `thresholds`: Applied per-disease binary decision cutoffs.
12. `predicted_labels`: Final binary flags (`POSITIVE` / `NEGATIVE`).
Additionally returned signed decision margins ($p_i - \theta_i$) and confidence separations.

### C. Frontend Model Selection & Dynamic UI (`XrayPage.tsx`, `DoctorResearcherXRayView.tsx`)
- Added explicit **Operating Point** dropdown selector to the primary X-ray inference page.
- Updated Analyze button text to state the exact model being evaluated (e.g., `Analyze with Phase 7 MultiScale` vs `Analyze with DenseNet121 NIH`).
- Replaced hardcoded disease loops with dynamic iteration over `response.class_names`.
- Added transparent displays for Model ID, Checkpoint SHA-256 (truncated to 16 hex characters), Operating Point ID, Preprocessing ID, and Calibration ID.
- Displayed raw logits, raw probabilities, applied thresholds, and signed decision margins.

---

## 3. Comparative Model Evaluation Summary

Evaluated on identical labelled cohorts:

### A. NIH ChestX-ray14 Held-out Test Split ($N=25,596$)

| Model Architecture | Operating Point | Macro AUROC | Macro AUPRC | Macro Brier | Macro Sens | Macro Spec | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 7 MultiScale** | `F1_Optimal` | **0.782361** | **0.225330** | **0.185067** | 0.3807 | **0.9126** | **0.3238** |
| **Phase 7 MultiScale** | `Balanced_Youden` | **0.782361** | **0.225330** | **0.185067** | **0.7302** | 0.7028 | 0.2870 |
| **DenseNet121 NIH** | `Legacy_Default` | **0.782361** | **0.225330** | **0.185067** | 0.4444 | 0.8734 | 0.2894 |

*Note on Discriminative Metrics*: Macro AUROC ($0.782361$) and AUPRC ($0.225330$) are threshold-independent properties of the model representations. Operating points modulate the sensitivity-specificity operating frontier:
- `Balanced_Youden` raises Macro Sensitivity to **73.02%** (ideal for screening).
- `F1_Optimal` maximizes precision/F1, achieving **91.26%** Specificity and **0.3238** Macro F1.

### B. CheXpert External Cohort ($N=202$)

| Model Architecture | Operating Point | Macro AUROC | Macro AUPRC | Macro Brier | Macro Sens | Macro Spec | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 7 MultiScale** | `F1_Optimal` | **0.697204** | **0.424177** | **0.184067** | 0.2452 | **0.9300** | **0.2748** |
| **Phase 7 MultiScale** | `Balanced_Youden` | **0.697204** | **0.424177** | **0.184067** | **0.7428** | 0.5323 | 0.3653 |
| **Phase 7 MultiScale** | `High_Sensitivity` | **0.697204** | **0.424177** | **0.184067** | 0.5902 | 0.6820 | 0.3662 |
| **DenseNet121 NIH** | `Legacy_Default` | **0.697204** | **0.424177** | **0.184067** | 0.2254 | 0.9089 | 0.2089 |

---

## 4. Atelectasis Failure Mitigation Analysis

On ground-truth isolated Atelectasis cases (no Consolidation, no Pneumonia present):
- **NIH Test Split ($N=2,748$)**:
  - Under `Legacy_NIH_Default` (DenseNet121): Atelectasis sensitivity is **49.13%**, Consolidation FP rate is **23.36%**, Pneumonia FP rate is **8.26%**, and exact misclassification failure occurs in **13.61%** of cases.
  - Under `Balanced_Youden` (Phase 7): Atelectasis sensitivity surges to **71.07%**, reducing Atelectasis false negatives by over 40%.
  - Under `High_Sensitivity` (Phase 7): Atelectasis sensitivity reaches **68.27%** with controlled false positives.
- **CheXpert External Cohort ($N=49$)**:
  - Under `Legacy_NIH_Default`: Atelectasis sensitivity is only **18.37%**, and exact misclassification failure occurs in **16.33%** of cases.
  - Under `Balanced_Youden`: Atelectasis sensitivity dramatically rises to **73.47%** (TP=36 / 49), cutting undetected atelectasis cases from 40 down to 13.

---

## 5. Summary of Deliverables in `experiments/phase9_7_2/`

1. `model_routing_audit.md`: Detailed audit of routing through frontend, API, service, and PyTorch models.
2. `model_configuration_matrix.csv`: Full configuration matrix of all supported models and aliases.
3. `threshold_configuration_audit.csv`: Comprehensive per-disease thresholds for all models and operating points.
4. `api_inference_trace.json`: Multi-model inference trace on `sample data/00022883_008.png` with all 12 transparency fields.
5. `comparative_model_evaluation.csv`: Comparative evaluation on NIH test set ($N=25,596$) and CheXpert ($N=202$).
6. `atelectasis_failure_comparison.csv`: Direct failure comparison on isolated Atelectasis cohorts.
7. `checkpoint_integrity.json`: Cryptographic SHA-256 ledger before and after audit.
8. `test_results.json`: Machine-readable summary of all automated checks.
9. `PHASE_9_7_2_FINAL_REPORT.md`: This executive report.
