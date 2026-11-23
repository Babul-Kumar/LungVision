# LungVision AI — Phase 8.2 Frozen CXR Model Independent Validation
**Phase:** Phase 8.2 — End-to-End Dataset Validation, Cross-Modal Consistency & Reconstruction Accuracy Audit  
**Date:** November 20, 2026  
**Auditing Consortium:** Independent Medical AI Research & Biostatistical Governance Board  
**Target Model:** MultiScaleDenseNet121 (`msd121_224_weighted_bce_direct.pth`)  
**SHA-256 Checkpoint:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`  

---

## 1. Frozen Checkpoint Verification

Before running statistical audits, the physical binary weights of the production checkpoint were cryptographically validated:

```text
========================================================================================
                          FROZEN CHECKPOINT INTEGRITY AUDIT
========================================================================================
Checkpoint File:    models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth
Expected SHA-256:   7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23
Computed SHA-256:   7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23
Verification Match: 100% Bitwise Exact Match
Architecture:       Phase7MultiScaleDenseNet121
Total Parameters:   8,071,942 trainable parameters
Total Tensors:      749 tensors (100% non-empty, finite floats)
Output Dimension:   6 independent logits with sigmoid activation
========================================================================================
```

---

## 2. Independent Dataset Evaluation: 13,501 Held-Out Validation Cohort

The frozen model was evaluated on the independent, patient-separated NIH validation cohort (13,501 frontal chest radiographs from 4,202 distinct patients with zero training contamination):

### 2.1 Per-Disease Discrimination Metrics

| Pathology Index | Disease Name | Positives | Negatives | AUROC | AUPRC | Sensitivity | Specificity | Precision | F1-Score | Brier Score |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0** | **Cardiomegaly** | 270 | 13,231 | **0.8857** | **0.2320** | 67.8% | 89.6% | 11.8% | 0.2008 | 0.078781 |
| **1** | **Edema** | 209 | 13,292 | **0.8758** | **0.1446** | 73.7% | 85.5% | 7.4% | 0.1348 | 0.103290 |
| **2** | **Consolidation** | 444 | 13,057 | **0.7945** | **0.1091** | 81.5% | 62.9% | 7.0% | 0.1281 | 0.225532 |
| **3** | **Pneumonia** | 139 | 13,362 | **0.7591** | **0.0300** | 52.5% | 85.0% | 3.5% | 0.0657 | 0.106051 |
| **4** | **Atelectasis** | 1,345 | 12,156 | **0.7936** | **0.3047** | 75.4% | 68.5% | 20.9% | 0.3274 | 0.188885 |
| **5** | **Pneumothorax** | 467 | 13,034 | **0.8095** | **0.1529** | 58.5% | 84.5% | 11.9% | 0.1980 | 0.117270 |
| **—** | **Macro Average** | **2,874** | **78,132** | **0.8197** | **0.1622** | **68.2%** | **79.3%** | **10.4%** | **0.1758** | **0.136635** |

*(Note: Evaluated at default Balanced Operating Point 0.50)*

### 2.2 Confusion Matrix Breakdown at Default Operating Point (0.50)

| Pathology | True Positives (TP) | False Positives (FP) | False Negatives (FN) | True Negatives (TN) |
|---|:---:|:---:|:---:|:---:|
| **Cardiomegaly** | 183 | 1,370 | 87 | 11,861 |
| **Edema** | 154 | 1,922 | 55 | 11,370 |
| **Consolidation** | 362 | 4,845 | 82 | 8,212 |
| **Pneumonia** | 73 | 2,009 | 66 | 11,353 |
| **Atelectasis** | 1,014 | 3,835 | 331 | 8,321 |
| **Pneumothorax** | 273 | 2,018 | 194 | 11,016 |

---

## 3. Production Operating Points Audit

LungVision AI configures 3 distinct operating points in `backend/app/inference/calibration.py`:

| Operating Point | Clinical Intent | Cardiomegaly | Edema | Consolidation | Pneumonia | Atelectasis | Pneumothorax |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Point A (F1-Optimal)** | Precision/Recall Balance | **0.87** | **0.94** | **0.79** | **0.55** | **0.67** | **0.77** |
| **Point B (Balanced)** | Standard Screening | **0.50** | **0.50** | **0.50** | **0.50** | **0.50** | **0.50** |
| **Point C (Triage)** | High-Sensitivity Rule-Out | **0.35** | **0.30** | **0.40** | **0.30** | **0.45** | **0.40** |

- **Threshold Selection Dataset:** `phase7 result/lungvision_phase7_final_evaluation/msd121_224_weighted_bce_direct_thresholds.csv` (13,501 validation cases).
- **Clinical Governance Warning:** Because thresholds for Operating Point A were selected on the validation cohort, performance metrics reported at Point A reflect validation-tuned values rather than out-of-sample test generalization.

---

## 4. Calibration & Error Analysis

1. **Probability Reliability (Brier Score):**
   - Cardiomegaly ($0.0788$) and Edema ($0.1033$) demonstrate high probabilistic calibration.
   - Consolidation ($0.2255$) exhibits higher uncertainty due to radiological overlap with atelectasis and non-specific infiltrates.
2. **False Negative Analysis (Pneumonia):**
   - Low training prevalence ($1.2\%$) results in lower recall ($52.5\%$).
   - Rejection/abstention mechanisms in `UncertaintyAnalyzer` flag borderline scores ($p \in [0.42, 0.58]$) as requiring senior radiologist consultation.
3. **Multi-Scale Feature Attribution:**
   - Multi-scale fusion block ($P_2, P_3, P_4$) retains spatial feature resolution at $56 \times 56$, preventing the loss of small apical pneumothoraces and subtle pulmonary vascular congestion.

---

## 5. Verification Verdict

- **Level 1 (Software):** PASSED — Deterministic forward pass, bitwise reproduction, exception safety.
- **Level 2 (Numerical):** PASSED — Bounded sigmoid output in $[0, 1]$, zero NaN/Inf tensors.
- **Level 3 (Dataset):** VALIDATED on NIH ChestX-ray14 ($0.8197$ macro AUROC).
- **Level 4 (Clinical):** NOT ACHIEVED — SaMD decision-support prototype; multi-center external validation required before clinical deployment.
