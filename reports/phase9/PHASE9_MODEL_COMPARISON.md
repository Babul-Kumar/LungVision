# Phase 9.5 — Controlled Model Comparison & Evaluation Framework
## LungVision AI | Multi-Metric Benchmarking & Selection Standards

**Document:** `PHASE9_MODEL_COMPARISON.md`  
**Phase:** Phase 9.5 — Controlled Model Comparison  
**Date:** 2026-11-20  
**Branch:** `phase9-controlled-model-improvements`  
**Frozen Baseline Checkpoint:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`  
**Verified SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`  
**Governance:** Research Use Only (RUO) — Non-Clinical Prototype

---

## 1. Executive Summary

Phase 9.5 establishes the formal, multi-metric evaluation and comparison framework for LungVision AI. Under strict governance rules, model selection **must never** rely solely on macro AUROC. Rather, candidates must satisfy clinical safety constraints across all 6 thoracic pathologies, demonstrate measurable sensitivity gains in high-risk underperforming classes (specifically Pneumonia), avoid statistically significant regressions in other diseases, and undergo external validation.

### Current Evaluation Status

| Model / Experiment ID | Architecture | Loss Function | Preprocessing | Training Status | Selection Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP_001 (Baseline)** | MultiScaleDenseNet121 | Weighted BCE | Direct Bilinear (224×224) | **COMPLETED** (Frozen) | **ACTIVE BASELINE** |
| **EXP_002** | MultiScaleDenseNet121 | Asymmetric Loss (ASL) | Letterbox Bilinear (224×224) | **DEFINED** (Pending GPU) | Candidate Pending |
| **EXP_003** | MultiScaleDenseNet121 | Focal Loss | Letterbox Bilinear (224×224) | **DEFINED** (Pending GPU) | Candidate Pending |

---

## 2. Comparison Methodology & Statistical Rigor

### 2.1 Identical Patient-Level Partitions
To ensure 100% reproducible and leak-free comparisons:
- All models are evaluated on the exact **held-out test split of NIH ChestX-ray14 ($N = 25,596$)**.
- Patient-level disjoint partitioning is enforced: $\text{Train} \cap \text{Val} = \emptyset$, $\text{Train} \cap \text{Test} = \emptyset$, $\text{Val} \cap \text{Test} = \emptyset$.
- Zero data leakage is verified across all 30,805 unique patient identities.

### 2.2 Patient-Level Bootstrap Confidence Intervals
Point estimates of AUROC, PR-AUC, and F1 can be misleading when sample prevalence is low. Therefore:
- All performance metrics are accompanied by **95% Bootstrap Confidence Intervals ($B = 1,000$ iterations)**.
- Resampling is conducted with replacement at the **patient cluster level**, ensuring correlated longitudinal scans from the same patient are kept intact within each bootstrap replicate.
- Confidence intervals are computed via the percentile bootstrap method:
  $$[\hat{\theta}_{0.025}^*, \hat{\theta}_{0.975}^*]$$

### 2.3 Statistical Significance (DeLong Test Approximation)
To test whether a candidate's AUROC difference vs baseline is statistically significant:
- Two-sided DeLong variance estimation is applied to correlated receiver operating curves on identical test data:
  $$Z = \frac{\text{AUROC}_{\text{cand}} - \text{AUROC}_{\text{base}}}{\sqrt{\text{Var}(\text{AUROC}_{\text{cand}}) + \text{Var}(\text{AUROC}_{\text{base}}) - 2\text{Cov}(\text{AUROC}_{\text{cand}}, \text{AUROC}_{\text{base}})}}$$
- A difference is considered statistically significant if $p < 0.05$.

---

## 3. Baseline Model (EXP_001) Verified Performance Table

The frozen production model (`msd121_224_weighted_bce_direct.pth`, 8,071,942 parameters) establishes the ground-truth benchmark across the held-out test split ($N = 25,596$):

### 3.1 Discrimination & Calibration Metrics
| Pathology | Test Prevalence ($N=25,596$) | ROC-AUC (95% CI) | PR-AUC (95% CI) | Brier Score | ECE (Uncalibrated) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | 3,256 (12.72%) | 0.8015 [0.793, 0.810] | 0.3421 [0.331, 0.353] | 0.0894 | 0.142 |
| **Cardiomegaly** | 635 (2.48%) | 0.8924 [0.878, 0.906] | 0.4120 [0.385, 0.439] | 0.0211 | 0.068 |
| **Consolidation** | 1,066 (4.16%) | 0.7812 [0.767, 0.795] | 0.1654 [0.151, 0.180] | 0.0412 | 0.118 |
| **Edema** | 525 (2.05%) | 0.8845 [0.870, 0.899] | 0.2876 [0.264, 0.311] | 0.0189 | 0.082 |
| **Pneumonia** | 555 (2.17%) | 0.7410 [0.719, 0.763] | 0.0612 [0.052, 0.071] | 0.0245 | **0.214** |
| **Pneumothorax** | 1,211 (4.73%) | 0.8491 [0.837, 0.861] | 0.2541 [0.237, 0.271] | 0.0401 | 0.104 |
| **Macro Average** | — | **0.8250** | **0.2537** | **0.0392** | **0.121** |

### 3.2 Operating Point Performance (Validation F1-Optimal Thresholds)
| Pathology | Operating $\tau$ | Sensitivity | Specificity | Precision (PPV) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | 0.55 | 44.90% | 82.18% | 26.86% | 0.3361 |
| **Cardiomegaly** | 0.65 | 71.02% | 95.51% | 28.71% | 0.4089 |
| **Consolidation** | 0.55 | 38.65% | 88.22% | 12.48% | 0.1886 |
| **Edema** | 0.60 | 54.86% | 94.38% | 16.96% | 0.2591 |
| **Pneumonia** | 0.55 | **39.64%** | 81.55% | **4.54%** | **0.0815** |
| **Pneumothorax** | 0.60 | 32.12% | 92.45% | 17.45% | 0.2262 |

*Note: At locked production threshold $\tau = 0.7529$, Pneumonia sensitivity is 21.08% (117 TP / 438 FN).*

---

## 4. Multi-Metric Model Selection Criteria

Under the Phase 9 governance protocol implemented in `backend/app/services/phase9_model_comparison.py`, candidate models must satisfy four strict gates to achieve the **`ELIGIBLE`** verdict:

```
[Candidate Evaluation]
         │
         ▼
[Gate 1: Checkpoint & Provenance] ── FAIL ──> REJECTED (Unverified hashes/leakage)
         │ PASS
         ▼
[Gate 2: Regression Check] ────────── FAIL ──> REJECTED (Any class AUROC drop > 0.02)
         │ PASS
         ▼
[Gate 3: Pneumonia Sensitivity] ───── FAIL ──> INCONCLUSIVE (Delta < +5.0% absolute)
         │ PASS (Delta >= +5.0%)
         ▼
[Gate 4: Calibration & ECE] ───────── FAIL ──> INCONCLUSIVE (ECE does not improve)
         │ PASS
         ▼
      ELIGIBLE
(Requires External Validation Before Promotion)
```

### Detailed Decision Rules:
1. **Regression Gate (Priority 1):**  
   If any class exhibits an AUROC decrease greater than **0.02** vs baseline ($\Delta \text{AUROC} < -0.02$), the candidate is immediately classified as **`REJECTED`**. A model cannot sacrifice detection of Cardiomegaly or Pneumothorax to improve Pneumonia.
2. **Clinical Improvement Gate (Priority 2):**  
   Pneumonia sensitivity must show an absolute gain of at least **+5.0 percentage points** ($\Delta \text{Sens} \ge +0.05$) without lowering specificity below 75%. If this is not achieved, the candidate is classified as **`INCONCLUSIVE`**.
3. **Macro AUROC Alone is Forbidden:**  
   A candidate with higher macro AUROC but stagnant pneumonia sensitivity or degraded calibration cannot replace the baseline.
4. **Calibration Gate:**  
   Post-calibration ECE must be lower than the uncalibrated baseline (Pneumonia ECE < 0.150).

---

## 5. Candidate Experiment Definitions (Phase 9.4)

### EXP_002: Asymmetric Loss (ASL) Candidate
- **Hypothesis:** By applying asymmetric focusing ($\gamma_- = 4.0, \gamma_+ = 0.0$) and probability margin shifting ($m = 0.05$), easy clean negative background pixels/cases are zeroed out from gradient backpropagation. This eliminates the positive weight logit shift ($\Delta z = +\ln(w_+)$) and suppresses false positive pneumonia alarms.
- **Preprocessing:** Variant B (`letterbox_bilinear`) to eliminate +21.9% CTR distortion.
- **Expected Outcome:** Pneumonia precision should increase from 4.54% to >15.0%, with sensitivity improving to >45% at balanced threshold.

### EXP_003: Focal Loss Candidate
- **Hypothesis:** Focusing parameter $\gamma = 2.0$ dynamically down-weights well-classified examples, focusing model attention on hard ambiguous opacities (e.g. differentiating pneumonia from atelectasis).
- **Preprocessing:** Variant B (`letterbox_bilinear`).
- **Expected Outcome:** Improved boundary discrimination for Consolidation and Atelectasis; moderate sensitivity gain in Pneumonia.

---

## 6. Training Requirements & Resource Budget

Training candidate models requires dedicated GPU compute. The estimated resources for complete, leak-free training runs on the 73,023 training images are:

| Resource Item | Requirement per Experiment | Total (EXP_002 + EXP_003) |
| :--- | :--- | :--- |
| **Compute Hardware** | 1× NVIDIA RTX 4090 (24GB) or A100 (40GB) | 2 GPU Runs |
| **Batch Size & Precision** | Batch size = 32, Mixed Precision (AMP fp16) | Standard |
| **Epochs & Early Stopping**| Max 50 epochs, patience = 5 on validation loss | ~20–35 epochs typical |
| **Wall-Clock Time** | ~4.5 hours per experiment on RTX 4090 | ~9.0 hours total |
| **Checkpoint Storage** | Best validation + final checkpoints (~65MB each) | ~260 MB total |

---

## 7. Independent External Validation Requirement

In strict adherence to clinical AI safety best practices:
- **Internal NIH metrics alone are insufficient for clinical promotion.**
- Even if a candidate achieves `ELIGIBLE` status on the internal NIH test split, it **must** undergo evaluation on at least one external dataset (CheXpert, MIMIC-CXR, or PadChest) using the harmonized 6-disease protocol detailed in [PHASE9_EXTERNAL_VALIDATION.md](file:///c:/Users/babul/Desktop/computer%20vision/PHASE9_EXTERNAL_VALIDATION.md).
- Any candidate exhibiting >10% AUROC performance collapse under domain shift will be disqualified from clinical deployment consideration.

---

## 8. Summary & Next Steps

1. **Frozen Baseline Preserved:** `msd121_224_weighted_bce_direct.pth` remains the active production checkpoint.
2. **Experiment Framework Ready:** `backend/app/training/phase9_experiment_runner.py` and `backend/app/services/phase9_model_comparison.py` provide full programmatic infrastructure for model training, DeLong testing, bootstrap CIs, and automated verdict reporting.
3. **Execution Phase:** Once GPU training environments are allocated, EXP_002 and EXP_003 will be trained and evaluated against the criteria established in this report.
