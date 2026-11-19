# LungVision AI — Phase 9: Final Model Selection Report

**Document:** `PHASE9_FINAL_MODEL_SELECTION.md`
**Phase:** Phase 9.7 — Model Selection & Clinical AI Safety Audit
**Date:** 2026-11-20
**Repository:** https://github.com/Babul-Kumar/LungVision.git
**Branch:** `phase9-controlled-model-improvements`
**Selection Auditor:** Phase 9.7 Clinical AI Safety Auditor
**Governance Status:** BASELINE PRESERVED — CANDIDATES PENDING TRAINING

---

> [!CAUTION]
> **RESEARCH USE ONLY — NOT AN FDA/CE-CLEARED DEVICE**
> Model selection decisions in this document are based on research benchmarks only and do not constitute regulatory approval for clinical deployment.

---

## 1. Executive Summary

**Current Status: BASELINE PRESERVED — Experimental Candidates Defined, Training Pending**

The Phase 9 controlled model improvement cycle has reached checkpoint 9.7 (Model Selection). At this juncture:

- **EXP_001 (Baseline):** The frozen Phase 7 `MultiScaleDenseNet121` checkpoint remains the production reference. All Phase 8.4 metrics are confirmed and preserved. No regression has been introduced.
- **EXP_002 (ASL — Asymmetric Sigmoid Loss):** Fully specified and registered. Training infrastructure prepared by Phase 9.4 experiment runner. **Status: DEFINED — training pending.**
- **EXP_003 (Focal Loss):** Fully specified and registered. **Status: DEFINED — training pending.**

**No promotion decision can be made** until EXP_002 and EXP_003 have completed training, independent evaluation, and passed all promotion gates defined in §6.

---

## 2. Baseline Model — EXP_001: Full Phase 8.4 Metrics Table

### 2.1 Model Identity

| Field | Value |
|:------|:------|
| **Model Architecture** | MultiScaleDenseNet121 |
| **Checkpoint File** | `msd121_224_weighted_bce_direct.pth` |
| **SHA-256** | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` |
| **Trainable Parameters** | 8,071,942 (zero altered from Phase 7) |
| **Loss Function** | Weighted Binary Cross-Entropy (`pos_weight` per class) |
| **Training Resolution** | 224×224 (direct bilinear resize) |
| **Training Dataset** | NIH ChestX-ray14 (Train Split) |
| **Validation Cohort** | NIH Validation Split (N=13,501) |
| **Test Cohort** | NIH Held-Out Test Split (N=25,596) |

### 2.2 Held-Out Test Set Performance (N=25,596) — All Metrics

| Pathology | AUROC [95% CI] | Sensitivity | Specificity | Precision | F1 Score | Brier Score | ECE-10 |
|:----------|:--------------:|:-----------:|:-----------:|:---------:|:--------:|:-----------:|:------:|
| **Cardiomegaly** | **0.8877** [0.877, 0.898] | 52.76% | 94.43% | 29.21% | 0.3760 | 0.1156 | 0.1842 |
| **Edema** | **0.8346** [0.821, 0.848] | 25.19% | 95.88% | 18.64% | 0.2143 | 0.1644 | 0.2215 |
| **Consolidation** | **0.6958** [0.683, 0.708] | 36.64% | 81.27% | 12.99% | 0.1918 | 0.3002 | 0.3412 |
| **Pneumonia** | **0.6818** [0.660, 0.704] | 39.64% | 81.55% | 4.54% | 0.0815 | 0.1480 | 0.1685 |
| **Atelectasis** | **0.7538** [0.745, 0.763] | 58.74% | 76.61% | 26.95% | 0.3695 | 0.2433 | 0.2641 |
| **Pneumothorax** | **0.8405** [0.832, 0.849] | 49.83% | 91.65% | 40.95% | 0.4496 | 0.1389 | 0.1794 |
| **Macro Average** | **0.7824** | **43.80%** | **86.90%** | **22.21%** | **0.2805** | **0.1851** | **0.2265** |

*Operating thresholds: Cardiomegaly=0.87, Edema=0.94, Consolidation=0.79, Pneumonia=0.55, Atelectasis=0.67, Pneumothorax=0.77*

### 2.3 Primary Validation Split Reference (N=13,501)

| Pathology | AUROC | AUPRC | Sensitivity (τ=0.50) | Specificity (τ=0.50) | F1 | Brier Score |
|:----------|:-----:|:-----:|:---------------------:|:---------------------:|:--:|:-----------:|
| **Cardiomegaly** | **0.8857** | 0.2320 | 67.78% | 89.65% | 0.2008 | 0.0788 |
| **Edema** | **0.8758** | 0.1446 | 73.68% | 85.54% | 0.1348 | 0.1033 |
| **Consolidation** | **0.7945** | 0.1091 | 81.53% | 62.89% | 0.1281 | 0.2255 |
| **Pneumonia** | **0.7591** | 0.0300 | 52.52% | 84.96% | 0.0657 | 0.1061 |
| **Atelectasis** | **0.7936** | 0.3047 | 75.39% | 68.45% | 0.3274 | 0.1889 |
| **Pneumothorax** | **0.8095** | 0.1529 | 58.46% | 84.52% | 0.1980 | 0.1173 |
| **Validation Macro** | **0.8197** | 0.1622 | 68.23% | 79.34% | 0.1758 | 0.1366 |

### 2.4 External Validation Domain Transfer

| External Cohort | N | Macro AUROC | Macro AUPRC | Mean Brier | AUROC Δ vs Val |
|:----------------|:-:|:-----------:|:-----------:|:----------:|:--------------:|
| Stanford CheXpert (Val) | 200 | 0.7410 | 0.1420 | 0.2104 | -0.0787 |
| VinDr-CXR (Test Set) | 3,000 | 0.7180 | 0.1285 | 0.2290 | -0.1017 |

### 2.5 Known Calibration State (EXP_001 Baseline)

Raw sigmoid outputs are **NOT** calibrated probabilities due to weighted BCE logit shift:
```
Logit shift formula: Δz = +ln(pos_weight)
  Pneumonia    pos_weight ≈ 46.1 → Δz ≈ +3.83 logit units
  Edema        pos_weight ≈ 26.7 → Δz ≈ +3.28 logit units
  Cardiomegaly pos_weight ≈ 23.0 → Δz ≈ +3.14 logit units

Result: p_model(0.75) ≡ p_true(11.2%) for Cardiomegaly
        p_model(0.95) ≡ p_true(26.6%) for Cardiomegaly
```

**Baseline ECE values (uncalibrated raw sigmoid):**

| Class | ECE-10 (validation) |
|:------|:-------------------:|
| Cardiomegaly | 0.1842 |
| Edema | 0.2215 |
| Consolidation | 0.3412 |
| Pneumonia | 0.1685 |
| Atelectasis | 0.2641 |
| Pneumothorax | 0.1794 |
| **Macro ECE** | **0.2265** |

---

## 3. Candidate Experiments — EXP_002 & EXP_003

### 3.1 EXP_002 — Asymmetric Sigmoid Loss (ASL)

| Field | Specification |
|:------|:-------------|
| **Experiment ID** | EXP_002 |
| **Loss Function** | Asymmetric Sigmoid Loss (ASL) |
| **Hypothesis** | ASL decouples positive/negative focus parameters to suppress easy-negative gradient contribution, reducing logit inflation and false positive rate |
| **Key Parameters** | γ_neg=4, γ_pos=1, m (margin probability shift for hard negatives) |
| **Architecture** | MultiScaleDenseNet121 (same backbone, retrained from ImageNet) |
| **Target Improvements** | Pneumonia Sensitivity ↑≥5%, Brier ↓≥20%, ECE ↓≥30% |
| **Status** | ⏳ **DEFINED — Training Pending** |
| **Training Infrastructure** | `backend/app/training/phase9_experiment_runner.py` |
| **Blocking Requirements** | Phase 9.4 preprocessing (letterbox) must be integrated before training |

### 3.2 EXP_003 — Multi-Label Focal Loss

| Field | Specification |
|:------|:-------------|
| **Experiment ID** | EXP_003 |
| **Loss Function** | Multi-Label Focal Loss |
| **Formula** | L_focal = -Σ_k [α_k (1-p_k)^γ y_k ln(p_k) + (1-α_k) p_k^γ (1-y_k) ln(1-p_k)] |
| **Key Parameters** | γ=2.0 (focusing parameter), α per class balanced by inverse-frequency |
| **Architecture** | MultiScaleDenseNet121 (same backbone, retrained from ImageNet) |
| **Target Improvements** | Reduce Pneumonia FP by ≥40%; Brier score ↓≥30% |
| **Status** | ⏳ **DEFINED — Training Pending** |
| **Training Infrastructure** | `backend/app/training/phase9_experiment_runner.py` |
| **Blocking Requirements** | Label quality audit (Phase 9.3) must be integrated before training |

---

## 4. Selection Criteria — Multi-Metric Evaluation Framework

> [!IMPORTANT]
> Model selection is **NOT** based on AUROC alone. A multi-metric gate must be passed. Each criterion is a hard gate — a failure on any single criterion disqualifies the candidate.

### 4.1 Hard Selection Gates

| Gate ID | Criterion | Threshold | Rationale |
|:--------|:----------|:---------:|:----------|
| **GATE-S1** | **Pneumonia Sensitivity** | Must improve **≥5% absolute** vs EXP_001 baseline (39.64%) | Primary clinical safety endpoint; Pneumonia miss rate is the highest-risk failure |
| **GATE-S2** | **No AUROC Regression** | Zero class AUROC may drop **>0.02** vs baseline | Protects against discriminative capacity trade-offs in pursuit of calibration |
| **GATE-S3** | **ECE Improvement** | Post-calibration ECE must improve vs baseline (macro ECE 0.2265) | Ensures probability estimates are clinically interpretable |
| **GATE-S4** | **Reproducibility** | Same metrics on **3 independent training runs** with different random seeds | Guards against lucky initialization producing non-reproducible peaks |
| **GATE-S5** | **External Validation** | Independent external validation (CheXpert, VinDr-CXR) **required before production promotion** | Prevents overfitting to NIH distribution artifacts |

### 4.2 Soft Optimization Targets (Desirable, Not Disqualifying)

| Metric | Baseline | Target | Priority |
|:-------|:--------:|:------:|:--------:|
| Pneumonia F1 | 0.0815 | ≥0.15 | HIGH |
| Macro AUROC (Test) | 0.7824 | ≥0.825 | HIGH |
| Pneumonia Precision | 4.54% | ≥10% | MEDIUM |
| Consolidation AUROC | 0.6958 | ≥0.72 | MEDIUM |
| CPU Inference Latency | ~25ms | ≤50ms | LOW |
| VinDr-CXR Macro AUROC | 0.7180 | ≥0.740 | MEDIUM |

### 4.3 Regression Flag Thresholds

| Class | Baseline AUROC | Maximum Tolerated Drop | Regression Flag Trigger |
|:------|:--------------:|:----------------------:|:----------------------:|
| Cardiomegaly | 0.8877 | 0.02 | < 0.8677 |
| Edema | 0.8346 | 0.02 | < 0.8146 |
| Consolidation | 0.6958 | 0.02 | < 0.6758 |
| Pneumonia | 0.6818 | 0.02 | < 0.6618 |
| Atelectasis | 0.7538 | 0.02 | < 0.7338 |
| Pneumothorax | 0.8405 | 0.02 | < 0.8205 |

---

## 5. Experiment Status Summary

| Experiment | Loss Function | Preprocessing | Status | AUROC | Sensitivity (Pneumonia) | ECE | Verdict |
|:-----------|:-------------|:-------------|:------:|:-----:|:-----------------------:|:---:|:-------:|
| **EXP_001** | Weighted BCE | Direct Bilinear | ✅ **COMPLETE** | 0.7824 | 39.64% | 0.2265 | **BASELINE** |
| **EXP_002** | ASL | Letterbox Bilinear | ⏳ DEFINED | — | — | — | **PENDING** |
| **EXP_003** | Focal (γ=2.0) | Letterbox Bilinear | ⏳ DEFINED | — | — | — | **PENDING** |

---

## 6. Promotion Gate Checklist

The following checklist must be **fully satisfied** before any candidate model replaces the production baseline:

```
PRODUCTION PROMOTION CHECKLIST
═══════════════════════════════════════════════════════════════
□ GATE-S1: Pneumonia Sensitivity ≥ 44.64% (baseline + 5%)
□ GATE-S2: No AUROC regression > 0.02 on any of 6 classes
□ GATE-S3: Post-calibration macro ECE < 0.2265 (baseline)
□ GATE-S4: Metrics reproduced on 3 seeds (mean ± std reported)
□ GATE-S5: External validation on CheXpert AND VinDr-CXR
□ GATE-S6: SHA-256 of new checkpoint recorded and version-controlled
□ GATE-S7: Independent clinical safety review by licensed radiologist
□ GATE-S8: Updated PHASE9_REMAINING_RISKS.md reflects new risk profile
□ GATE-S9: All backend regression tests pass (231/231 minimum)
□ GATE-S10: Inference latency ≤ 50ms (CPU, 224×224 single image)
═══════════════════════════════════════════════════════════════
Current Status: 0 / 10 gates satisfied (baseline preserved, no candidates trained)
```

---

## 7. Current Verdict

> [!IMPORTANT]
> ## ✅ BASELINE PRESERVED — Candidates Pending Training
>
> **Decision:** The frozen Phase 7 `MultiScaleDenseNet121` (EXP_001) **remains the production reference model**.
>
> No candidate has completed training. EXP_002 (ASL) and EXP_003 (Focal) are defined and registered but have not been evaluated. No promotion decision is possible at this time.
>
> **The checkpoint SHA-256 `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` is UNCHANGED.**

---

## 8. Phase 10 Roadmap — What Must Happen Before the Next Evaluation

| Phase 10 Milestone | Description | Blocking Gate | Priority |
|:-------------------|:------------|:-------------:|:--------:|
| **10.1 — EXP_002 Training Run** | Train MultiScaleDenseNet121 with ASL loss + letterbox preprocessing | GATE-S1, S2, S3 | CRITICAL |
| **10.2 — EXP_003 Training Run** | Train MultiScaleDenseNet121 with Focal loss + letterbox preprocessing | GATE-S1, S2, S3 | CRITICAL |
| **10.3 — Reproducibility Verification** | 3 independent seeds per experiment (EXP_002, EXP_003) | GATE-S4 | HIGH |
| **10.4 — Post-Calibration** | Temperature scaling + isotonic regression on validation split for best candidates | GATE-S3 | HIGH |
| **10.5 — External Validation** | Evaluate top candidate on CheXpert (N=200) and VinDr-CXR (N=3,000) | GATE-S5 | HIGH |
| **10.6 — Acquisition-Stratified Evaluation** | Report AP vs PA metrics separately for top candidate | Soft target | MEDIUM |
| **10.7 — Label Audit Integration** | Infiltration soft-label mapping applied to training data | Prerequisite for EXP_002/003 | HIGH |
| **10.8 — Full Regression Test Suite** | 231+ backend pytest tests must pass on new inference stack | GATE-S9 | HIGH |
| **10.9 — Clinical Safety Review** | Licensed radiologist review of Grad-CAM heatmaps for shortcut artifacts | GATE-S7 | HIGH |
| **10.10 — Model Promotion Decision** | Formal go/no-go decision documented in PHASE10_MODEL_SELECTION.md | All gates | CRITICAL |

---

## 9. Governance & Traceability

| Governance Item | Value |
|:----------------|:------|
| **Frozen Checkpoint SHA-256** | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` |
| **Parameter Count** | 8,071,942 (zero altered) |
| **Patient Disjointness** | 100% verified (train / val / test) |
| **Selection Methodology** | Multi-metric hard-gate (Section 4) |
| **Data Leakage Status** | Zero — all thresholds derived on N=13,501 validation split only |
| **Phase 8.4 Test Battery** | 231/231 backend tests passing (reference state) |
| **Regulatory Status** | Research Use Only (RUO) — no FDA/CE clearance |

---

*Document generated: Phase 9.7 Clinical AI Safety Auditor — LungVision AI*
*References: PHASE8_4_VALIDATION_RESULTS.md, PHASE8_4_CALIBRATION_REPORT.md, PHASE8_4_IMPROVEMENT_EXPERIMENT_PLAN.md, PHASE8_4_THRESHOLD_OPTIMIZATION_REPORT.md*
