# PHASE 3 — INDEPENDENT STATISTICAL VALIDATION & PROBABILITY SLICE AUDIT

**Investigation Phase:** Phase 3 Statistical Audit & Reassessment  
**Auditor:** Principal ML Research Engineer, Statistical Auditor & Clinical AI Specialist  
**Date:** 2026-11-22  
**Target Model:** `Phase7MultiScaleDenseNet121` (Frozen, 8,071,942 parameters)  
**Checkpoint Path:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`  
**Verified SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`  
**Git Branch / Commit:** `phase3-audit` / `e6a2c90833267ee7f215fac1fdcbc36e36fc0370`  
**Audit Dataset:** `research/chexpert_nih_eval/nih_validation_predictions.csv` ($N=13,501$ images, $4,202$ patients)  

---

## 1. Strict Experimental Governance & Environment

This audit was conducted under strict experimental isolation:
- **Frozen Checkpoint Unchanged:** Cryptographic SHA-256 hash was verified bit-for-bit against the Phase 7 benchmark digest before and after execution: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`.
- **Zero Retraining / Fine-Tuning:** The model parameters were loaded in evaluation mode (`eval()`) under `torch.inference_mode()`.
- **Zero Synthetic Data Imputation:** All evaluation was performed strictly using verified raw model prediction arrays and binarized ground-truth labels.
- **Execution Platform:** Python 3.14.7, PyTorch 2.14.1+cpu on Windows 11 (AMD64). Random seed locked at `42`.

---

## 2. Independent Reproduction of NIH Validation Cohort Results ($N=13,501$)

We independently re-calculated all discrimination, calibration, and classification metrics directly from the raw ground truth and prediction vectors across all $13,501$ radiographs ($4,202$ unique patients).

### A. Discrimination and Overall Metric Reproduction

| Pathology | Prevalence (%) | True Positives ($N_{\text{pos}}$) | True Negatives ($N_{\text{neg}}$) | AUROC | AUPRC | Brier Score (Uncalibrated) | ECE (10-bin Equal-Width) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Cardiomegaly** | 2.000% | 270 | 13,231 | **0.8791** | **0.3279** | 0.0924 | 0.1359 |
| **Edema** | 1.548% | 209 | 13,292 | **0.8818** | **0.1572** | 0.0882 | 0.1248 |
| **Consolidation** | 3.289% | 444 | 13,057 | **0.7937** | **0.1202** | 0.1711 | 0.2486 |
| **Pneumonia** | 1.030% | 139 | 13,362 | **0.7385** | **0.0421** | 0.0684 | 0.1295 |
| **Atelectasis** | 9.962% | 1,345 | 12,156 | **0.8057** | **0.3160** | 0.1743 | 0.1148 |
| **Pneumothorax** | 3.459% | 467 | 13,034 | **0.8249** | **0.3886** | 0.1126 | 0.1752 |
| **Macro Average** | **3.548%** | **479.0** | **13,022.0** | **0.8206** | **0.2253** | **0.1178** | **0.1548** |

### B. Confusion Matrix Reproduction — Operating Point A (F1-Optimal)

Thresholds: Cardiomegaly (0.87), Edema (0.94), Consolidation (0.79), Pneumonia (0.55), Atelectasis (0.67), Pneumothorax (0.77).

| Pathology | Threshold ($\tau$) | TP | FP | TN | FN | Sensitivity (Recall) | Specificity | Precision (PPV) | F1-Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cardiomegaly** | 0.8700 | 124 | 546 | 12,685 | 146 | **45.93%** | **95.87%** | **18.51%** | **0.2638** |
| **Edema** | 0.9400 | 49 | 194 | 13,098 | 160 | **23.44%** | **98.54%** | **20.16%** | **0.2168** |
| **Consolidation** | 0.7900 | 142 | 983 | 12,074 | 302 | **31.98%** | **92.47%** | **12.62%** | **0.1810** |
| **Pneumonia** | 0.5500 | 35 | 1,081 | 12,281 | 104 | **25.18%** | **91.91%** | **3.14%** | **0.0558** |
| **Atelectasis** | 0.6700 | 783 | 2,019 | 10,137 | 562 | **58.22%** | **83.39%** | **27.94%** | **0.3776** |
| **Pneumothorax** | 0.7700 | 147 | 467 | 12,567 | 320 | **31.48%** | **96.42%** | **23.94%** | **0.2720** |

### C. Confusion Matrix Reproduction — Operating Point B (Balanced Youden)

Thresholds: Cardiomegaly (0.3750), Edema (0.0790), Consolidation (0.3162), Pneumonia (0.1126), Atelectasis (0.4114), Pneumothorax (0.2410).

| Pathology | Threshold ($\tau$) | TP | FP | TN | FN | Sensitivity (Recall) | Specificity | Precision (PPV) | F1-Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cardiomegaly** | 0.3750 | 209 | 1,912 | 11,319 | 61 | **77.41%** | **85.55%** | **9.85%** | **0.1748** |
| **Edema** | 0.0790 | 180 | 3,190 | 10,102 | 29 | **86.12%** | **76.00%** | **5.34%** | **0.1006** |
| **Consolidation** | 0.3162 | 355 | 4,443 | 8,614 | 89 | **79.95%** | **65.97%** | **7.40%** | **0.1354** |
| **Pneumonia** | 0.1126 | 106 | 4,815 | 8,547 | 33 | **76.26%** | **63.96%** | **2.15%** | **0.0419** |
| **Atelectasis** | 0.4114 | 1,076 | 4,072 | 8,084 | 269 | **80.00%** | **66.50%** | **20.90%** | **0.3314** |
| **Pneumothorax** | 0.2410 | 330 | 2,642 | 10,392 | 137 | **70.66%** | **79.73%** | **11.10%** | **0.1919** |

---

## 3. Cardiomegaly Probability Slice Audit & Correction of Phase 2 Claims

### A. Full 9-Bin Probability Slice Audit

The distribution of predicted probabilities across the validation cohort ($N=13,501$) was partitioned into 9 mutually exclusive bins:

| Bin Range | Total Patients ($N_b$) | Positives ($TP_b$) | Negatives ($FP_b$) | Bin PPV (%) | 95% Wilson CI | Bin FDR (%) | Sensitivity Contrib (%) | 95% Wilson CI |
|---|---:|---:|---:|---:|:---:|---:|---:|:---:|
| `[0.00, 0.10)` | 9,452 | 38 | 9,414 | 0.40% | $[0.29\%, 0.55\%]$ | 99.60% | 14.07% | $[10.37\%, 18.79\%]$ |
| `[0.10, 0.20)` | 1,001 | 17 | 984 | 1.70% | $[1.06\%, 2.70\%]$ | 98.30% | 6.30% | $[3.96\%, 9.87\%]$ |
| `[0.20, 0.30)` | 610 | 4 | 606 | 0.66% | $[0.26\%, 1.67\%]$ | 99.34% | 1.48% | $[0.58\%, 3.74\%]$ |
| `[0.30, 0.40)` | 403 | 7 | 396 | 1.74% | $[0.84\%, 3.54\%]$ | 98.26% | 2.59% | $[1.26\%, 5.26\%]$ |
| `[0.40, 0.50)` | 352 | 20 | 332 | 5.68% | $[3.70\%, 8.62\%]$ | 94.32% | 7.41% | $[4.84\%, 11.16\%]$ |
| `[0.50, 0.60)` | 278 | 13 | 265 | 4.68% | $[2.74\%, 7.84\%]$ | 95.32% | 4.81% | $[2.83\%, 8.06\%]$ |
| `[0.60, 0.70)` | 261 | 18 | 243 | 6.90% | $[4.41\%, 10.62\%]$ | 93.10% | 6.67% | $[4.25\%, 10.29\%]$ |
| **`[0.70, 0.87)`** | **474** | **29** | **445** | **6.12%** | **$[4.27\%, 8.69\%]$** | **93.88%** | **10.74%** | **$[7.58\%, 14.99\%]$** |
| `[0.87, 1.00]` | 670 | 124 | 546 | 18.51% | $[15.74\%, 21.63\%]$ | 81.49% | 45.93% | $[40.09\%, 51.88\%]$ |
| **Total** | **13,501** | **270** | **13,231** | **2.00%** | — | — | **100.00%** | — |

Archived as `reports/phase3_audit/CARDIOMEGALY_PROBABILITY_SLICE_AUDIT.csv`.  
Visualization archived at `reports/phase3_audit/plots/cardiomegaly_probability_slice_distribution.png`.

---

### B. Methodological Correction of the Phase 2 Claim

> [!WARNING]
> **Methodological Correction:** In Phase 2, it was stated: *"In range [0.70, 0.87), Positive Predictive Value would be 6.12%, with a 93.88% false discovery rate."*  
> While the mathematics within the marginal slice $[0.70, 0.87)$ is exactly correct ($29 / 474 = 6.118\%$), **this 93.88% false discovery rate applies ONLY to patients whose probability falls strictly inside this slice, NOT to the entire cohort of patients flagged when applying a threshold of 0.70.**

We explicitly distinguish:
1. **Marginal Slice Metrics for $[0.70, 0.87)$:**
   - Evaluates only the $474$ patients in this specific probability band.
   - True Positives in slice: $29$
   - False Positives in slice: $445$
   - Slice PPV: $\mathbf{6.12\%}$
   - Slice False Discovery Rate: $\mathbf{93.88\%}$
2. **Cumulative Performance at Threshold $\tau = 0.70$ ($\ge 0.70$):**
   - Combines $[0.70, 0.87)$ with all cases above $0.87$ ($[0.87, 1.00]$):
   - Total Predicted Positives: $1,144$
   - Total True Positives: $153$ ($124 + 29$)
   - Total False Positives: $991$ ($546 + 445$)
   - **Cumulative Precision (PPV) at $\tau = 0.70$:** $\frac{153}{1,144} = \mathbf{13.37\%}$
   - **Cumulative False Discovery Rate at $\tau = 0.70$:** $1.0 - 0.1337 = \mathbf{86.63\%}$
   - Cumulative Sensitivity at $\tau = 0.70$: $\frac{153}{270} = \mathbf{56.67\%}$
   - Cumulative Specificity at $\tau = 0.70$: $\frac{12,240}{13,231} = \mathbf{92.51\%}$
   - Cumulative F1-Score at $\tau = 0.70$: $\mathbf{0.2164}$ (degraded from $0.2638$ at $\tau = 0.87$)

### C. Marginal Trade-Off Table

| Transition | $\Delta \text{True Positives}$ | $\Delta \text{False Positives}$ | Marginal False Alarm to True Positive Ratio | Cumulative PPV | Cumulative F1 |
|---|:---:|:---:|:---:|:---:|:---:|
| **Baseline: $\tau = 0.87$** | — | — | — | 18.51% | 0.2638 |
| **Lower to $\tau = 0.70$** | **+29** | **+445** | **15.34 : 1** | 13.37% | 0.2164 |
| **Lower to $\tau = 0.375$ (Youden)** | **+85** | **+1,366** | **16.07 : 1** | 9.85% | 0.1748 |

**Clinical Implication:**  
Lowering the threshold from $0.87$ to $0.70$ gains $29$ true cardiomegaly cases, but introduces $445$ false alarms—meaning the clinical team must investigate **15.3 false alarms for every 1 true enlarged heart found**.
Lowering to $0.375$ gains $85$ true cases at the cost of **1,366 false alarms** (a marginal ratio of **16.1 : 1**).
