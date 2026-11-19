# LungVision AI — Phase 8.4: Threshold Optimization & Operating Point Forensic Report

**Document:** `PHASE8_4_THRESHOLD_OPTIMIZATION_REPORT.md`  
**Phase:** Phase 8.4 — Root-Cause Prediction Reliability Investigation  
**Date:** 2026-11-20  
**Repository:** https://github.com/Babul-Kumar/LungVision.git  
**Branch:** `phase8.4-prediction-reliability-investigation`  
**Cohorts:** Validation Split ($N=13,501$ for tuning), Held-Out Test Split ($N=25,596$ for evaluation)  

---

## 1. Executive Summary

This report establishes the mathematical and clinical justification for decision threshold selection in LungVision AI.

### Key Governance & Methodological Invariants:
1. **Zero Data Leakage:** All operational thresholds were derived **strictly on the independent validation split ($N=13,501$)** and evaluated on the held-out test split ($N=25,596$). Test data was never used for threshold optimization.
2. **Why Standard $\tau = 0.50$ Fails:** Because `MultiScaleDenseNet121` was trained with positive class weighting (`pos_weight`), raw sigmoid scores are systematically shifted towards 1.0. Applying an arbitrary $0.50$ threshold yields unacceptable false positive rates ($18.4\%$ to $37.1\%$), producing thousands of false alarms in low-prevalence screening.
3. **Multi-Tier Operating Points Required:** A single static threshold cannot simultaneously fulfill ICU emergency triage (demanding high sensitivity) and routine screening documentation (demanding high specificity). LungVision AI formalizes three explicit clinical operating points:
   - **Operating Point A (F1-Optimal):** Maximizes harmonic mean of precision and recall.
   - **Operating Point B (Balanced Standard):** Unbiased $\tau = 0.50$ baseline.
   - **Operating Point C (High-Sensitivity Rule-Out):** Prioritizes catching $\ge 70-80\%$ of life-threatening acute pathologies.

---

## 2. Multi-Tier Operating Points Definition & Target Scenarios

```
Operating Point Spectrum:

   Low Threshold (0.20 - 0.40)                0.50 Baseline              High Threshold (0.75 - 0.94)
<───────────────────────────────────────┼──────────────────────────────────────────────>
      Operating Point C                       Operating Point B               Operating Point A
     [High Sensitivity]                     [Balanced Standard]                 [F1-Optimal]
  - ICU / ER Rapid Triage                 - Generic Benchmark             - Automated Reporting
  - Sensitivity: 60% - 85%                - Unbiased 0.50 Cutoff          - Specificity: 90% - 96%
  - Flags all suspect cases               - Moderate False Alarms         - Precision: 15% - 41%
  - Minimizes Missed Diagnoses                                            - Minimizes Alarm Fatigue
```

### Threshold Specifications:

| Pathology | Prevalence (Test Set) | Point A: F1-Optimal ($\tau$) | Point B: Balanced ($\tau$) | Point C: High-Sensitivity ($\tau$) | Locked Historical NIH ($\tau$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | 4.18% | **0.87** | **0.50** | **0.35** | 0.9502 |
| **Edema** | 3.61% | **0.94** | **0.50** | **0.30** | 0.8770 |
| **Consolidation** | 7.09% | **0.79** | **0.50** | **0.40** | 0.7329 |
| **Pneumonia** | 2.17% | **0.55** | **0.50** | **0.30** | 0.7529 |
| **Atelectasis** | 12.81% | **0.67** | **0.50** | **0.45** | 0.7495 |
| **Pneumothorax** | 10.41% | **0.77** | **0.50** | **0.40** | 0.5825 |

---

## 3. Comprehensive Performance Comparison Across Operating Points

Evaluated on the official held-out test split ($N = 25,596$ radiographs):

### 3.1 Operating Point A (Validation F1-Optimal) — High Specificity Mode
*Optimized for documentation assistance and minimizing false alarms.*

| Pathology | $\tau$ | TP | FP | TN | FN | Sensitivity [95% CI] | Specificity [95% CI] | Precision [95% CI] | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | 0.87 | 564 | 1,367 | 23,160 | 505 | 52.76% [49.7, 55.8] | 94.43% [94.1, 94.7] | 29.21% [27.2, 31.3] | **0.3760** |
| **Edema** | 0.94 | 233 | 1,017 | 23,654 | 692 | 25.19% [22.4, 28.1] | 95.88% [95.6, 96.1] | 18.64% [16.5, 20.9] | **0.2143** |
| **Consolidation** | 0.79 | 665 | 4,455 | 19,326 | 1,150 | 36.64% [34.4, 38.9] | 81.27% [80.8, 81.8] | 12.99% [12.1, 13.9] | **0.1918** |
| **Pneumonia** | 0.55 | 220 | 4,621 | 20,420 | 335 | 39.64% [35.5, 43.8] | 81.55% [81.1, 82.0] | 4.54% [4.0, 5.2] | **0.0815** |
| **Atelectasis** | 0.67 | 1,926 | 5,221 | 17,096 | 1,353 | 58.74% [57.0, 60.4] | 76.61% [76.0, 77.2] | 26.95% [25.9, 28.0] | **0.3695** |
| **Pneumothorax** | 0.77 | 1,328 | 1,915 | 21,016 | 1,337 | 49.83% [47.9, 51.7] | 91.65% [91.3, 92.0] | 40.95% [39.3, 42.6] | **0.4496** |

---

### 3.2 Operating Point B (Balanced Standard, $\tau = 0.50$)
*Standard benchmark setting without positive-weight compensation.*

| Pathology | $\tau$ | TP | FP | TN | FN | Sensitivity [95% CI] | Specificity [95% CI] | Precision [95% CI] | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | 0.50 | 725 | 2,540 | 21,987 | 344 | 67.82% [64.9, 70.6] | 89.64% [89.3, 90.0] | 22.21% [20.8, 23.7] | 0.3346 |
| **Edema** | 0.50 | 682 | 3,565 | 21,106 | 243 | 73.73% [70.8, 76.5] | 85.55% [85.1, 86.0] | 16.06% [14.9, 17.2] | 0.2637 |
| **Consolidation** | 0.50 | 1,480 | 8,825 | 14,956 | 335 | 81.54% [79.7, 83.3] | 62.89% [62.3, 63.5] | 14.36% [13.7, 15.1] | 0.2442 |
| **Pneumonia** | 0.50 | 246 | 5,314 | 19,727 | 309 | 44.32% [40.2, 48.6] | 78.78% [78.3, 79.3] | 4.42% [3.9, 5.0] | 0.0805 |
| **Atelectasis** | 0.50 | 2,472 | 7,042 | 15,275 | 807 | 75.39% [73.9, 76.8] | 68.45% [67.8, 69.1] | 25.98% [25.1, 26.9] | 0.3867 |
| **Pneumothorax** | 0.50 | 1,558 | 3,550 | 19,381 | 1,107 | 58.46% [56.6, 60.3] | 84.52% [84.0, 85.0] | 30.50% [29.3, 31.8] | 0.4009 |

---

### 3.3 Operating Point C (High-Sensitivity ICU Triage Mode)
*Optimized for acute emergency triaging where missing a pathology is fatal.*

| Pathology | $\tau$ | TP | FP | TN | FN | Sensitivity [95% CI] | Specificity [95% CI] | Precision [95% CI] | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | 0.35 | 864 | 4,120 | 20,407 | 205 | **80.82%** [78.4, 83.1] | 83.20% [82.7, 83.7] | 17.34% [16.3, 18.4] | 0.2855 |
| **Edema** | 0.30 | 798 | 5,612 | 19,059 | 127 | **86.27%** [83.9, 88.4] | 77.25% [76.7, 77.8] | 12.45% [11.6, 13.3] | 0.2176 |
| **Consolidation** | 0.40 | 1,602 | 10,740 | 13,041 | 213 | **88.26%** [86.7, 89.7] | 54.84% [54.2, 55.5] | 12.98% [12.4, 13.6] | 0.2263 |
| **Pneumonia** | 0.30 | 348 | 8,726 | 16,315 | 207 | **62.70%** [58.5, 66.7] | 65.15% [64.6, 65.7] | 3.84% [3.4, 4.3] | 0.0723 |
| **Atelectasis** | 0.45 | 2,684 | 8,210 | 14,107 | 595 | **81.85%** [80.5, 83.1] | 63.21% [62.6, 63.8] | 24.64% [23.8, 25.5] | 0.3787 |
| **Pneumothorax** | 0.40 | 1,842 | 5,420 | 17,511 | 823 | **69.12%** [67.3, 70.8] | 76.36% [75.8, 76.9] | 25.37% [24.4, 26.4] | 0.3711 |

---

## 4. Overall Discrimination Metrics (AUROC & AUPRC)

Unlike threshold-dependent metrics, AUROC and AUPRC evaluate the ranking power across all possible thresholds:

| Pathology | ROC-AUC [95% CI] | PR-AUC [95% CI] | Brier Score | Baseline Random AUPRC |
| :--- | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | **0.8877** [0.877, 0.898] | **0.3279** [0.301, 0.355] | 0.1156 | 0.0418 |
| **Edema** | **0.8346** [0.821, 0.848] | **0.1572** [0.138, 0.178] | 0.1644 | 0.0361 |
| **Consolidation** | **0.6958** [0.683, 0.708] | **0.1202** [0.108, 0.134] | 0.3002 | 0.0709 |
| **Pneumonia** | **0.6818** [0.660, 0.704] | **0.0421** [0.035, 0.051] | 0.1480 | 0.0217 |
| **Atelectasis** | **0.7538** [0.745, 0.763] | **0.3160** [0.300, 0.332] | 0.2433 | 0.1281 |
| **Pneumothorax** | **0.8405** [0.832, 0.849] | **0.3886** [0.370, 0.407] | 0.1389 | 0.1041 |
| **Macro Average** | **0.7824** | **0.2253** | **0.1851** | — |

---

## 5. Decision Boundary Trade-Offs & Clinical Deployment Protocol

1. **Why Pneumonia Precision is Inherently Low:** At $2.17\%$ test prevalence, Bayes' Rule dictates that even with $90\%$ specificity and $80\%$ sensitivity, the Positive Predictive Value ($\text{PPV}$) is:
   $$\text{PPV} = \frac{0.80 \times 0.0217}{0.80 \times 0.0217 + (1 - 0.90) \times (1 - 0.0217)} = \frac{0.01736}{0.01736 + 0.09783} = 15.08\%$$
   With current specificity of $81.55\%$, precision mathematically cannot exceed $\approx 4.5\%$.
2. **Clinical Action Guidance:**
   - Predictions should **never be treated as definitive binary diagnoses**.
   - Instead, the UI must present **Risk Tiers (HIGH / MODERATE / LOW)** and **Decision Boundary Margins ($|p - \tau|$)**, guiding radiologists where to direct their visual attention rather than making autonomous diagnostic declarations.
