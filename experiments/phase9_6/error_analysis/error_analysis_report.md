# LUNGVISION AI — PHASE 9.6 CLASS-WISE ERROR ANALYSIS REPORT

**Audit Date:** 2026-11-21 01:41:22 UTC  
**Evaluated Cohort:** Stanford CheXpert Validation Set (N=202 frontal radiographs)  
**Operating Points Evaluated:** F1-Optimal, Balanced-Youden, High-Sensitivity, Baseline (0.50)  

---

### 1. CLASS-WISE PERFORMANCE SUMMARY (F1-OPTIMAL THRESHOLDS)
| Priority Rank | Pathology | Thresh | Pos / Neg (Prev) | TP / FP / TN / FN | Sensitivity | Specificity | Precision | F1-Score | AUROC | AUPRC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Pneumonia** | 0.55 | 8 / 194 (4.0%) | 1 / 6 / 188 / 7 | 12.50% | 96.91% | 14.29% | 0.1333 | 0.5348 | 0.0769 |
| **2** | **Pneumothorax** | 0.77 | 7 / 195 (3.5%) | 3 / 24 / 171 / 4 | 42.86% | 87.69% | 11.11% | 0.1765 | 0.6132 | 0.0586 |
| **3** | **Atelectasis** | 0.67 | 75 / 127 (37.1%) | 15 / 10 / 117 / 60 | 20.00% | 92.13% | 60.00% | 0.3000 | 0.6925 | 0.5494 |
| **4** | **Edema** | 0.94 | 42 / 160 (20.8%) | 3 / 0 / 160 / 39 | 7.14% | 100.00% | 100.00% | 0.1333 | 0.7371 | 0.5285 |
| **5** | **Consolidation** | 0.79 | 32 / 170 (15.8%) | 14 / 17 / 153 / 18 | 43.75% | 90.00% | 45.16% | 0.4444 | 0.8028 | 0.4261 |
| **6** | **Cardiomegaly** | 0.87 | 66 / 136 (32.7%) | 6 / 4 / 132 / 60 | 9.09% | 97.06% | 60.00% | 0.1579 | 0.8028 | 0.6640 |

### 2. CORE CLINICAL ERROR FINDINGS
1. **Severe False Negative Burden under F1-Optimal Thresholds:**
   Because F1-optimal thresholds were derived on the NIH dataset where positive prevalence was low, applying them to the acute CheXpert inpatient cohort produces extreme under-sensitivity (Cardiomegaly Sens: 9.09%, Edema Sens: 7.14%, Pneumonia Sens: 12.50%). 60 of 66 Cardiomegaly cases and 39 of 42 Edema cases were missed as False Negatives.
2. **Pneumonia Near-Chance Performance:**
   Pneumonia AUROC is 0.5348 (AUPRC 0.0769 vs base rate 0.0396). Only 1 True Positive was detected, with 7 False Negatives and 6 False Positives. Visual review indicates consolidation/effusion overlap confounders.
3. **Pneumothorax High False Alarm Rate:**
   Even at high threshold (0.77), Pneumothorax produced 24 False Positives against only 3 True Positives, yielding a Precision of only 11.11%.
4. **Decision Margin vs. Uncertainty:**
   Borderline cases were strictly identified via `abs(prob - threshold) < 0.05`. This measures decision boundary separation, not model epistemic uncertainty.
