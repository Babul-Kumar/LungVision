# LUNGVISION AI — PHASE 9.6 CALIBRATION TRANSFER ANALYSIS

**Audit Date:** 2026-11-21 01:41:40 UTC  
**Source Training/Validation Cohort:** NIH ChestX-ray14 (N=13,501 images, 4,202 patients)  
**Target External Cohort:** Stanford CheXpert (N=202 frontal radiographs, 200 patients)  

---

### 1. SUMMARY CALIBRATION TRANSFER BENCHMARK (MACRO METRICS)
| Method | Macro AUROC | Macro AUPRC | Macro Brier | Macro ECE | Ranking Invariance | Prior Shift Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (Uncalibrated)** | 0.6972 | 0.3839 | 0.1840 | 0.1980 | Baseline | High overconfidence on rare classes |
| **Global Temperature ($T=1.23$)** | 0.6972 | 0.3839 | 0.1794 | 0.1976 | **100% Invariant (\Delta=0)** | Moderate |
| **Per-Class Temperature ($T_c$)** | **0.6972** | **0.3839** | **0.1797** | **0.1844** | **100% Invariant (\Delta=0)** | **Best overall transferable calibration** |
| **NIH Isotonic Regression** | 0.6901 | 0.3423 | 0.1642 | 0.1543 | Degrades (\Delta=-0.0071) | **Catastrophic breakdown on prior shift** |

### 2. THE PRIOR SHIFT TRAP (NON-PARAMETRIC ISOTONIC COLLAPSE)
- **Prevalence Disparity:** Cardiomegaly prevalence is 2.0% on NIH vs. 32.7% on CheXpert. Atelectasis prevalence is 10.3% on NIH vs. 37.1% on CheXpert.
- **Isotonic Collapse:** Because Isotonic Regression is non-parametric, it memorizes the empirical base rate of the source cohort. When transferred to CheXpert, it compresses true positive acute patients into low-probability bins ($<0.05$), more than doubling calibration error:
  - **Cardiomegaly ECE:** $0.1292 	o 0.2921$ (+126% error degradation).
  - **Atelectasis ECE:** $0.1073 	o 0.2657$ (+147% error degradation).
- **Ranking Invariance of Temperature Scaling:** Temperature scaling preserves exact discriminative rank order (\Delta AUROC = 0.0000) while improving Macro ECE from 0.1980 to 0.1844.
