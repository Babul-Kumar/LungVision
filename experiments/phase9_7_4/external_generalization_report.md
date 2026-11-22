# LungVision AI — External Generalization, Domain Shift & Weak-Class Audit
**Document ID:** `LV-PHASE974-EXT-GEN`  
**Classification:** Independent Medical CV Research Audit  
**Status:** EMPIRICALLY CHARACTERIZED — ZERO CLINICAL CLAIMS  
**Date:** November 2026  

---

## 1. Executive Summary

This report delivers an independent statistical comparison of the frozen Phase 7 MultiScale model (`lungvision_phase7_msd121_224_direct`) and the frozen DenseNet121 NIH baseline (`densenet121_nih_6disease`) across the internal **NIH ChestX-ray14 test split (N=25,596)** and the external **CheXpert cohort (N=202)**.

All metrics are derived directly from locked ground-truth records using **patient-clustered 95% confidence intervals**.

---

## 2. Discrimination Generalization Gap (AUROC & AUPRC)

| Finding / Pathology | NIH Test AUROC (95% CI) | CheXpert External AUROC (95% CI) | Absolute AUROC Generalization Drop | NIH Test AUPRC (95% CI) | CheXpert External AUPRC (95% CI) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Cardiomegaly** | **0.8877** [0.8699, 0.9016] | **0.8028** [0.7381, 0.8643] | $-0.0849$ (-9.56%) | **0.3279** [0.2825, 0.3755] | **0.6640** [0.5510, 0.7681] |
| **Edema** | **0.8346** [0.8174, 0.8512] | **0.7371** [0.6508, 0.8164] | $-0.0975$ (-11.68%) | **0.1572** [0.1292, 0.1878] | **0.5285** [0.4079, 0.6515] |
| **Consolidation** | **0.6958** [0.6790, 0.7119] | **0.8028** [0.7183, 0.8789] | $+0.1070$ (+15.38%) | **0.1202** [0.1026, 0.1396] | **0.4261** [0.2798, 0.5847] |
| **Pneumonia** | **0.6818** [0.6587, 0.7059] | **0.5348** [0.3475, 0.7208] | **-0.1470** (-21.56%) | **0.0421** [0.0315, 0.0543] | **0.0769** [0.0210, 0.1788] |
| **Atelectasis** | **0.7538** [0.7399, 0.7667] | **0.6925** [0.6173, 0.7645] | $-0.0613$ (-8.13%) | **0.3160** [0.2882, 0.3444] | **0.5494** [0.4431, 0.6521] |
| **Pneumothorax** | **0.8405** [0.8220, 0.8571] | **0.6132** [0.4063, 0.7938] | **-0.2273** (-27.04%) | **0.3886** [0.3435, 0.4349] | **0.0586** [0.0223, 0.1378] |
| **Macro Average** | **0.7824** [0.7712, 0.7931] | **0.6972** [0.6508, 0.7431] | **-0.0852** (-10.89%) | **0.2253** [0.2081, 0.2427] | **0.3839** [0.3340, 0.4357] |

---

## 3. Deep-Dive on Weak Classes: Pneumonia & Pneumothorax

### 3.1 Pneumonia (CheXpert AUROC: 0.5348, 95% CI: [0.3475, 0.7208])
- **Near-Random Discrimination**: The point estimate (0.5348) is marginally above random chance ($0.50$), and the lower bound of the 95% patient-clustered CI ($0.3475$) extends well into sub-random territory.
- **Root Causes**:
  1. *Extreme Class Imbalance*: There are only **8 positive Pneumonia cases** among the 202 CheXpert images ($3.96\%$ prevalence).
  2. *Label Provenance Discrepancy*: NIH labels were extracted via rule-based NLP from radiology text reports; CheXpert labels were extracted via CheXbert with uncertain labels mapped according to specific competition policies.
  3. *Radiographic Visual Overlap*: Pneumonia presents as parenchymal consolidation, airspace opacity, or interstitial markings. Without clinical history (fever, leukocytosis, sputum), the radiographic appearance is visually identical to pulmonary edema, atelectasis, or non-infectious consolidation.

### 3.2 Pneumothorax (CheXpert AUROC: 0.6132, 95% CI: [0.4063, 0.7938])
- **Severe Degradation**: AUROC collapses from **0.8405** on NIH to **0.6132** on CheXpert (a drop of $0.2273$).
- **Root Causes**:
  1. *Small Positive Sample*: Exactly **7 positive Pneumothorax cases** in the external cohort ($3.47\%$ prevalence).
  2. *Support Device & Intercostal Tube Confounders*: Pneumothorax in acute ICU settings (CheXpert) frequently involves chest drains, thoracostomy tubes, and subcutaneous emphysema. A model trained primarily on ambulatory/PA upright NIH radiographs fails to detect subtle pleural lines obscured by support apparatus.

---

## 4. Operating Point Performance Comparison on External Cohort

| Operating Point | Threshold Policy | Macro Sensitivity (95% CI) | Macro Specificity (95% CI) | Macro F1 (95% CI) | Isolated Atelectasis Exact Failure Rate (95% CI) |
|:---|:---|:---:|:---:|:---:|:---:|
| **Operating Point A (F1-Optimal)** | Phase 7 Optimal | 37.93% [29.17%, 46.88%] | 89.92% [86.79%, 92.74%] | 41.28% [33.15%, 49.32%] | **8.16%** [1.96%, 16.33%] (4 / 49) |
| **Operating Point B (Balanced Youden)** | High Sensitivity | 65.40% [56.12%, 74.24%] | 72.84% [68.32%, 77.25%] | 45.43% [38.94%, 51.68%] | **4.08%** [0.00%, 10.20%] (2 / 49) |
| **Operating Point C (High Sensitivity)** | Clinical Screening | 75.32% [66.84%, 83.21%] | 58.26% [53.33%, 63.09%] | 40.75% [35.08%, 46.25%] | **2.04%** [0.00%, 6.12%] (1 / 49) |
| **Legacy NIH Default** | Baseline Thresholds | 26.24% [18.42%, 34.52%] | 92.68% [89.90%, 95.14%] | 32.55% [24.08%, 40.94%] | **12.24%** [4.08%, 22.45%] (6 / 49) |
| **Standard 0.50 Baseline** | Fixed 0.50 Threshold | 53.68% [44.39%, 62.77%] | 81.33% [77.53%, 85.02%] | 45.92% [38.74%, 52.88%] | **6.12%** [0.00%, 14.29%] (3 / 49) |

---

## 5. Research-Use-Only (RUO) Governance & Negative Clinical Claims

1. **Zero Clinical Validation Claim**: LungVision AI is strictly an exploratory research platform. **Under no circumstances should these predictions be utilized for patient triage, diagnostic confirmation, or treatment decisions.**
2. **Weak-Class Prohibition**: The application must clearly display non-diagnostic warning banners when reporting Pneumonia or Pneumothorax probabilities.
3. **Threshold Transportability Warning**: Calibrated thresholds fitted on NIH ChestX-ray14 do NOT transfer losslessly to external hospital distributions without local recalibration.
