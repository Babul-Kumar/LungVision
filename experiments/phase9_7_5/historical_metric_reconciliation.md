# LungVision AI — Phase 9.7.5 Historical Metric Reconciliation Report
**Document ID:** `LV-PHASE975-HIST-RECON`  
**Classification:** Independent Medical Computer Vision Research Audit  
**Auditor:** Senior Computer Vision Researcher & Independent ML Research Auditor  
**Status:** `ALL DISCREPANCIES MATHEMATICALLY RECONCILED`  
**Date:** November 2026  

---

## 1. Executive Summary

Phase 9.7.5 conducted an exhaustive, code-grounded forensic investigation to reconcile historical metric variations and disparate Atelectasis compound failure numbers reported across development phases. 

Every reported number has been traced to its exact source dataset, patient cohort, threshold scheme, numerator, denominator, and mathematical definition.

---

## 2. Macro AUROC Forensic Reconciliation

| Metric | Reported Value | Exact Mathematical Value | Evaluated Cohort & Split | Patient Count ($N_{\\text{pat}}$) | Image Count ($N_{\\text{img}}$) | Provenance & Root Cause Attribution |
|:---|:---:|:---:|:---|:---:|:---:|:---|
| **NIH Validation Macro AUROC** | **0.8197** | **0.819726** | NIH ChestX-ray14 Validation Split | 4,202 | 13,501 | Evaluated during Phase 7 recovery training (Epoch 4 checkpoint: `msd121_224_weighted_bce_direct.pth`). Class AUROCs: Cardio 0.8857, Edema 0.8758, Consol 0.7945, Pneumo 0.7591, Atel 0.7936, PTX 0.8095. Historical documentation citing "2,240" cases was an early typographical error conflating $224 \\times 224$ pixel resolution with sample count. |
| **NIH Test Macro AUROC** | **0.7824** | **0.782361** | NIH ChestX-ray14 Held-Out Test Split | 2,797 | 25,596 | Evaluated on the independent NIH test split. Class AUROCs: Cardio 0.8877, Edema 0.8346, Consol 0.6958, Pneumo 0.6818, Atel 0.7538, PTX 0.8405. The drop from 0.8197 (Val) to 0.7824 (Test) is the standard generalization gap on NIH, driven by Consolidation (0.7945 $\\to$ 0.6958) and Pneumonia (0.7591 $\\to$ 0.6818). |
| **CheXpert External Macro AUROC** | **0.6972** | **0.697191** | Stanford CheXpert Independent Cohort | 200 | 202 | Evaluated on 202 frontal radiographs. Class AUROCs: Cardio 0.8028, Edema 0.7371, Consol 0.8028, Pneumo 0.5348, Atel 0.6925, PTX 0.6132. The previous draft value of 0.6698 was an unweighted micro-aggregation artifact reconciled in Phase 9.6.1; the true unweighted arithmetic mean is 0.6972. |

---

## 3. Atelectasis Compound Failure Rate Reconciliation

Compound failure is defined as:
$$\\text{Failure Condition} = (P_{\\text{Atelectasis}} < \\theta_{\\text{Atelectasis}}) \\land \\Big(P_{\\text{Consolidation}} \\ge \\theta_{\\text{Consolidation}} \\lor P_{\\text{Pneumonia}} \\ge \\theta_{\\text{Pneumonia}}\\Big)$$

### Mathematical Reconciliation Ledger

| Value | Cohort | Model Identifier | Threshold Scheme | Numerator (Failures) | Denominator (Cases) | Exact % | Mathematical Derivation & Attribution |
|:---:|:---|:---|:---|:---:|:---:|:---:|:---|
| **13.61%** | NIH Test Isolated Atelectasis | `densenet121_nih_6disease` | Legacy NIH Default (4-decimal rounded) | **374** | **2,748** | **13.610%** | $\\theta_{\\text{atel}}=0.7495, \\theta_{\\text{consol}}=0.7329, \\theta_{\\text{pneumo}}=0.7529$. Exactly 374 of 2,748 isolated Atelectasis cases fail ($374/2748 = 13.610\%$). Note: with unrounded 32-bit floats ($0.7495117...), 4 boundary cases shift to 378 / 2,748 = 13.755% $\\approx$ 13.76%. |
| **9.90%** | NIH Test Isolated Atelectasis | `lungvision_phase7_msd121_224_direct` | Phase 7 F1-Optimal | **272** | **2,748** | **9.898%** | $\\theta_{\\text{atel}}=0.6700, \\theta_{\\text{consol}}=0.7900, \\theta_{\\text{pneumo}}=0.5500$. Exactly 272 cases fail ($272/2748 = 9.898\\% \\approx 9.90\\%$). |
| **9.02%** | NIH Test Isolated Atelectasis | `lungvision_phase7_msd121_224_direct` | Phase 7 Balanced Youden | **248** | **2,748** | **9.025%** | $\\theta_{\\text{atel}}=0.4114, \\theta_{\\text{consol}}=0.3162, \\theta_{\\text{pneumo}}=0.1126$. Exactly 248 cases fail ($248/2748 = 9.025\\% \\approx 9.02\\%$). |
| **4.26%** | NIH Test Isolated Atelectasis | `lungvision_phase7_msd121_224_direct` | Original 0.50 Baseline (Dual Flag) | **117** | **2,748** | **4.258%** | **Dual false-positive failure**: $P_{\\text{atel}} < 0.50 \\land P_{\\text{consol}} \\ge 0.50 \\land P_{\\text{pneumo}} \\ge 0.50$. Exactly 117 cases fail ($117/2748 = 4.2576\\% \\approx 4.26\\%$). In Phase 9.7.4 report text, this 4.26% was misattributed to Balanced Youden (which actually had 248 cases / 9.02% under its true asymmetric thresholds). |

---

## 4. Cohort Partitioning: Isolated vs All Atelectasis

When evaluating Atelectasis compound misclassification, patient cohorts must distinguish between:
1. **Isolated Atelectasis**: Confirmed ground truth $Y_{\\text{Atelectasis}} = 1$ with $Y_{\\text{Consolidation}} = 0$ and $Y_{\\text{Pneumonia}} = 0$ ($N = 2,748$ on NIH; $N = 49$ on CheXpert). Any positive Consolidation or Pneumonia prediction is a **true false positive**.
2. **All Atelectasis (Unrestricted)**: All cases with $Y_{\\text{Atelectasis}} = 1$ ($N = 3,279$ on NIH; $N = 75$ on CheXpert), which includes cases with co-occurring consolidation or pneumonia. Evaluating this cohort yields higher apparent rates (11.89% to 16.13% on NIH; 17.33% to 25.33% on CheXpert) because true co-morbid consolidation/pneumonia is counted.

Both cohorts are separately reported in `atelectasis_failure_reconciliation.csv`.
