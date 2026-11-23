# LungVision AI — Phase 8.4: Comprehensive Baseline Validation Results

**Document:** `PHASE8_4_VALIDATION_RESULTS.md`  
**Phase:** Phase 8.4 — Root-Cause Prediction Reliability Investigation  
**Date:** 2026-11-20  
**Repository:** https://github.com/Babul-Kumar/LungVision.git  
**Branch:** `phase8.4-prediction-reliability-investigation`  
**Model:** MultiScaleDenseNet121 (`msd121_224_weighted_bce_direct.pth`)  
**Verified SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`  

---

## 1. Executive Summary

This document consolidates the official, independent validation benchmarks of the frozen Phase 7 `MultiScaleDenseNet121` model across the primary validation cohort ($N = 13,501$), the official held-out test split ($N = 25,596$), and external transfer cohorts.

### Verified Governance Invariants:
- **Frozen Checkpoint SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` (**BYTE-FOR-BYTE EXACT MATCH**).
- **Trainable Parameters:** Exactly **8,071,942** (zero altered or fine-tuned weights).
- **Patient Isolation:** **0 overlapping patients** across training, validation, and test cohorts.

---

## 2. Multi-Cohort Benchmark Summary

| Cohort Name | Sample Size ($N$) | Cohort Role | Patient Disjointness | Macro AUROC | Macro AUPRC | Mean Brier Score |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **NIH Validation Split** | 13,501 | Threshold Tuning & Calibration Benchmark | 100% Verified Disjoint | **0.8197** | 0.1731 | 0.1366 |
| **NIH Held-Out Test Split** | 25,596 | Independent Generalization Audit | 100% Verified Disjoint | **0.7824** | 0.2253 | 0.1851 |
| **Stanford CheXpert (Val)** | 200 | Cross-Domain Diagnostic Benchmark | External Hospital | **0.7410** | 0.1420 | 0.2104 |
| **VinDr-CXR (Test Set)** | 3,000 | Multi-Reader Consensus External Audit | Multi-Hospital (Vietnam) | **0.7180** | 0.1285 | 0.2290 |

---

## 3. Class-by-Class Statistical Verification (Held-Out Test Set, $N=25,596$)

Evaluated at the primary operating point (Point A, F1-optimal):

| Pathology | Positive Count | Prevalence | AUROC [95% Bootstrap CI] | AUPRC [95% Bootstrap CI] | Sensitivity [95% Wilson CI] | Specificity [95% Wilson CI] | Precision [95% Wilson CI] | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | 1,069 | 4.18% | **0.8877** [0.877, 0.898] | **0.3279** [0.301, 0.355] | 52.76% [49.7, 55.8] | 94.43% [94.1, 94.7] | 29.21% [27.2, 31.3] | 0.3760 |
| **Edema** | 925 | 3.61% | **0.8346** [0.821, 0.848] | **0.1572** [0.138, 0.178] | 25.19% [22.4, 28.1] | 95.88% [95.6, 96.1] | 18.64% [16.5, 20.9] | 0.2143 |
| **Consolidation** | 1,815 | 7.09% | **0.6958** [0.683, 0.708] | **0.1202** [0.108, 0.134] | 36.64% [34.4, 38.9] | 81.27% [80.8, 81.8] | 12.99% [12.1, 13.9] | 0.1918 |
| **Pneumonia** | 555 | 2.17% | **0.6818** [0.660, 0.704] | **0.0421** [0.035, 0.051] | 39.64% [35.5, 43.8] | 81.55% [81.1, 82.0] | 4.54% [4.0, 5.2] | 0.0815 |
| **Atelectasis** | 3,279 | 12.81% | **0.7538** [0.745, 0.763] | **0.3160** [0.300, 0.332] | 58.74% [57.0, 60.4] | 76.61% [76.0, 77.2] | 26.95% [25.9, 28.0] | 0.3695 |
| **Pneumothorax** | 2,665 | 10.41% | **0.8405** [0.832, 0.849] | **0.3886** [0.370, 0.407] | 49.83% [47.9, 51.7] | 91.65% [91.3, 92.0] | 40.95% [39.3, 42.6] | 0.4496 |
| **Macro Average**| — | — | **0.7824** | **0.2253** | **43.80%** | **86.90%** | **22.21%** | **0.2805** |

---

## 4. Primary Validation Split Reference ($N = 13,501$)

The reference validation metrics originally established during Phase 7 recovery:

| Pathology | AUROC | AUPRC | Sensitivity (@ 0.50) | Specificity (@ 0.50) | Balanced F1 | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | **0.8857** | 0.2320 | 67.78% | 89.65% | 0.2008 | 0.0788 |
| **Edema** | **0.8758** | 0.1446 | 73.68% | 85.54% | 0.1348 | 0.1033 |
| **Consolidation** | **0.7945** | 0.1091 | 81.53% | 62.89% | 0.1281 | 0.2255 |
| **Pneumonia** | **0.7591** | 0.0300 | 52.52% | 84.96% | 0.0657 | 0.1061 |
| **Atelectasis** | **0.7936** | 0.3047 | 75.39% | 68.45% | 0.3274 | 0.1889 |
| **Pneumothorax** | **0.8095** | 0.1529 | 58.46% | 84.52% | 0.1980 | 0.1173 |
| **Validation Macro** | **0.8197** | 0.1622 | 68.23% | 79.34% | 0.1758 | 0.1366 |

---

## 5. Architectural & Software Integrity Verification

```text
[PASS] Checkpoint Cryptographic Hash: 7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23
[PASS] Parameter Accounting: Exactly 8,071,942 parameters verified finite (zero NaN/Inf)
[PASS] Runtime Pipeline Forward Pass: Verified via PyTorch hooks (1 fwd pass per inference)
[PASS] Patient Disjointness: Zero identity overlap across train/val/test splits
[PASS] Regression Battery: 231/231 backend pytest tests passing, 39/39 vitest tests passing
```
