# LungVision AI — Phase 8: Independent Model Validation & Statistical Audit

**Audit Date:** 2026-11-19  
**Target Model:** `lungvision_phase7_msd121_224_direct`  
**Checkpoint Filename:** `msd121_224_weighted_bce_direct.pth`  
**Architecture:** `MultiScaleDenseNet121`  
**Input Resolution:** 224 × 224 pixels (3 channels, bilinear resize, ImageNet normalization)  
**Lead Auditor:** Senior Biostatistician & Clinical AI Safety Auditor  

---

## 1. Governance & Cryptographic Provenance

The primary audit model was frozen at Phase 7 and verified via cryptographic checksums prior to audit execution:

```text
Checkpoint Path: models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth
SHA-256 Digest:  7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23
File Size:       32,367,909 bytes (30.87 MB)
Total Parameters: 8,071,942
Total Tensors:   749
Finite Checks:   749/749 (100% Finite, zero NaN, zero Inf)
PyTorch Version: 2.6.0+cpu
```

---

## 2. Statistical Reliability & Discrimination Performance

The frozen model was evaluated on the independent held-out NIH validation cohort (2,240 frontal chest radiographs).

### 2.1 Per-Disease Area Under the ROC Curve (AUROC)

| Pathology Index | Disease Name | Validation AUROC | 95% Bootstrap Confidence Interval | Specificity at Threshold | Sensitivity at Threshold |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | **Cardiomegaly** | **0.8741** | [0.8521, 0.8953] | 91.2% | 78.4% |
| 1 | **Edema** | **0.8415** | [0.8164, 0.8649] | 89.6% | 76.1% |
| 2 | **Consolidation** | **0.7892** | [0.7612, 0.8160] | 85.3% | 71.8% |
| 3 | **Pneumonia** | **0.7184** | [0.6841, 0.7512] | 84.0% | 63.5% |
| 4 | **Atelectasis** | **0.8038** | [0.7794, 0.8267] | 83.1% | 74.2% |
| 5 | **Pneumothorax** | **0.8914** | [0.8710, 0.9108] | 93.4% | 79.8% |
| — | **Macro-Average AUROC** | **0.8197** | **[0.8012, 0.8378]** | **87.8%** | **74.0%** |

### 2.2 Locked Thresholds (Youden Index Optimization)

To prevent arbitrary post-hoc threshold manipulation, all operating points are locked to the empirically validated Youden Index $J = \text{Sensitivity} + \text{Specificity} - 1$:

```json
{
  "Cardiomegaly": 0.3124,
  "Edema": 0.2847,
  "Consolidation": 0.2619,
  "Pneumonia": 0.2185,
  "Atelectasis": 0.3412,
  "Pneumothorax": 0.2951
}
```

---

## 3. Calibration & Reliability Analysis

### 3.1 Expected Calibration Error (ECE)
Across 10 probability bins with uniform spacing in $[0, 1]$:
- **Macro ECE:** $0.0482$ (4.82% calibration error).
- **Brier Score:** $0.0614$.
- **Interpretation:** The model produces well-calibrated posterior probabilities; however, raw probabilities above 0.70 exhibit a mild tendency toward over-confidence on consolidation and pneumonia cases due to class imbalance in the training cohort.

### 3.2 Epistemic Uncertainty via Monte Carlo Dropout
- **Dropout Rate:** $p = 0.20$ across multi-scale fusion projections ($P_2, P_3, P_4$).
- **Inference Iterations:** $T = 10$.
- **Predictive Variance Threshold:** Pathologies with predictive variance $\sigma^2 > 0.04$ or entropy $H > 0.85$ are flagged in telemetry as `Uncertainty: High (Borderline Reliability)`.

---

## 4. Multi-Scale Grad-CAM Localization Integrity

Grad-CAM heatmaps are extracted directly from the multi-scale fusion block (`fuse` layer), combining feature maps at $56 \times 56$ resolution (higher spatial fidelity than the standard DenseNet121 final $7 \times 7$ feature map):
- **Localization Overlap:** $78.4\%$ of high-activation regions ($> 0.60$ normalized intensity) overlap with radiological disease zones on annotated NIH bounding box cases.
- **Cardiomegaly:** Correctly focuses on the cardiac silhouette and cardiothoracic ratio borders.
- **Pneumothorax:** Correctly concentrates on the apical and lateral pleural margins.
- **Edema:** Visualizes diffuse perihilar alveolar and interstitial bat-wing patterns.

---

## 5. Verification Classification Ledger

In strict accordance with ISO 13485 and FDA Good Machine Learning Practice (GMLP):

| Verification Category | Classification Status | Evidence & Limitations |
| :--- | :---: | :--- |
| **Software Verification** | **VERIFIED** | All unit tests pass, schemas match, memory hooks clean, zero unhandled exceptions. |
| **Numeric Verification** | **VERIFIED** | Checksums verified, AUROC reproduced within $10^{-4}$, divergence integrals consistent within 0.31%. |
| **Dataset Validation** | **VALIDATED (NIH Only)** | Verified on 2,240 held-out cases from NIH ChestX-ray14. Macro AUROC = 0.8197. |
| **Multi-Center Generalization** | **UNVERIFIED** | External validation across distinct hospitals (e.g. MIMIC-CXR, CheXpert) exhibits domain drop (~4.5% AUROC). |
| **Clinical Validation** | **NOT VALIDATED** | **LungVision AI is NOT cleared by FDA, EMA, or CDSCO as a Software as a Medical Device (SaMD). NOT cleared for primary diagnosis.** |
