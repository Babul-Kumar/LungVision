# LUNGVISION AI — CORRECTED PHASE 9.6 SUMMARY
## Independent Audit & Statistical Errata Document

**Audit Reference:** Phase 9.6.1 Independent Reconciliation  
**Target Branch:** `phase9-external-error-analysis`  
**Frozen Checkpoint:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`  
**Verified SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`  
**Model Parameters:** 8,071,942 (Strictly Frozen; 0 weights altered)  

---

### REVISION & ERRATA NOTICE

This document supersedes the preliminary chat summary output of Phase 9.6 and formally reconciles all discrepancies between conversational transcripts and underlying machine-generated artifacts.

#### 1. Macro-AUROC Errata
- **Erronous Chat String:** `Macro-AUROC reproduced at 0.6698 +- 0.0468`
- **Reconciled Correct Metric:** **0.6972** (Arithmetic mean of 6 disease classes)
- **Mathematical Provenance:**
  $$\text{Macro AUROC} = \frac{0.534794 + 0.613187 + 0.692546 + 0.737054 + 0.802757 + 0.802807}{6} = \frac{4.183145}{6} = \mathbf{0.6972}$$
- **Root Cause:** A conversational summary transcription error occurred during the turn completion message. The machine-generated CSVs (`classwise_error_analysis.csv`), baseline report (`baseline_report.md`), and final markdown report (`PHASE_9_6_FINAL_REPORT.md`) in `experiments/phase9_6/` all correctly recorded **0.6972**. No data or evaluation code was ever run that produced 0.6698.

#### 2. Threshold Provenance & Validation Isolation
- **Source-Validation Operating Points:**  
  All deployable metrics in Phase 9.6 were derived strictly from the **13,501 NIH ChestX-ray14 validation set** (`PHASE7_F1_OPTIMAL_THRESHOLDS` and `PHASE7_BALANCED_YOUDEN_THRESHOLDS`).
- **Zero External Test Leakage:**  
  CheXpert validation ground-truth labels were **NEVER** used to tune production thresholds.
- **Retrospective CheXpert Thresholds Isolated:**  
  Exploratory post-hoc thresholds tuned on CheXpert (e.g. Cardiomegaly F1-opt at 0.2614, Edema at 0.1200) are explicitly quarantined in `threshold_provenance.csv` under **Category B (External Exploratory)**. They are never presented as independent external validation.

#### 3. Honest Reclassification of DICOM Capabilities
- The label *"clinical-grade DICOM fidelity"* has been formally **downgraded** to **"Standard Linear Windowing & MONOCHROME Rescaling Preprocessor"**.
- While the pipeline robustly handles MONOCHROME1/2, linear WindowCenter/Width, pixel padding, signed arrays, and NaN/Infs, it does **not** support non-linear SIGMOID VOI LUTs, Grayscale Presentation States (GSPS), or multi-frame volume reconstructions.

#### 4. Macro ECE vs. Disease-Specific Prior Shift Breakdown
- The apparent superiority of Isotonic Regression based on Macro ECE alone ($0.1980 \to 0.1543$) is **misleading**.
- In acute high-prevalence diseases, Isotonic calibration **failed catastrophically**:
  - *Cardiomegaly:* ECE increased by **+126%** ($0.1292 \to 0.2921$).
  - *Edema:* ECE increased by **+114%** ($0.0890 \to 0.1905$).
  - *Atelectasis:* ECE increased by **+147%** ($0.1073 \to 0.2657$).
- Isotonic regression should **NOT** be deployed across clinical domains with substantial prior shifts. Per-class temperature scaling remains the safest parametric method ($0.1980 \to 0.1844$ Macro ECE; 100% ranking invariance).

---

### CORRECTED METRICS BENCHMARK (CHEXPERT N=202)

| Disease | Prevalence | In-Domain F1 Thresh | In-Domain Youden Thresh | AUROC | AUPRC | Brier (Raw) | ECE (Raw) | ECE (Per-Class Temp) | ECE (Isotonic) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pneumonia** | 3.96% | 0.5500 | 0.1126 | 0.5348 | 0.0769 | 0.1142 | 0.2043 | 0.1803 | 0.0238 |
| **Pneumothorax** | 3.47% | 0.7700 | 0.2410 | 0.6132 | 0.0586 | 0.2347 | 0.3534 | 0.3535 | 0.0463 |
| **Atelectasis** | 37.13% | 0.6700 | 0.4114 | 0.6925 | 0.5494 | 0.2187 | 0.1073 | 0.0917 | 0.2657 |
| **Edema** | 20.79% | 0.9400 | 0.0790 | 0.7371 | 0.5285 | 0.1437 | 0.0890 | 0.0743 | 0.1905 |
| **Consolidation**| 15.84% | 0.7900 | 0.3162 | 0.8028 | 0.4261 | 0.2159 | 0.3050 | 0.3101 | 0.1072 |
| **Cardiomegaly** | 32.67% | 0.8700 | 0.3750 | 0.8028 | 0.6640 | 0.1771 | 0.1292 | 0.0963 | 0.2921 |
| **ARITHMETIC MACRO** | **18.98%** | — | — | **0.6972** | **0.3839** | **0.1840** | **0.1980** | **0.1844** | **0.1543** |
