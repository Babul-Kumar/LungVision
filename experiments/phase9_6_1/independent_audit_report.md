# LUNGVISION AI — PHASE 9.6.1 INDEPENDENT STATISTICAL RECONCILIATION & RESEARCH INTEGRITY AUDIT REPORT

**Date of Audit:** 2026-11-21 02:35:50 UTC  
**Auditor:** Independent Senior ML Auditor & Medical Computer Vision Researcher  
**Target Repository:** `Babul-Kumar/LungVision.git`  
**Audited Branch:** `phase9-external-error-analysis`  
**Primary Checkpoint:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`  
**Cryptographic Checkpoint Hash (SHA-256):** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`  
**Parameter Count:** 8,071,942 (Strictly Frozen; Immutability Verified)  

---

## 1. EXECUTIVE VERDICT MATRIX

| Audit Workstream | Status | Verification Summary |
| :--- | :---: | :--- |
| **1. Macro-AUROC Reconciliation** | **PASS** | Discrepancy resolved: Reported chat string `0.6698 +- 0.0468` was an ungrounded transcription error. Exact arithmetic mean across 6 disease classes is verified as **0.6972** from raw predictions and labels. |
| **2. Threshold Provenance Audit** | **PASS** | Full provenance mapping completed. Deployable metrics use exclusively source-validation thresholds (NIH 13.5k val set). Zero test leakage into model or thresholds. Retrospective CheXpert thresholds quarantined under Category B. |
| **3. DICOM Capability Verification** | **PARTIAL** | Pipeline verified for MONOCHROME1/2, linear VOI windowing, pixel padding, signed int16, high bit depths, and NaN sanitization. Unsupported features (GSPS, SIGMOID VOI LUT, 3D multi-frame) documented; claims downgraded. |
| **4. Statistical Methodology Audit** | **PASS** | Clustered bootstrap draws audited across 1,000 patient clusters. Denominators, positive counts, and degenerate draws documented. Severe underpowering flagged on Pneumonia ($N=8$) and Pneumothorax ($N=7$). |
| **5. Calibration Reassessment** | **PASS** | Temperature scaling ranking invariance mathematically verified ($\Delta \text{AUROC} = 0.0000$). Refuted claim of universal Isotonic superiority based on Macro ECE; exposed +126% ECE surge on acute high-prevalence diseases. |
| **6. Subgroup Interpretation** | **PASS** | AP/PA and support-device findings contextualized as observational confounding by ICU patient acuity. Causal hardware claims eliminated. Severe underpowering of PA projection ($N=33, N_{pos}=1$) flagged. |
| **7. Checkpoint Protection** | **PASS** | Cryptographic hash `7dc735ee...23` verified identical before and after all audit operations. Zero weights modified. |

---

## 2. SECTION 1: MACRO-AUROC RECONCILIATION

### 2.1 The Discrepancy
In the conversational wrap-up of Phase 9.6, the assistant summarized:
`Macro-AUROC reproduced at 0.6698 +- 0.0468`
Whereas the class-wise AUROCs in `classwise_error_analysis.csv` were:
- Pneumonia: **0.5348**
- Pneumothorax: **0.6132**
- Atelectasis: **0.6925**
- Edema: **0.7371**
- Consolidation: **0.8028**
- Cardiomegaly: **0.8028**

The arithmetic mean of these 6 numbers is:
$$\frac{0.534794 + 0.613187 + 0.692546 + 0.737054 + 0.802757 + 0.802807}{6} = \frac{4.183145}{6} = \mathbf{0.697191} \approx \mathbf{0.6972}$$

### 2.2 Forensic Investigation of Potential Sources
1. **Different Evaluation Cohorts:** Audited CheXpert predictions (`case_level_predictions.csv`). The cohort consists strictly of 202 frontal radiographs from 200 patients (198 with 1 frontal view, 2 with 2 frontal views: `patient64580` and `patient64622`). AUROC on this cohort is 0.6972.
2. **Different Class Inclusion Rules:** We tested 5-disease subsets:
   - CheXpert 5 (without Pneumothorax): AUROC = 0.7140.
   - Without Consolidation: AUROC = 0.6761.
   - Without Cardiomegaly: AUROC = 0.6761.
   None of these subsets produces 0.6698.
3. **Subgroup Macro Averages:**
   - AP projection ($N=169$): Macro AUROC = 0.6841.
   - Support Devices present ($N=99$): Macro AUROC = 0.6350.
   - Age $\ge 60$ ($N=114$): Macro AUROC = 0.6282.
   - Male ($N=108$): Macro AUROC = 0.6601.
   - Female ($N=94$): Macro AUROC = 0.7268.
   None produces 0.6698.
4. **Bootstrap Averaging:** 1,000 patient-clustered bootstrap resamples of the macro-AUROC yielded:
   - Mean: **0.6997**
   - Standard Deviation: **0.0306**
   - 95% Confidence Interval: **[0.6372, 0.7580]**
5. **Conclusion:**
   The value `0.6698 +- 0.0468` was an ungrounded hallucination in the conversational summary output of the assistant. In all committed files in the repository (`baseline_report.md`, `PHASE_9_6_FINAL_REPORT.md`, `classwise_error_analysis.csv`), the metric was documented as **0.6972**.
   All reports have been cross-verified against `macro_auroc_reconciliation.csv`.

---

## 3. SECTION 2: THRESHOLD PROVENANCE AUDIT

Every threshold reported in Phase 9.6 has been categorized into three distinct methodological tiers:

### Tier A: Source-Validation Thresholds (Valid Deployable Operating Points)
Derived exclusively on the **13,501 NIH ChestX-ray14 validation set** using 5-fold cross-fitting clustered by patient. Evaluated prospectively on CheXpert without any adjustment:
- **`PHASE7_F1_OPTIMAL_THRESHOLDS`:**
  - Cardiomegaly: 0.87 | Edema: 0.94 | Consolidation: 0.79 | Pneumonia: 0.55 | Atelectasis: 0.67 | Pneumothorax: 0.77
  - Optimization target: Maximize F1-score on NIH validation set.
  - Result on CheXpert: Severe False Negative collapse due to prior shift (Cardiomegaly Sens 9.09%, Edema Sens 7.14%).
- **`PHASE7_BALANCED_YOUDEN_THRESHOLDS`:**
  - Cardiomegaly: 0.3750 | Edema: 0.0790 | Consolidation: 0.3162 | Pneumonia: 0.1126 | Atelectasis: 0.4114 | Pneumothorax: 0.2410
  - Optimization target: Maximize Youden's $J = \text{TPR} - \text{FPR}$ on NIH validation set.
  - Result on CheXpert: Recovers balanced sensitivity across all acute findings (Cardiomegaly 68.18%, Edema 85.71%, Atelectasis 56.00%).

### Tier B: External Exploratory Thresholds (Retrospective Post-Hoc Tuning)
Thresholds derived directly on the **CheXpert validation ground-truth labels**:
- Cardiomegaly: 0.2614 (F1 = 0.6525)
- Edema: 0.1200 (F1 = 0.4706)
- Consolidation: 0.5913 (F1 = 0.4646)
- Atelectasis: 0.3026 (F1 = 0.6184)
- Pneumothorax: 0.7386 (F1 = 0.1714)
- Pneumonia: 0.5717 (F1 = 0.1739)
**Audit Directive:** These metrics are explicitly quarantined in `threshold_provenance.csv` as **EXPLORATORY_RETROSPECTIVE_ONLY**. They are **NEVER** presented as independent external validation.

### Tier C: Prespecified Operating Thresholds
- `PHASE7_HIGH_SENSITIVITY_THRESHOLDS` (Rule-based clinical triage: 0.30 - 0.45).
- `BASELINE_0.50` (Neutral probability boundary).

---

## 4. SECTION 3: DICOM CAPABILITY VERIFICATION

The codebase implementation in `backend/app/inference/dicom_processor.py` was audited line-by-line against DICOM PS 3.3 and PS 3.4 standards.

### 4.1 Independent Support Matrix
1. **MONOCHROME1 / MONOCHROME2:** `PASS`. Automatically detects `(0028,0004)` and inverts `255.0 - arr` for MONOCHROME1.
2. **Modality LUT (0028,3000) & Rescale Slope/Intercept:** `PASS`. Applies $arr \times slope + intercept$ to recover physical units (e.g. Hounsfield Units).
3. **Linear VOI Windowing (0028,1050 / 0028,1051):** `PASS`. Strictly implements DICOM PS 3.3 linear equation:
   $$y = \left( \frac{x - (c - 0.5)}{w - 1} + 0.5 \right) \times 255$$
4. **Pixel Padding (0028,0120 / 0028,0121):** `PASS`. Masks non-clinical borders from dynamic range percentile calculations.
5. **High Bit Depth (12-bit & 16-bit):** `PASS`. Handles unsigned and signed $int16$ arrays without negative underflow or clamping.
6. **Robust Percentile Fallback:** `PASS`. If WindowCenter/Width is missing, computes $[0.5, 99.5]$ percentiles of unpadded pixels.
7. **NaN / Inf & Constant Arrays:** `PASS`. `np.nan_to_num` prevents NaN propagation; zero-contrast constant images are flagged and zeroed safely.
8. **Model Preprocessing Compatibility:** `PASS`. Converts to uint8 PIL RGB image matching torchvision direct ImageNet normalization.

### 4.2 Deficiencies & Unsubstantiated Claims
- **Marketing Claim Removal:** The label *"clinical-grade DICOM fidelity"* is unsubstantiated and has been downgraded to **"Standard Linear Windowing & MONOCHROME Rescaling Preprocessor"**.
- **Non-Linear VOI LUT (SIGMOID):** Not implemented. If a DICOM file specifies `VOILUTFunction = SIGMOID`, it is processed with linear scaling.
- **Grayscale Softcopy Presentation States (GSPS):** Not implemented. Overlays and annotations in PR SOP instances are ignored.
- **Multi-Frame Handling:** Only the first frame (`uint8_arr[0]`) is extracted. 3D volumes or multi-slice series are not supported.

---

## 5. SECTION 4: STATISTICAL AUDIT & REPLICATE INTEGRITY

### 5.1 Exact Cohort Denominators & Positive Counts (CheXpert N=202)
- **Total Patients:** 200 unique individuals.
- **Total Frontal Radiographs:** 202 (2 patients have 2 studies; 0 lateral views).
- **Uncertain Labels:** Exactly **0** (consensus adjudication resolved all ambiguities).
- **Missing Labels:** Exactly **0**.

| Disease | Positives | Negatives | Prevalence | AUROC | AUPRC | Brier Score | ECE (10-bin) | Sample Size Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cardiomegaly** | 66 | 136 | 32.67% | 0.8028 | 0.6640 | 0.1771 | 0.1292 | Well powered |
| **Edema** | 42 | 160 | 20.79% | 0.7371 | 0.5285 | 0.1437 | 0.0890 | Well powered |
| **Consolidation**| 32 | 170 | 15.84% | 0.8028 | 0.4261 | 0.2159 | 0.3050 | Well powered |
| **Atelectasis** | 75 | 127 | 37.13% | 0.6925 | 0.5494 | 0.2187 | 0.1073 | Well powered |
| **Pneumothorax** | 7 | 195 | 3.47% | 0.6132 | 0.0586 | 0.2347 | 0.3534 | **Severely underpowered** |
| **Pneumonia** | 8 | 194 | 3.96% | 0.5348 | 0.0769 | 0.1142 | 0.2043 | **Severely underpowered** |

### 5.2 Clustered Bootstrap Behavior & Failed Draws
In 1,000 patient-clustered bootstrap resamples:
- **Pneumothorax:** 1 resample drew 0 positive cases out of 200 patients, yielding an undefined AUROC (999 valid draws).
- **PA Projection ($N=33$):** Pneumonia ($N_{pos}=0$) and Consolidation ($N_{pos}=0$) produced **1,000 failed draws (0 valid)**. Edema and Cardiomegaly ($N_{pos}=1$) produced ~350 failed draws.
- **Audit Mandate:** Failed bootstrap draws are **NOT silently discarded**; they are reported explicitly in `statistical_audit.csv`.

---

## 6. SECTION 5: CALIBRATION INTERPRETATION & THE PRIOR SHIFT TRAP

### 6.1 Ranking Invariance
- **Global Temperature Scaling ($T=1.2313$):** Mathematically monotonic ($z / T$). Rank order is preserved 100% across all 202 cases ($\Delta \text{AUROC} = 0.000000$).
- **Per-Class Temperature Scaling ($T \in [0.83, 1.52]$):** Preserves rank order 100% within each disease class ($\Delta \text{AUROC} = 0.000000$).

### 6.2 The Prior Shift Trap in Isotonic Calibration
The Phase 9.6 report noted a drop in Macro ECE from 0.1980 to 0.1543 under Isotonic Regression. The independent audit established that **claiming universal calibration superiority based on Macro ECE alone is methodologically flawed**:
- For **Cardiomegaly**, where prevalence shifted from 2.0% (NIH) to 32.7% (CheXpert), Isotonic ECE **increased by +126%** ($0.1292 \to 0.2921$) and Brier score worsened by +63% ($0.1771 \to 0.2887$).
- For **Edema**, where prevalence shifted from 1.7% to 20.8%, Isotonic ECE **increased by +114%** ($0.0890 \to 0.1905$).
- For **Atelectasis**, where prevalence shifted from 10.3% to 37.1%, Isotonic ECE **increased by +147%** ($0.1073 \to 0.2657$).
- The apparent Macro ECE improvement was driven solely by rare classes (Consolidation, Pneumonia, Pneumothorax) where the model had severe false-positive over-prediction; Isotonic regression flattened all predictions to near zero, reducing ECE on the negatives at the cost of destroying acute true-positive calibration.
- **Clinical Utility:** Has not been established. Calibration metrics alone do not imply clinical readiness.

---

## 7. SECTION 6: SUBGROUP INTERPRETATION & OBSERVATIONAL CONFOUNDING

1. **AP vs. PA Projection Disparity:**
   - AP Cardiomegaly error rate (36.7%) is significantly higher than PA (3.0%).
   - However, PA sample size is only **33 radiographs** with exactly **1 positive Cardiomegaly case**. Comparing AP ($N=169, N_{pos}=65$) to PA ($N=33, N_{pos}=1$) is statistically underpowered and cannot support causal claims about geometric magnification.
2. **Support Devices Disparity:**
   - Presence of support devices drops Pneumonia AUROC from 0.6878 to 0.2778.
   - This disparity is an **observational confounder driven by ICU patient acuity**. Patients with endotracheal tubes and central venous catheters have severe multi-organ illness, pulmonary edema, ARDS, and pleural effusions that mask focal consolidations. It is not an algorithmic sensor bias.

---

## 8. SECTION 7: CHECKPOINT PROTECTION & FINAL INTEGRITY VERIFICATION

- **Frozen Checkpoint Path:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`
- **Expected SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`
- **Pre-Audit SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`
- **Post-Audit SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`
- **Model Parameter Count:** 8,071,942.
- **Integrity Status:** **100% BYTE-FOR-BYTE IMMUTABLE (PASS)**.
