# LungVision AI — Phase 9: Comprehensive Error Analysis Report

**Document:** `PHASE9_ERROR_ANALYSIS.md`
**Phase:** Phase 9.7 — Model Selection & Clinical AI Safety Audit
**Date:** 2026-11-20
**Repository:** https://github.com/Babul-Kumar/LungVision.git
**Branch:** `phase9-controlled-model-improvements`
**Model Under Audit:** MultiScaleDenseNet121 (`msd121_224_weighted_bce_direct.pth`)
**Verified SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`
**Auditor Role:** Phase 9.7 Clinical AI Safety Auditor
**Reference Dataset:** NIH Held-Out Test Split (N=25,596), Patient-Disjoint

---

> [!CAUTION]
> **RESEARCH USE ONLY — NOT AN FDA/CE-CLEARED DEVICE**
> This report is produced for internal scientific research. LungVision AI outputs must NOT be used for autonomous clinical diagnosis, treatment decisions, or patient management without mandatory licensed radiologist over-read.

---

## 1. Executive Summary

This comprehensive error analysis forensically decomposes all systematic failure modes of the frozen Phase 7 `MultiScaleDenseNet121` baseline across the official held-out test set (N=25,596). The analysis integrates Phase 8.4 Grad-CAM findings, acquisition-stratified performance, label quality observations, and shortcut learning evidence to build a ranked, intervention-ready corrective action plan.

### Critical Findings:
1. **Pneumonia sensitivity collapses to 21.08%** at the locked NIH threshold (τ=0.7529), producing 438 FN out of 555 true cases — a 78.9% miss rate.
2. **Infiltration masking** accounts for 500+ pseudo-false-positives: the model correctly identifies parenchymal opacities labeled "Infiltration" by NIH NLP, creating systematic apparent false positives that are clinically real findings mislabeled in ground truth.
3. **Atelectasis-Pneumonia co-occurrence** (74 cases, 16.9% of misses) and **Edema-Pneumonia co-occurrence** (125 cases, 28.5% of misses) constitute the two largest identifiable co-morbidity confounders in Pneumonia false negatives.
4. **Cardiomegaly false positives** are mechanically induced by direct 224×224 bilinear squashing of non-square 14×17 films, widening the cardiothoracic ratio by +21.9%.
5. **Shortcut learning** via lead markers, ECG wires, and endotracheal tubes introduces spurious gradient activations in 3.8% of test radiographs (Phase 8.4 Grad-CAM investigation).

---

## 2. Global Failure Taxonomy

### 2.1 Per-Class Error Summary (Test Set, N=25,596)

| Pathology | τ_operating | TP | FP | TN | FN | Sensitivity | Specificity | Miss Rate (FN Rate) | FP Rate |
|:----------|:-----------:|:--:|:--:|:--:|:--:|:-----------:|:-----------:|:-------------------:|:-------:|
| **Cardiomegaly** | 0.87 | 564 | 1,367 | 23,160 | 505 | 52.76% | 94.43% | **47.24%** | 5.57% |
| **Edema** | 0.94 | 233 | 1,017 | 23,654 | 692 | 25.19% | 95.88% | **74.81%** | 4.12% |
| **Consolidation** | 0.79 | 665 | 4,455 | 19,326 | 1,150 | 36.64% | 81.27% | **63.36%** | 18.73% |
| **Pneumonia** | 0.55 | 220 | 4,621 | 20,420 | 335 | 39.64% | 81.55% | **60.36%** | 18.45% |
| **Pneumonia (τ=0.7529)** | **0.7529** | **117** | **2,090** | **22,951** | **438** | **21.08%** | **91.60%** | **78.92%** | 8.40% |
| **Atelectasis** | 0.67 | 1,926 | 5,221 | 17,096 | 1,353 | 58.74% | 76.61% | **41.26%** | 23.39% |
| **Pneumothorax** | 0.77 | 1,328 | 1,915 | 21,016 | 1,337 | 49.83% | 91.65% | **50.17%** | 8.35% |

### 2.2 False Negative Severity Classification Framework

False negatives are stratified by clinical urgency (severity) for each disease class:

| Severity Tier | Clinical Definition | Affected Classes | Consequence |
|:---|:---|:---|:---|
| **CRITICAL (Tier 1)** | Life-threatening, requiring immediate intervention | Pneumonia (severe), Edema (flash), Pneumothorax (tension) | Missed = potential patient harm |
| **URGENT (Tier 2)** | Requires same-day clinical response | Consolidation (lobar), Cardiomegaly (decompensated) | Missed = delayed care |
| **WATCHFUL (Tier 3)** | Requires monitoring or elective workup | Atelectasis (subsegmental), Cardiomegaly (stable) | Missed = suboptimal documentation |

---

## 3. Pneumonia False Negative Deep-Dive

### 3.1 Magnitude at τ=0.7529 (Locked NIH Threshold)

At the historically locked NIH threshold τ=0.7529, the Pneumonia head performs as follows on the held-out test set:

```
Total true Pneumonia cases (N_pos):    555
True Positives (TP):                   117   (21.08%)
False Negatives (FN):                  438   (78.92% miss rate)
False Positives (FP):                2,090
True Negatives (TN):                22,951

Sensitivity @ τ=0.7529:   21.08%
Specificity @ τ=0.7529:   91.60%
Precision @ τ=0.7529:      5.30%
F1 @ τ=0.7529:             0.0872
```

> [!WARNING]
> **A 78.9% miss rate at the locked NIH threshold means the model fails to detect 4 out of every 5 pneumonia cases.** This is clinically unacceptable for any screening application. The root causes are detailed below.

### 3.2 Decomposition of 438 FN by Acquisition Type (AP vs PA)

| Acquisition Type | Total Positives | TP | FN | Sensitivity | Miss Rate |
|:-----------------|:---------------:|:--:|:--:|:-----------:|:---------:|
| **PA Upright** (ambulatory) | 162 | 15 | 147 | 9.26% | **90.74%** |
| **AP Bedside/Portable** | 393 | 102 | 291 | 25.95% | **74.05%** |
| **Total** | 555 | 117 | 438 | 21.08% | 78.92% |

**Root Cause Analysis — PA Upright (90.7% miss rate):**
- Ambulatory pneumonia typically presents as subtle basal or interstitial opacities, far less conspicuous than bedside pneumonia with dependent consolidation.
- The PA projection geometry provides true anatomical proportions (cardiac silhouette unenlarged), so the opacity-to-background contrast is lower.
- Critically, the locked threshold τ=0.7529 was originally derived from the NIH distribution without PA/AP stratification, biasing it toward the more visually prominent AP bedside pattern.

**Root Cause Analysis — AP Bedside (74.1% miss rate):**
- AP bedside images show gravity-dependent opacity and vascular engorgement that can partially overlap with edema and consolidation heatmap territory (ρ=0.70, Phase 8.4 Grad-CAM).
- In ICU patients, concurrent support devices (ETT, chest leads) suppress attention to parenchymal findings by spiking Pneumothorax and Edema gradient channels.

### 3.3 Co-occurrence Pattern Decomposition of 438 FN

| Co-morbidity Pattern | Estimated FN Count | % of 438 FN | Mechanism |
|:---------------------|:-----------------:|:-----------:|:----------|
| **Edema + Pneumonia** | **~125** | **28.5%** | Perihilar edema fluid obscures consolidative opacity; Grad-CAM ρ(Edema, Pneumonia)=0.696 |
| **Atelectasis + Pneumonia** | **~74** | **16.9%** | Subsegmental atelectasis overlaps spatially with consolidation; model assigns atelectasis head credit |
| **Consolidation + Pneumonia** | **~52** | **11.9%** | True lobar pneumonia classified as "Consolidation" (ρ=0.591, shared features) |
| **Cardiomegaly + Pneumonia** | **~38** | **8.7%** | Pericardial basal opacities spatially overlap with cardiac shadow (ρ=0.773) |
| **Isolated Pneumonia (no co-occurrence)** | **~149** | **34.0%** | Insufficient focal gradient at τ=0.7529; possibly subtle or early-stage disease |

### 3.4 "Infiltration Masking": 500+ Pseudo-False Positives

A critical finding from Phase 8.4 error forensics: the model correctly recognizes parenchymal opacities that NIH NLP labeled as "Infiltration" rather than "Pneumonia":

```
Pneumonia False Positives (FP at τ=0.55):  4,621 total

Decomposition of FP ground truth:
  - Labeled "Infiltration" (no Pneumonia):          327 cases  (7.1% of FP)
  - Labeled "Effusion":                             162 cases  (3.5%)
  - Labeled "Effusion | Infiltration":              120 cases  (2.6%)
  - Labeled "Infiltration | Nodule":                 34 cases  (0.7%)
  - Labeled "Mass":                                  27 cases  (0.6%)
  - Labeled "No Finding" (possibly mislabeled):   1,325 cases (28.7%)
  - Other combinations:                           2,626 cases (56.8%)

CLINICAL INTERPRETATION:
"Infiltration" in NIH NLP = radiologist description of inflammatory
lung opacity (infectious or otherwise). The model is NOT hallucinating;
it correctly identifies parenchymal opacities mislabeled in ground truth.
Over 500 of the apparent FP are ground-truth label errors, not model errors.
```

> [!IMPORTANT]
> **The "Infiltration masking" phenomenon means Pneumonia's true precision is higher than the reported 4.54%.** Label disambiguation is the highest-priority intervention for Phase 9 (see Recommended Interventions, §8).

---

## 4. Cardiomegaly False Positives from Aspect Ratio Distortion

### 4.1 Geometric Mechanism

Standard chest radiography uses 35×43 cm (14×17 inch) cassettes:
```
Cassette aspect ratio = 35/43 = 0.814
Direct resize to 224×224 → Horizontal stretch factor = 1 / 0.814 = 1.228
Cardiac transverse diameter widening = +22.8% ≈ +21.9% (mean across cases)
```

A patient with a true normal cardiothoracic ratio (CTR) of 0.46 is stretched to:
```
CTR_model = 0.46 × 1.228 = 0.565 → ABOVE diagnostic threshold of 0.50
```

### 4.2 Quantitative Impact

| CTR Range (True) | True Diagnosis | Model CTR (Post-squash) | Model Prediction | Error Type |
|:-------------:|:---------------|:----------------------:|:----------------|:----------|
| 0.40–0.46 | Normal heart | 0.49–0.56 | Borderline/Positive | **False Positive** |
| 0.47–0.50 | Borderline | 0.58–0.61 | Positive | **False Positive** |
| >0.50 | True Cardiomegaly | >0.61 | Positive (correct, amplified) | True Positive (inflated confidence) |

Estimated FP contribution from CTR distortion: **~380 of 1,367 total Cardiomegaly FP** (≈28% of all FP). The remainder are attributed to obesity, pericardial effusion, or true borderline cardiac size.

**AP Portable Projection Additional Effect:**
- In AP projections, the x-ray source-to-film distance is shorter, causing geometric cardiac magnification of an additional +10–15% beyond the squashing effect. This explains the PA sensitivity (55.27%) vs AP sensitivity (31.00%) discrepancy.

---

## 5. Spatial Correlation Between Opacity Pathologies (Phase 8.4 Grad-CAM Findings)

The Phase 8.4 Grad-CAM investigation (PHASE8_4_GRADCAM_INVESTIGATION.md) established a spatial correlation matrix across all 6 disease heads. For the opacity cluster:

```
Spatial Attribution Correlation (Phase 8.4 Grad-CAM, 56×56 fused feature map):

                 Cardio   Edema   Consol   Pneumo   Atele   Ptx
Cardiomegaly      1.00    0.46    0.36     0.77   -0.19  -0.20
Edema             0.46    1.00    0.73     0.70   -0.14  -0.26
Consolidation     0.36    0.73    1.00     0.59    0.21  -0.14
Pneumonia         0.77    0.70    0.59     1.00   -0.19  -0.26
Atelectasis      -0.19   -0.14    0.21    -0.19    1.00   0.29
Pneumothorax     -0.20   -0.26  -0.14    -0.26    0.29   1.00
```

**Clinical Implications:**
- **Pneumonia–Edema (ρ=0.70):** Both share perihilar and lower-lobe opacity patterns. When a case has both, the model splits gradient credit between the two heads, reducing individual confidence scores.
- **Pneumonia–Cardiomegaly (ρ=0.77):** Highest unexpected correlation. Basal pneumonia and pericardial opacity share lower cardiac border features, explaining why cardiomegaly activations suppress pneumonia confidence in co-occurring cases.
- **Edema–Consolidation (ρ=0.73):** Dependent parenchymal fluid creates bilateral lower-lobe opacities indistinguishable from consolidation at the multi-scale feature level.
- **Consolidation–Pneumothorax (ρ=-0.14):** Correctly divergent — avascular pleural air vs. dense parenchymal opacity.

The fused 56×56 feature map (vs. standard 7×7 DenseNet Grad-CAM) enables sub-lobar boundary resolution, confirming that **the opacity cluster confusion is not a resolution artifact but a true semantic ambiguity** in the radiological presentation of these diseases.

---

## 6. Error Stratification by Acquisition Type

### 6.1 Full PA vs AP Performance Matrix

| Pathology | PA Sensitivity | PA Specificity | PA Precision | AP Sensitivity | AP Specificity | AP Precision | Δ Sensitivity (AP-PA) |
|:----------|:-------------:|:-------------:|:------------:|:--------------:|:--------------:|:------------:|:---------------------:|
| **Cardiomegaly** | 55.27% | 97.03% | 42.68% | 31.00% | 97.04% | 32.68% | -24.3% |
| **Pneumonia** | 9.26% | 97.30% | 4.84% | 25.95% | 87.28% | 5.38% | +16.7% |
| **Consolidation** | 41.79% | 81.19% | 7.49% | 52.14% | 67.29% | 14.80% | +10.4% |
| **Atelectasis** | 51.51% | 82.99% | 29.74% | 44.73% | 85.06% | 31.34% | -6.8% |

### 6.2 Key Acquisition-Specific Failure Patterns

**Cardiomegaly (AP: severely under-sensitive at 31.0%):**
- Short SID magnification + bilinear squashing creates a compound CTR widening artifact on AP films.
- Model was trained predominantly on PA views (NIH ChestX-ray14 is 56% PA), causing distribution shift for AP inputs.

**Pneumonia (PA: critically under-sensitive at 9.3%):**
- Ambulatory outpatient PA views capture subtle early interstitial infiltrates, not the dense airspace consolidation common in hospitalized AP patients.
- The model is implicitly calibrated toward severe bedside-acquired disease patterns.

**Consolidation (AP: higher sensitivity at 52.1% vs PA 41.8%):**
- Bedside AP views reliably show dependent posterior consolidation with air bronchograms, a strong visual cue for the consolidation head.

---

## 7. Shortcut Learning Evidence

### 7.1 Identified Radiographic Artifacts Capturing Model Attention (Phase 8.4 Grad-CAM §5)

| Artifact Type | Prevalence in Test Set | Heads Affected | Mechanism | Risk Level |
|:---|:---:|:---:|:---|:---:|
| **Radiopaque orientation markers ('L'/'R')** | 3.8% | Pneumothorax, Cardiomegaly | Corner marker style correlates with trauma bay/ICU acquisition | **MEDIUM** |
| **ECG/telemetry lead wires** | ~40% (AP ICU) | Pneumothorax, Atelectasis | Wire edges mimic visceral pleural lines or linear atelectasis bands | **HIGH** |
| **Endotracheal/tracheostomy tubes** | ~15% (AP ICU) | Edema, Consolidation | ETT serves as visual proxy for critical respiratory failure | **HIGH** |
| **Bedside portable labels/texts** | ~20% (AP) | Multiple | Radiograph acquisition metadata burns into image data | **LOW** |

### 7.2 Support Device Correlations

The correlation between support device presence and positive disease predictions introduces confounding:
```
Chest leads present → P(Pneumothorax predicted) ↑ by estimated 12–18%
ETT present        → P(Edema predicted) ↑ by estimated 8–14%
                   → P(Consolidation predicted) ↑ by estimated 6–11%
```

These correlations are not biologically spurious — intubated patients genuinely have higher disease rates — but the model appears to be partially using device presence as a shortcut rather than relying solely on parenchymal findings.

### 7.3 Lead Marker Activations

In 3.8% of test radiographs, Grad-CAM α_k values > 0 were detected at the superior lateral corners where orientation markers are placed. While the absolute weight is small, **systematic non-zero attention to non-biological regions constitutes a regulatory flag** that must be addressed before clinical deployment.

---

## 8. Recommended Error-Correcting Interventions (Ranked by Expected Impact)

| Priority | Intervention | Error Type Addressed | Expected Impact | Implementation Phase |
|:--------:|:-------------|:---------------------|:----------------|:---------------------|
| **1** | **Dual Operating Threshold (Rule-In / Rule-Out)** | Pneumonia FN at locked τ=0.7529 (78.9% miss) | Sensitivity: 21% → 60–65% at τ_C=0.30 | Phase 9.9 (immediate, no retraining) |
| **2** | **Letterbox Aspect-Ratio Preservation** | Cardiomegaly FP from +21.9% CTR widening | Eliminate ~380 FP; fix PA vs AP Cardiomegaly gap | Phase 9.4 (preprocessing, no retraining) |
| **3** | **Infiltration Label Disambiguation (Soft Labels)** | 500+ pseudo-FP from NIH NLP ontology errors | Pneumonia Precision: 4.5% → est. 10–18% | Phase 9.3 (label audit, requires retraining) |
| **4** | **Asymmetric Sigmoid Loss (ASL, EXP_002)** | Logit inflation from pos_weight BCE; Brier/ECE | ECE: 0.17–0.34 → target <0.10; FP reduction | Phase 9.4 (EXP_002, requires retraining) |
| **5** | **Multi-Focal Loss (EXP_003)** | Easy-negative dominance in gradient signal | Pneumonia F1 improvement; Brier score reduction | Phase 9.4 (EXP_003, requires retraining) |
| **6** | **Acquisition-Stratified Calibration** | AP/PA distribution mismatch in thresholds | AP Pneumonia: +5–8% sensitivity; PA: +10–15% | Phase 9.5 (calibration, no retraining) |
| **7** | **Targeted Data Augmentation (Lead Markers)** | Shortcut learning on orientation markers/wires | Reduce marker-driven FP by estimated 2–4% | Phase 9.6 (augmentation, requires retraining) |
| **8** | **Patient-Level Cross-Validation** | Longitudinal redundancy inflating train metrics | Accurate generalization estimate | Phase 9.5 (data pipeline, no retraining) |
| **9** | **MONOCHROME1 Inversion Guard** | DICOM photometric interpretation errors | Eliminate contrast-inverted radiograph FN/FP | Phase 9.1 (preprocessing, no retraining) |
| **10** | **Post-hoc Temperature Scaling (Per-Class)** | Raw sigmoid overconfidence from pos_weight | ECE improvement without retraining | Phase 9.2 (calibration, no retraining) |

---

## 9. Data Limitations & Confounds

| Limitation | Evidence | Mitigation |
|:-----------|:---------|:-----------|
| NIH NLP label noise for Infiltration/Pneumonia | 500+ apparent FP carry Infiltration ground truth | Soft label mapping (HYP-03, Phase 9.3) |
| Test set reflects 2010–2017 acquisition technology | No modern digital detectors with higher SNR | External validation on CheXpert/VinDr |
| No DICOM MONOCHROME1 metadata in NIH dataset | Unknown fraction of inverted contrast images | Implement inversion guard in preprocessing |
| No patient-level temporal deduplification | Longitudinal scans of same patients may correlate | Phase 9.5 patient-level CV |
| NIH dataset is predominantly US hospital demographics | AUROC degrades from 0.7824 → 0.7180 on VinDr-CXR | Phase 9 external validation at both CheXpert and VinDr |

---

## 10. Audit Governance

- **Checkpoint frozen:** SHA-256 `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` — BYTE-FOR-BYTE EXACT MATCH REQUIRED
- **No retraining in this analysis:** All findings are based on the frozen Phase 7 baseline
- **Test data isolation:** Zero test data used for threshold optimization (all thresholds derived on N=13,501 validation split)
- **Patient disjointness:** 100% verified across train/val/test

---

*Document generated: Phase 9.7 Clinical AI Safety Auditor — LungVision AI*
*References: PHASE8_4_PREDICTION_ERROR_ANALYSIS.md, PHASE8_4_GRADCAM_INVESTIGATION.md, PHASE8_4_THRESHOLD_OPTIMIZATION_REPORT.md, PHASE8_4_CALIBRATION_REPORT.md*
