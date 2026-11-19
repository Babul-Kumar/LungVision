# LungVision AI — Phase 9: Remaining Risk Register

**Document:** `PHASE9_REMAINING_RISKS.md`
**Phase:** Phase 9.7 — Model Selection & Clinical AI Safety Audit
**Date:** 2026-11-20
**Repository:** https://github.com/Babul-Kumar/LungVision.git
**Branch:** `phase9-controlled-model-improvements`
**Risk Auditor:** Phase 9.7 Clinical AI Safety Auditor
**Status:** FORMAL PHASE 9 RISK REGISTER — SUPERSEDES PHASE8_4_REMAINING_RISKS.md

---

> [!CAUTION]
> ## ⚠️ CLINICAL SAFETY DISCLAIMER — RESEARCH USE ONLY
>
> **LungVision AI is an experimental research engine developed to evaluate computer vision methodologies on public chest imaging benchmarks.**
>
> - **LungVision AI is NOT an FDA-cleared medical device.**
> - **LungVision AI has NOT received CE marking or any equivalent international regulatory approval.**
> - **LungVision AI outputs MUST NOT be used for autonomous clinical diagnosis, treatment decisions, medication administration, or patient discharge without mandatory over-read by a licensed radiologist or attending physician.**
> - **This system is classified Research Use Only (RUO) and is intended solely for scientific evaluation and academic research.**
>
> Any use of LungVision AI outputs in direct patient care without licensed physician over-read constitutes misuse of research software and is strictly prohibited.

---

## 1. Risk Register Overview

| Total Risks | Critical | High | Medium | Low | Open | Mitigated (Phase 9) |
|:-----------:|:--------:|:----:|:------:|:---:|:----:|:-------------------:|
| **9** | 0 | 4 | 4 | 1 | 7 | 2 (partial) |

### Risk Severity Definitions

| Severity | Description |
|:---------|:------------|
| **CRITICAL** | Systemic patient safety failure; immediate halt of any deployment |
| **HIGH** | Significant diagnostic error potential; requires pre-deployment mitigation |
| **MEDIUM** | Moderate performance impact; must be tracked and mitigated before Phase 10 |
| **LOW** | Minor, isolated impact; monitor and address opportunistically |

---

## 2. Active Risk Register

---

### RISK-9.1 — Label Noise: Infiltration/Pneumonia Ontological Ambiguity

| Field | Value |
|:------|:------|
| **Risk ID** | RISK-9.1 |
| **Category** | Dataset Quality / Ground Truth Validity |
| **Severity** | 🔴 **HIGH** |
| **Likelihood** | **CERTAIN** (confirmed in Phase 8.4 error analysis) |
| **Phase 8.4 Reference** | PHASE8_4_PREDICTION_ERROR_ANALYSIS.md §3.2 |

**Description:**
NIH ChestX-ray14 uses NLP text-mining to generate disease labels from radiology reports. The NIH ontology separates "Infiltration" from "Pneumonia" as distinct labels. However, clinical radiologists routinely describe bacterial pneumonia as an "infiltrate" in report text, causing thousands of true pneumonia cases to be labeled only as "Infiltration" (not "Pneumonia") in ground truth.

**Quantified Impact:**
- 500+ apparent Pneumonia false positives (FP) in held-out test set are cases where the model correctly recognizes parenchymal opacity but ground truth labels them "Infiltration"
- Exact decomposition: 327 FP carry "Infiltration" label; 120 carry "Effusion | Infiltration"; 34 carry "Infiltration | Nodule"
- True Pneumonia precision is artificially depressed from its actual value (~10–18% estimated) to the reported 4.54%
- True Pneumonia AUROC (0.6818) is similarly confounded — the model is penalized for correct predictions

**Risk Consequence:**
If label noise is not corrected, EXP_002 and EXP_003 candidates trained on the noisy ground truth will inherit the same systematic penalty. Apparent metrics will be pessimistic, and the clinical safety of a correctly-functioning model will be understated.

**Mitigations:**
1. **Phase 9.3 Label Audit** (`backend/app/services/phase9_label_audit.py`): Map "Infiltration" cases to soft probabilistic targets: y_pneumonia=0.40 for radiographs labeled "Infiltration" without "Pneumonia"
2. **Soft Label Cross-Entropy:** Use KL-divergence regularized binary cross-entropy with continuous targets during EXP_002/003 retraining
3. **Stratified Metric Reporting:** Report Pneumonia metrics separately for (a) cases labeled Pneumonia only, (b) cases labeled Infiltration without Pneumonia, (c) all others
4. **Independent Radiologist Review:** Commission ground-truth review of a 500-case stratified sample from the apparent FP set

**Residual Risk (Post-Mitigation):** MEDIUM (some ontology ambiguity is irreducible without full expert re-annotation)

---

### RISK-9.2 — Aspect Ratio Distortion in Production Inference

| Field | Value |
|:------|:------|
| **Risk ID** | RISK-9.2 |
| **Category** | Preprocessing / Geometric Fidelity |
| **Severity** | 🔴 **HIGH** |
| **Likelihood** | **CERTAIN** (affects all non-square inputs — 100% of standard film radiographs) |
| **Phase 8.4 Reference** | PHASE8_4_PREPROCESSING_PARITY_REPORT.md, PHASE8_4_REMAINING_RISKS.md RSK-8.4-02 |

**Description:**
Direct bilinear resize of 14×17 inch (35×43 cm) chest radiograph films to 224×224 pixels horizontally stretches the image by a factor of 1.228, widening the cardiothoracic ratio (CTR) by **+21.9%** (arithmetic mean across NIH test set aspect ratios).

**Quantified Impact:**
- A patient with a true normal CTR of 0.46 appears as CTR=0.565 after squashing → falsely crosses the Cardiomegaly threshold (CTR > 0.50)
- Estimated **~380 of 1,367 total Cardiomegaly FP** are attributable to this geometric distortion (~28% of all Cardiomegaly false positives)
- AP bedside projection compounds this effect with source-to-film distance magnification (+10–15% additional cardiac widening)
- Cardiomegaly AP sensitivity (31.0%) vs PA sensitivity (55.3%) gap is partly attributable to this systematic distortion

**Risk Consequence:**
In production, any real-world radiograph input from non-square DICOM sensors (virtually all clinical CR/DR systems) will be systematically distorted. Cardiomegaly predictions will be unreliable unless preprocessing is corrected.

**Mitigation:**
- **Adopt letterbox aspect-ratio-preserving preprocessing in Phase 9.4** (`backend/app/inference/phase9_preprocessing.py` VARIANT_B: letterbox_bilinear or VARIANT_C: letterbox_lanczos)
- Zero-padding ensures cardiac geometry is preserved; CTR deviation ≤ ±0.5% across all standard DICOM aspect ratios
- All EXP_002/EXP_003 training runs must use letterbox preprocessing (not direct bilinear) to ensure production-training consistency

**Residual Risk (Post-Mitigation):** LOW (letterbox eliminates geometric distortion; residual risk from padding interpolation artifacts is minor)

---

### RISK-9.3 — Logit Inflation from Positive Class Weighting

| Field | Value |
|:------|:------|
| **Risk ID** | RISK-9.3 |
| **Category** | Calibration / Statistical Validity |
| **Severity** | 🔴 **HIGH** |
| **Likelihood** | **CERTAIN** (mathematical consequence of weighted BCE training) |
| **Phase 8.4 Reference** | PHASE8_4_CALIBRATION_REPORT.md §2, §3 |

**Description:**
Training with positive-class weighting (`pos_weight`) in Binary Cross-Entropy loss induces a systematic logit shift of Δz = +ln(pos_weight). The model's raw sigmoid outputs are NOT calibrated probabilities:

```
Mathematical derivation:
  Gradient equilibrium:  E[∂L/∂z] = 0 → σ(z*) = w+ · π / (1 + (w+ - 1)π)
  Logit shift:           Δz = +ln(w+)

Quantified shifts:
  Pneumonia    (w+ ≈ 46.1): Δz ≈ +3.83 → p_model(0.75) ≡ p_true(4.9%)
  Edema        (w+ ≈ 26.7): Δz ≈ +3.28 → p_model(0.75) ≡ p_true(8.3%)
  Cardiomegaly (w+ ≈ 23.0): Δz ≈ +3.14 → p_model(0.95) ≡ p_true(26.6%)
```

**Quantified Impact:**
- Macro ECE-10 = 0.2265 (heavily overconfident)
- Highest single-class ECE: Consolidation 0.3412, Atelectasis 0.2641
- Clinical consequence: displaying raw sigmoid as "82% probability" is a clinically dangerous misrepresentation
- 4,621 Pneumonia FP at τ=0.55 are partly attributable to inflated logit scores crossing threshold

**Mitigations:**
1. **Phase 9.2 Calibration** (`phase9_preprocessing.py` → `Phase9CalibrationEngine`): Apply per-class temperature scaling (T per class fitted on validation logits), which analytically subtracts approximately ln(pos_weight) from each logit
2. **ASL Loss (EXP_002):** Asymmetric sigmoid loss inherently suppresses easy-negative gradient, reducing systematic inflation
3. **Isotonic Regression** (for classes with n_positive > 200 — see RISK-9.7): Non-parametric monotonic recalibration on validation probabilities
4. **UI Presentation:** Never display raw percentages as probabilities; display calibrated verbal risk tiers (Low/Borderline/High Suspicion)

**Residual Risk (Post-Mitigation):** MEDIUM (temperature scaling reduces ECE significantly but cannot fully compensate without retraining; retraining with ASL/Focal addresses root cause)

---

### RISK-9.4 — AP/PA Acquisition Shift

| Field | Value |
|:------|:------|
| **Risk ID** | RISK-9.4 |
| **Category** | Distribution Shift / Generalization |
| **Severity** | 🟡 **MEDIUM** |
| **Likelihood** | **HIGH** (confirmed in Phase 8.4 subgroup analysis) |
| **Phase 8.4 Reference** | PHASE8_4_PREDICTION_ERROR_ANALYSIS.md §4.1 |

**Description:**
NIH ChestX-ray14 is 56% PA projection and 44% AP projection. The model implicitly calibrates toward PA-view presentation patterns. This creates a systematic performance asymmetry when deployed on populations with different AP/PA distributions (e.g., ICU-heavy settings = predominantly AP).

**Quantified Impact:**

| Pathology | PA Sensitivity | AP Sensitivity | Gap |
|:----------|:--------------:|:--------------:|:---:|
| Cardiomegaly | 55.27% | 31.00% | -24.3% |
| Pneumonia | 9.26% | 25.95% | +16.7% |
| Consolidation | 41.79% | 52.14% | +10.4% |

**Mitigations:**
1. **Acquisition-Stratified Evaluation:** Report all Phase 10 candidate metrics separately for AP and PA subsets
2. **Acquisition-Stratified Thresholds:** Derive separate Operating Points for AP and PA views (Phase 9.5)
3. **Acquisition-Stratified Augmentation:** Balance AP/PA representations in EXP_002/003 training batches
4. **DICOM Metadata Extraction:** Parse ViewPosition DICOM tag to flag acquisition type per inference request

**Residual Risk (Post-Mitigation):** LOW-MEDIUM (stratified thresholds substantially reduce gap; full elimination requires PA-specific fine-tuning)

---

### RISK-9.5 — Longitudinal Patient Redundancy

| Field | Value |
|:------|:------|
| **Risk ID** | RISK-9.5 |
| **Category** | Data Leakage / Validation Integrity |
| **Severity** | 🟡 **MEDIUM** |
| **Likelihood** | **HIGH** (NIH ChestX-ray14 contains multiple visits per patient) |
| **Phase 8.4 Reference** | PHASE8_4_DATASET_QUALITY_AUDIT.md |

**Description:**
NIH ChestX-ray14 contains up to 54 radiographs per patient (longitudinal follow-up scans). Standard random 70/10/20 splitting by image (not patient) may place different scans from the same patient into training, validation, and test splits simultaneously. This inflates generalization metrics because the model has seen similar anatomy from the same patient during training.

**Quantified Impact:**
- Estimated optimistic bias: Macro AUROC may be inflated by 0.02–0.05 on affected classes
- Validation set performance (macro AUROC 0.8197) is likely optimistic relative to true patient-independent generalization
- Phase 8.4 confirmed patient-level disjointness in the OFFICIAL held-out test split, but the validation split composition is less certain

**Mitigations:**
1. **Patient-Level Cross-Validation (Phase 9.5):** Re-derive performance estimates using stratified patient-level k-fold CV (k=5)
2. **Patient-Level Split Verification:** Audit NIH patient_id field to confirm zero overlap in training/val/test for EXP_002/003
3. **Official NIH Test Split as Anchor:** Always use the official held-out test split (N=25,596, 100% patient-disjoint confirmed) as the primary benchmark

**Residual Risk (Post-Mitigation):** LOW (patient-level CV and confirmed disjoint test set provide reliable estimates)

---

### RISK-9.6 — Shortcut Learning (Lead Markers, Support Devices)

| Field | Value |
|:------|:------|
| **Risk ID** | RISK-9.6 |
| **Category** | Explainability / Shortcut Learning |
| **Severity** | 🟡 **MEDIUM** |
| **Likelihood** | **MODERATE** (confirmed in 3.8% of test radiographs) |
| **Phase 8.4 Reference** | PHASE8_4_GRADCAM_INVESTIGATION.md §5 |

**Description:**
Phase 8.4 Grad-CAM analysis identified three categories of non-biological artifacts that capture partial model attention:
1. **Radiopaque orientation markers ('L'/'R'):** Appear in 3.8% of test radiographs with non-zero Grad-CAM weight (α_k > 0)
2. **ECG/telemetry lead wires:** In AP ICU radiographs, wire edges mimic visceral pleural lines or linear atelectasis bands, spuriously activating Pneumothorax and Atelectasis heads
3. **Endotracheal/tracheostomy tubes:** ETT serves as visual proxy for critical respiratory failure, triggering Edema and Consolidation predictions based on device presence rather than parenchymal findings

**Risk Consequence:**
In deployment, the correlation between support device use and disease labels (which is genuine — intubated patients ARE sicker) can cause the model to predict disease based on device presence alone, without true parenchymal evidence. This becomes a clinical safety issue in contexts where the device is present for unrelated reasons (e.g., postoperative monitoring).

**Mitigations:**
1. **Targeted Augmentation (Phase 9.6):** Train EXP_002/003 with augmentation that randomly erases orientation marker regions
2. **Device-Stratified Evaluation:** Report metrics separately for radiographs with/without ETT, chest leads
3. **Grad-CAM Monitoring:** Flag inferences where >10% of attribution mass falls outside the lung parenchyma
4. **UI Warning:** Display mandatory disclaimer: *"Explainability heatmaps indicate neural network feature sensitivity and do not represent verified radiologist segmentations or confirmed pathology margins."*

**Residual Risk (Post-Mitigation):** LOW-MEDIUM (augmentation reduces but cannot fully eliminate shortcut correlations given genuine disease-device co-occurrence)

---

### RISK-9.7 — Calibration Overfitting on Small Positive Counts

| Field | Value |
|:------|:------|
| **Risk ID** | RISK-9.7 |
| **Category** | Calibration / Statistical |
| **Severity** | 🟢 **LOW** |
| **Likelihood** | **MODERATE** (affects Edema, Pneumonia on small validation splits) |
| **Phase 8.4 Reference** | PHASE8_4_CALIBRATION_REPORT.md §5 |

**Description:**
Isotonic regression calibration fits a non-parametric piecewise-constant function to observed calibration bins. With few positive examples, isotonic regression overfits to noise in the reliability diagram, producing unreliable probability mappings that are worse than simpler temperature scaling.

**Quantified Impact:**
- Pneumonia validation positives ≈ 293 (at 2.17% prevalence × N=13,501) — borderline for reliable isotonic regression
- Edema validation positives ≈ 487 — marginal
- Cardiomegaly validation positives ≈ 565 — acceptable

**Mitigation:**
- **Apply isotonic regression ONLY for classes with n_positive > 200 on validation set**
- For classes below threshold (Pneumonia, Edema at small splits): use temperature scaling (single parameter T, less prone to overfitting)
- Cross-validate calibrator with leave-one-out on validation bins; reject if calibrated ECE > raw ECE

**Residual Risk (Post-Mitigation):** VERY LOW

---

### RISK-9.8 — External Validation Label Mapping Errors

| Field | Value |
|:------|:------|
| **Risk ID** | RISK-9.8 |
| **Category** | External Validation / Label Quality |
| **Severity** | 🟡 **MEDIUM** |
| **Likelihood** | **MODERATE** (CheXpert and VinDr use different ontologies) |
| **Phase 8.4 Reference** | PHASE8_4_VALIDATION_RESULTS.md §4 |

**Description:**
When evaluating on CheXpert or VinDr-CXR, disease labels must be mapped to the NIH 6-class taxonomy used by LungVision AI. CheXpert's label ontology includes "Lung Opacity" as a super-category covering both Consolidation and Atelectasis; VinDr uses multi-reader consensus with 14 classes requiring manual mapping. Incorrect mapping silently degrades apparent external AUROC.

**Mitigations:**
1. **Manual Label Mapping Review:** Commission explicit clinical review of CheXpert→NIH and VinDr→NIH label mappings before Phase 10 external validation
2. **Conservative Mapping:** When a CheXpert/VinDr class ambiguously maps to multiple NIH classes, report results with both inclusive and exclusive mappings
3. **Document Mapping Table:** Publish the exact label equivalence table in Phase 10 external validation report

**Residual Risk (Post-Mitigation):** LOW

---

### RISK-9.9 — Production Threshold Frozen at Suboptimal Value

| Field | Value |
|:------|:------|
| **Risk ID** | RISK-9.9 |
| **Category** | Clinical Deployment / Threshold Governance |
| **Severity** | 🔴 **HIGH** |
| **Likelihood** | **CERTAIN** (locked NIH historical thresholds are confirmed suboptimal for Pneumonia) |
| **Phase 8.4 Reference** | PHASE8_4_THRESHOLD_OPTIMIZATION_REPORT.md §1–3 |

**Description:**
The historically locked NIH thresholds (Pneumonia τ=0.7529, Edema τ=0.877, etc.) were established without systematic optimization on patient-disjoint validation data. At τ=0.7529, Pneumonia sensitivity collapses to **21.08%** (438 FN out of 555 cases) — a 78.9% miss rate that is clinically unacceptable for any screening use case.

**Quantified Impact:**

| Clinical Mode | Required Sensitivity | Threshold | Achieved Sensitivity |
|:--------------|:--------------------:|:---------:|:--------------------:|
| **ICU Triage (Rule-Out)** | ≥60% | τ_C = 0.30 | 62.70% |
| **Standard Documentation** | ≥40% | τ_A = 0.55 | 39.64% |
| **Locked NIH Historical** | — | τ = 0.7529 | **21.08%** |

**Mitigation:**
1. **Adopt Dual Threshold Architecture (Rule-In / Rule-Out):**
   - **τ_rule_out** (High Sensitivity): For triage/screening — alert clinician if any risk; err on side of caution
   - **τ_rule_in** (High Specificity): For documentation/reporting — high confidence threshold
2. **Explicitly retire locked NIH thresholds** as production defaults; replace with Phase 8.4 validated Operating Points
3. **Threshold Governance Gate:** Any threshold change must be documented, versioned, and validated on held-out data
4. **UI Transparency:** Display which operating point is active and its clinical interpretation at all times

**Residual Risk (Post-Mitigation):** MEDIUM (dual threshold addresses the most critical use case gap; optimal threshold always depends on deployment prevalence, which varies by institution)

---

## 3. Risk Heat Map

```
SEVERITY vs LIKELIHOOD

         CERTAIN    HIGH    MODERATE    LOW
CRITICAL  │         │          │        │
──────────┼─────────┼──────────┼────────┤
HIGH      │ R-9.3   │ R-9.1    │        │
          │ R-9.9   │ R-9.2    │        │
──────────┼─────────┼──────────┼────────┤
MEDIUM    │         │ R-9.4    │ R-9.6  │ R-9.8
          │         │ R-9.5    │        │
──────────┼─────────┼──────────┼────────┤
LOW       │         │          │ R-9.7  │
──────────┴─────────┴──────────┴────────┘

Legend: R-9.X = RISK-9.X identifier
```

---

## 4. Risk Resolution Roadmap

| Risk ID | Severity | Phase 9 Mitigation Status | Phase 10 Action Required |
|:--------|:--------:|:------------------------:|:------------------------|
| RISK-9.1 | HIGH | 🔄 **IN PROGRESS** (Phase 9.3 label audit implemented) | Full soft-label retraining in EXP_002/003 |
| RISK-9.2 | HIGH | 🔄 **IN PROGRESS** (Phase 9.1 letterbox implemented) | Integrate letterbox into EXP_002/003 training |
| RISK-9.3 | HIGH | 🔄 **IN PROGRESS** (Phase 9.2 calibration engine implemented) | Apply to best candidate after training |
| RISK-9.4 | MEDIUM | ⏳ **PENDING** | Acquisition-stratified thresholds in Phase 10.6 |
| RISK-9.5 | MEDIUM | ⏳ **PENDING** | Patient-level CV in Phase 10.5 |
| RISK-9.6 | MEDIUM | ⏳ **PENDING** | Augmentation strategy in EXP_002/003 training |
| RISK-9.7 | LOW | ✅ **MITIGATED** (n>200 guard in Phase9CalibrationEngine) | Monitor on each new training run |
| RISK-9.8 | MEDIUM | ⏳ **PENDING** | Manual label review before Phase 10 external validation |
| RISK-9.9 | HIGH | 🔄 **IN PROGRESS** (dual threshold defined in Phase 8.4) | Formal dual-threshold governance in Phase 10.10 |

---

## 5. Regulatory & Clinical Governance Statement

### 5.1 Research Use Only Declaration

> **LungVision AI — Research Use Only (RUO)**
>
> This system has been developed exclusively for scientific research purposes to evaluate multi-label chest radiograph classification methodologies using the NIH ChestX-ray14 public dataset.
>
> LungVision AI:
> - **Has NOT received FDA 510(k) clearance, De Novo authorization, or PMA approval**
> - **Has NOT received CE mark under the EU Medical Device Regulation (MDR 2017/745)**
> - **Has NOT received approval from any national health authority for clinical use**
> - **Is NOT intended, designed, or validated for use as a clinical diagnostic tool**
>
> Any institutional use of LungVision AI for patient care decisions requires independent IRB review, independent clinical validation on institution-specific data, and explicit written authorization from the LungVision AI development team and institutional leadership.

### 5.2 Mandatory Safeguards Before Any Pilot Deployment

1. **Radiologist Over-Read Requirement:** Every AI flag must be reviewed by a licensed radiologist before any clinical action
2. **Confidence Tier Display:** Raw probabilities must NEVER be displayed; only calibrated verbal risk tiers
3. **Operating Point Disclosure:** The active operating point (triage vs documentation mode) must be prominently displayed
4. **Audit Trail:** Every inference must log the checkpoint SHA-256, timestamp, preprocessing variant, and operating point
5. **Grad-CAM Disclaimer:** Any heatmap display must include the mandated overlay disclaimer

### 5.3 Contact & Escalation

For safety concerns, risk escalations, or clinical incident reports related to LungVision AI:
- Consult the LungVision AI development team and IRB before any clinical pilot
- Document all incidents with the full inference audit log (SHA-256, timestamp, raw outputs)

---

*Document generated: Phase 9.7 Clinical AI Safety Auditor — LungVision AI*
*References: PHASE8_4_REMAINING_RISKS.md, PHASE8_4_PREDICTION_ERROR_ANALYSIS.md, PHASE8_4_GRADCAM_INVESTIGATION.md, PHASE8_4_CALIBRATION_REPORT.md, PHASE8_4_THRESHOLD_OPTIMIZATION_REPORT.md*
