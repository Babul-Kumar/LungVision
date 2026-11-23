# LUNGVISION AI — PHASE 8.2
# Deliverable 10: Remaining Technical & Clinical Risks Analysis

**Repository:** `https://github.com/Babul-Kumar/LungVision.git`  
**Branch:** `phase8.2-cross-modal-validation`  
**Baseline Commit:** `8f97187`  
**Execution Date:** November 2026  
**Auditor:** Independent Medical AI Research & Engineering Validation Team  
**Regulatory Position:** Research Use Only (RUO) / Level 4 Clinical Governance Roadmap

---

## 1. Executive Summary

While Phase 8, 8.1, and 8.2 successfully identified and resolved all known software defects, mathematical inconsistencies, mesh topology artifacts, and provenance discrepancies across LungVision AI, fundamental scientific, algorithmic, and epidemiological limitations remain inherent to retrospective medical imaging AI.

This document provides a candid, evidence-backed evaluation of the remaining risks that prevent autonomous diagnostic deployment and defines the technical prerequisites required before prospective clinical evaluation.

---

## 2. Categorized Risk Register & Deep-Dive Analysis

### 2.1 Risk 1: Low Screening Sensitivity for Pneumonia (Operating Point A)
- **Clinical Description:** In standard Operating Point A (balanced Youden $J$), the model achieves a sensitivity of only **$27.2\%$** on Pneumonia ($72.8\%$ false negative rate), despite an AUROC of $0.724$.
- **Biostatistical Root Cause:**
  1. Severe class imbalance in NIH ChestX-ray14: Pneumonia prevalence is only $\approx 1.25\%$ ($1,431 / 112,120$).
  2. Substantial radiographic overlap between bacterial/viral consolidations, atelectasis, and non-specific infiltrates.
- **Clinical Implication:** In an autonomous triage setting, relying on Operating Point A would miss nearly three out of four pneumonia cases.
- **Mitigation in Place:**
  - Clinical UI explicitly displays a low-sensitivity warning banner when pneumonia probability is evaluated.
  - Operating Point C (high-sensitivity triage, sensitivity $\ge 80\%$, threshold $0.065$) is provided for emergency/screening contexts.
  - Borderline abstention protocol flags scores near the threshold for compulsory human radiologist review.

---

### 2.2 Risk 2: Single-Institution Domain Bias (NIH Single-Center Origin)
- **Clinical Description:** The frozen classification model was trained on the NIH ChestX-ray14 cohort, acquired exclusively from the NIH Clinical Center (Bethesda, MD).
- **Technical Root Cause:** X-ray machines from specific vendors (e.g., GE Healthcare, Philips, Canon), detector pixel pitches ($0.139\text{ mm}$ vs $0.168\text{ mm}$), grid ratios, and institutional post-processing algorithms imprint subtle spatial and spectral signatures into the training distribution.
- **Observed Generalization Drop:** As shown in Phase 6B evaluations on CheXpert (Stanford Medicine), macro AUROC dropped from $0.8197$ to $0.7320$ ($\Delta = -0.0877$), demonstrating cross-institutional domain shift.
- **Mitigation in Place:** The system explicitly displays institutional provenance; external validation metrics are published transparently in the Research panel; models are gated by input quality and dynamic range checkers.

---

### 2.3 Risk 3: Ill-Posed Nature of 2D-to-3D Radiographic Reconstruction
- **Clinical Description:** The 3D reconstruction pipeline synthesizes a 3D thoracic surface mesh from 2 orthogonal planar radiographs (Frontal + Lateral).
- **Mathematical Root Cause:** The inverse Radon transform from two projection angles is mathematically ill-posed and under-determined. An infinite family of 3D thoracic geometries can project to the exact same biplanar silhouettes.
- **Quantified Uncertainty:** On the held-out 65-patient test cohort (`phase5c_patient_level_metrics.csv`), the deep reconstruction model achieves:
  - Mean Surface Dice ($2\text{ mm}$): $16.80\%$
  - Mean Average Symmetric Surface Distance (ASSD): $4.71\text{ mm}$
  - Mean 95th Percentile Hausdorff Distance (HD95): $9.21\text{ mm}$
  - Mean Organ Volume Error: $10.19\%$
- **Clinical Implication:** Clinicians must not use reconstructed 3D meshes for surgical planning, radiotherapy margin definition, or sub-millimeter anatomical measurements.
- **Mitigation in Place:** The 3D viewer displays prominent disclaimers emphasizing that meshes represent macroscopic boundary approximations, not diagnostic CT replacements; uncertainty bounds ($\pm 10.19\%$) are attached to all volumetric outputs.

---

### 2.4 Risk 4: Non-Observation of Internal Parenchymal Micro-Structures
- **Clinical Description:** Clinicians reviewing the 3D lung viewer might assume that an absence of reconstructed abnormalities implies an absence of lung cancer or infection.
- **Technical Reality:** The 3D Statistical Shape Model synthesizes only the **outer visceral pleural surface boundary**. Internal pulmonary parenchyma, secondary pulmonary lobules, ground-glass opacities, and sub-centimeter nodules cannot be resolved from the surface mesh.
- **Mitigation in Place:** UI disclaimers explicitly clarify that internal Hounsfield Unit density is unobserved in 2D-to-3D reconstruction. Genuine diagnostic nodules are displayed only when reviewing true 3D CT scans in CT Explorer mode.

---

### 2.5 Risk 5: Text-Mined Label Noise in Retrospective Training Data
- **Clinical Description:** The reference labels in NIH ChestX-ray14 were mined from radiology reports using automated natural language processing (NLP / NegBio / CheXpert Labeler), not consensus manual expert panel review.
- **Epidemiological Evidence:** Prior literature (Wang et al., 2017; Oakden-Rayner, 2020) estimates an intrinsic label noise rate of $10\% - 15\%$ in the NIH dataset.
- **Impact on Evaluation:** An apparent "false positive" produced by LungVision AI may in fact represent a true radiographic finding that was omitted from the original dictation, or vice-versa.
- **Mitigation in Place:** Phase 8.1 implemented adversarial stress-testing; Phase 8.2 verified patient-level split isolation and documented the provenance of the 13,501 validation cohort.

---

## 3. Pre-Clinical Roadmap (Phase 9 Recommendations)

Before any prospective clinical study or institutional review board (IRB) submission, the following engineering milestones must be executed:

1. **Multi-Center Prospective Validation Study:**
   Evaluate the frozen checkpoint across an independent cohort of $\ge 2,500$ consecutively acquired radiographs from three diverse health systems (e.g., academic medical center, community hospital, outpatient imaging center) using consensus annotations from $\ge 3$ board-certified thoracic radiologists.
2. **Volumetric SSM Recalibration with Dense Correspondence:**
   Upgrade the Statistical Shape Model from 10 physiological modes to a non-rigid Coherent Point Drift (CPD) or implicit Neural Radiance Field (NeRF) representation trained on $\ge 1,000$ paired full-dose thoracic CT scans.
3. **Automated Out-of-Distribution (OOD) Classifier Integration:**
   Implement an explicit Mahalanobis feature space density estimator or normalizing flow to reject non-chest or foreign-object radiographs before forward inference.
4. **FDA SaMD Pre-Submission (Q-Sub) Engagement:**
   Prepare an FDA Software as a Medical Device (SaMD) pre-submission package classifying LungVision AI under product code **QPN** (Radiological Computer-Assisted Detection/Diagnosis Software).

---

## 4. Audit Verdict

```text
========================================================================================
REMAINING RISKS AUDIT VERDICT: DOCUMENTED, QUANTIFIED & CONTROLLED
========================================================================================
1. Low pneumonia sensitivity (27.2%) mitigated via triage operating point and warnings.
2. 2D-to-3D inverse reconstruction error (10.19% vol error, 4.71mm ASSD) clearly published.
3. Strict boundaries enforce Research Use Only (RUO) decision-support governance.
4. Clear pre-clinical roadmap defined for multi-center prospective validation.
========================================================================================
```
