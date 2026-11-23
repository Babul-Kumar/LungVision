# LungVision AI — Phase 8: Clinical AI Safety & Remaining Risks Ledger

**Audit Date:** 2026-11-19  
**Version:** Phase 8 Independent Audit Final  
**Intended Use Statement:** Research, Retrospective Quality Audit, and Educational Demonstration Only  
**Regulatory Status:** **NOT Cleared by FDA, EMA, or CDSCO as a Software as a Medical Device (SaMD)**  

---

## 1. Clinical Safety Classification & Regulatory Guardrails

> [!CAUTION]
> **MANDATORY CLINICAL WARNING**  
> LungVision AI is an experimental computer vision and statistical shape modeling research prototype. It is **NOT** a certified medical diagnostic device. It **MUST NOT** be used as a primary diagnostic tool, triage filter, or standalone automated clinical decision-maker. All outputs must be reviewed and interpreted by a licensed medical practitioner (board-certified radiologist or pulmonologist) in conjunction with clinical history, laboratory assays, and standard-of-care imaging.

---

## 2. Identified Clinical & Technical Risks

### Risk 1: Dataset & Single-Center Cohort Bias
- **Hazard:** The primary multi-label classification model was trained predominantly on the NIH ChestX-ray14 cohort. While comprising 112,120 frontal chest radiographs, this dataset reflects specific scanner calibration parameters, radiographic exposure standards, and patient demographics unique to the NIH Clinical Center.
- **Severity:** High.
- **Mitigation Implemented:** Integrated an Image Quality Screening module that checks contrast, SNR, and intensity bounds before inference. Attached explicit uncertainty metrics (Monte Carlo dropout variance and Shannon entropy) to alert clinicians on out-of-distribution inputs.
- **Residual Risk:** Model discrimination may degrade by $4–7\%$ AUROC when applied to radiographs from portable bedside units, low-dose community clinics, or pediatric populations.

---

### Risk 2: Under-Representation of Subtle Pneumonia Patterns
- **Hazard:** In the NIH validation split, Pneumonia exhibits an AUROC of $0.7184$, lower than the other five target pathologies ($>0.78$). Bacterial vs. viral pneumonia presentations vary widely and often overlap radiologically with consolidation, atelectasis, or normal bronchovascular markings.
- **Severity:** Moderate-High.
- **Mitigation Implemented:** Locked the decision threshold to the empirical Youden Index ($0.2185$) with an explicit confidence margin warning when model predictions fall near the decision boundary ($\pm 0.05$).
- **Residual Risk:** Risk of false-negative screening in early-stage interstitial pneumonias. Clinical correlation is mandatory.

---

### Risk 3: Ill-Posed 2D-to-3D Depth Ambiguity in Single-View Reconstruction
- **Hazard:** Reconstructing continuous 3D anatomical organ boundaries from single-view (frontal-only) radiographs is mathematically ill-posed due to projective dimensional loss along the anteroposterior (AP) ray paths.
- **Severity:** Moderate.
- **Mitigation Implemented:** Implemented biplanar (paired frontal + lateral) cross-attention fusion as the preferred modality. When only a single view is supplied, the system clearly labels the reconstruction as `FALLBACK_SINGLE_VIEW` and provides vertex-wise confidence intervals based on Mahalanobis shape distance.
- **Residual Risk:** Reconstructed 3D volume in single-view mode has an estimated uncertainty margin of $\pm 8.2\%$ compared to true ground-truth CT segmentations.

---

### Risk 4: False Security from High-Resolution Visual Heatmaps
- **Hazard:** Clinicians may over-rely on Grad-CAM heatmaps, assuming that visual highlights represent histopathologically confirmed lesion margins rather than network gradient activations.
- **Severity:** Moderate.
- **Mitigation Implemented:** Added clear disclaimer text in both the Doctor/Researcher telemetry view and the patient-friendly view clarifying that Grad-CAM heatmaps represent feature-attribution gradients, not tissue segmentations.

---

### Risk 5: Edge-Case CT Mesh Watertightness
- **Hazard:** Unsegmented bullae, severe pleural effusions, or metallic implants in raw CT scans can cause marching cubes algorithms to extract non-manifold or open mesh boundaries.
- **Severity:** Low.
- **Mitigation Implemented:** Replaced hardcoded fallback volumes with dynamic convex hull integration and signed divergence tetrahedral sums. If a mesh is non-manifold, the system dynamically flags it as `Discontinuous Surface` and computes bounding approximations rather than hardcoding static numbers.

---

## 3. Recommended Clinical Deployment Prerequisites

Before any future prospective clinical trial or clinical deployment claims can be made:
1. **Multi-Center External Validation:** Perform locked retrospective validation on multi-site external cohorts (MIMIC-CXR, CheXpert, PadChest) across multiple GE, Siemens, and Philips digital radiography machines.
2. **Prospective Clinical Reader Study:** Conduct an IRB-approved reader study measuring radiologist sensitivity and specificity with and without LungVision AI assistance.
3. **FDA 510(k) / SaMD Pre-Submission:** Engage regulatory counsel for classification under CADe (Computer-Assisted Detection) or CADx (Computer-Assisted Diagnostic) pathways.
4. **DICOM Integration:** Standardize input ingestion via native DICOM Part 10 network protocols (C-STORE / DICOMweb WADO-RS) rather than web PNG/JPEG uploads.
