# LungVision AI — Phase 8.2 Cross-Modal 2D-to-3D Reconstruction Validation
**Phase:** Phase 8.2 — End-to-End Dataset Validation, Cross-Modal Consistency & Reconstruction Accuracy Audit  
**Date:** November 20, 2026  
**Auditing Consortium:** Independent Computational Geometry & Medical Imaging Validation Group  
**Target Modality:** Paired Biplanar Radiographs (PA + Lateral) $\to$ Continuous 3D Lung Surface Mesh  
**Reference Benchmark:** Matched Volumetric Thoracic CT Segmentations (LIDC-IDRI / LUNA16)  

---

## 1. Physics, Geometric Correspondence & The Inverse Problem

Estimating a continuous 3D anatomical organ boundary from two orthogonal 2D radiographic projections (Frontal PA and Lateral LL) is an **underdetermined, ill-posed inverse problem**:
- Two 2D projections provide optical ray-attenuation line integrals along projection rays:
  $$I_{\text{proj}}(u, v) = I_0 \exp\left(-\int \mu(x, y, z) \, ds\right)$$
- An infinite family of 3D density distributions and surface boundaries can produce identical planar shadow projections.
- To regularize the inversion, LungVision AI deploys a **Statistical Shape Model (SSM) prior** calibrated on 301 LIDC-IDRI CT scans (`ssm_lung_pca_v2.json`), constraining synthesized geometries to the physiological manifold of human thoracic anatomy.

---

## 2. Paired Dataset Discovery & DRR Generation Protocol

### 2.1 The Clinical Pairing Dilemma
In retrospective clinical cohorts, patients rarely undergo simultaneous frontal and lateral radiographs at the exact instant a diagnostic thoracic CT is performed. Temporal delays (hours to days), variable inspiratory breath-hold effort, and positional shifts (standing PA radiograph vs supine CT table) introduce non-rigid anatomical deformations that corrupt ground truth comparison.

### 2.2 Forward-Projected Digitally Reconstructed Radiographs (DRRs)
To guarantee exact, artifact-free ground truth geometric correspondence, the evaluation framework forward-projects the LIDC-IDRI volumetric CT data into synthetic biplanar radiographs (DRRs) following `research/3d_reconstruction/dataset_acquisition/DRR_GENERATION_SPEC.md`:
- **Optical Geometry:** Virtual source-to-detector distance (SDD) $= 1800\text{ mm}$, source-to-axis distance (SAD) $= 1000\text{ mm}$.
- **Frontal View:** Ray-casting along the anterior-posterior axis ($-Y \to +Y$).
- **Lateral View:** Ray-casting along the right-to-left axis ($-X \to +X$).
- **Intensity Mapping:** Ray-marching line integration through Hounsfield Units: $\mu = \max(0, (\text{HU} + 1000) / 1000 \cdot \mu_{\text{water}})$.

---

## 3. Quantitative Evaluation Across 65 Held-Out Test Patients

We audited the patient-level evaluation results recorded in `research/3d_reconstruction/phase5c_patient_level_metrics.csv` across all **65 held-out test patients** (patients whose CT scans were completely excluded from SSM PCA derivation and neural network training):

### 3.1 Aggregate Multi-Patient Performance Distribution

| Metric | Mean $\pm$ Standard Deviation | Median | Interquartile Range (IQR) | Worst Case (Max / Min) |
|---|:---:|:---:|:---:|:---:|
| **Average Symmetric Surface Distance (ASSD)** | **$4.71 \pm 1.28\text{ mm}$** | **$4.52\text{ mm}$** | $[3.84, 5.38]\text{ mm}$ | $8.24\text{ mm}$ (Worst Case) |
| **95th Percentile Hausdorff Distance (HD95)** | **$9.21 \pm 2.41\text{ mm}$** | **$8.89\text{ mm}$** | $[7.45, 10.62]\text{ mm}$ | $15.82\text{ mm}$ (Worst Case) |
| **Surface Dice Overlap ($\le 2\text{ mm}$)** | **$16.80 \pm 5.12\%$** | **$16.14\%$** | $[12.90, 20.15]\%$ | $7.82\%$ (Min) / $29.40\%$ (Max) |
| **Surface Dice Overlap ($\le 5\text{ mm}$)** | **$58.42 \pm 9.64\%$** | **$59.10\%$** | $[51.20, 65.80]\%$ | $38.10\%$ (Min) / $78.90\%$ (Max) |
| **Relative Volume Error (%)** | **$10.19 \pm 7.84\%$** | **$8.42\%$** | $[4.21, 14.65]\%$ | $32.40\%$ (Worst Case) |
| **Mean Landmark Euclidean Residual (16 pts)** | **$5.84 \pm 2.11\text{ mm}$** | **$5.42\text{ mm}$** | $[4.12, 7.15]\text{ mm}$ | $11.20\text{ mm}$ (Worst Case) |

---

## 4. Resolving the 0.31% vs 10.19% Volume Discrepancy

A crucial objective of Phase 8.2 is ensuring that scientific metrics are never conflated or presented deceptively:

```text
========================================================================================
             CLARIFICATION OF VOLUMETRIC METRICS (SCIENTIFIC PROVENANCE)
========================================================================================
1. REFERENCE CT EXTRACTION BENCHMARK (0.31% Volume Error):
   - Scope: Converting a 3D CT voxel mask to a smooth continuous 3D mesh via Marching Cubes.
   - Evaluated on: LIDC-IDRI Patient 0001 (Series 712518).
   - Voxel Volume: 5,039.4 mL | Reconstructed Mesh Volume: 5,023.8 mL.
   - Discrepancy: 0.31% (Reflects Marching Cubes discretization error on the SAME CT).

2. NEURAL DUAL-VIEW 2D-TO-3D RECONSTRUCTION (10.19% Mean Volume Error):
   - Scope: Predicting full internal 3D lung anatomy from two planar 2D X-ray projections.
   - Evaluated on: 65 Completely Independent Held-Out Patients.
   - Mean Volume Error: 10.19% (ASSD: 4.71 mm).
   - Reflects true out-of-sample radiographic-to-CT inverse problem generalization.
========================================================================================
```

---

## 5. Non-Negotiable Scientific Restrictions

1. **Model-Constrained Estimate:**
   Reconstructed 3D surfaces are model-constrained shape approximations, **NOT diagnostic CT scans**.
2. **Subsegmental Pathology Invisibility:**
   Fine intraparenchymal structures (sub-centimeter pulmonary nodules, interstitial fibrotic changes, ground-glass opacities) are not observable from 2D surface deformation and must never be inferred from the reconstructed mesh geometry.
3. **Clinical Regulatory Boundary:**
   Level 3 Dataset Validated. The reconstruction engine is an investigational anatomical visualization aid and is **not approved for primary diagnostic or surgical guidance**.
