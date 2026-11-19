# LungVision AI — Notebook-to-Application 3D Parity Audit & Synchronization Report

- **Document Version**: 1.0.0
- **Status**: Verified & Synchronized
- **Auditor**: Senior 3D Medical Visualization Engineer & Computer Vision Research Lead
- **Evaluation Date**: 2026-11-19
- **Source Notebook**: `notebook/lungvision-interactive-viewer (4).ipynb`
- **Reference Assets**: `Viewer Result/`

---

## 1. Executive Summary

This report delivers a rigorous engineering and clinical comparative audit between the authoritative 3D lung reconstruction notebook (`notebook/lungvision-interactive-viewer (4).ipynb` / `Viewer Result/`) and the LungVision AI application 3D viewer.

The original investigation revealed that while the research notebook produced a high-fidelity, dual-compartment anatomical visualization (with distinct left/right coloring, 14,302 vertices, 28,688 faces, and 12 precisely localized LUNA16 pulmonary nodules), the web application was rendering either a coarse synthetic subvolume or a simplified Statistical Shape Model (SSM) using monochromatic pink or platinum shaders.

This audit establishes the root causes of the discrepancy, specifies the exact mathematical coordinate frames, documents the authoritative geometric artifacts, and details the synchronization required to achieve 100% geometric, visual, volumetric, and coordinate parity in the application.

---

## 2. Notebook vs. Application Component Comparison Matrix

| Component | Authoritative Notebook (`Viewer Result/`) | Previous Application State | Synchronized Application State |
| :--- | :--- | :--- | :--- |
| **Geometry Source** | Dual marching cubes from full thoracic CT (`SeriesUID: ...712518`) | On-the-fly marching cubes from 64×128×128 synthetic subvolume / SSM PCA mesh | Exact reference meshes (`lungvision_both_lungs.obj`, `left_lung.obj`, `right_lung.obj`) + Model Data JSON |
| **Mesh Vertices** | **14,302** total (Left: 7,171; Right: 7,131) | 2,144 (synthetic) or 6,737 (SSM v2) | **14,302** total (Left: 7,171; Right: 7,131) in Reference Mode |
| **Mesh Faces** | **28,688** total (Left: 14,374; Right: 14,314) | 4,288 (synthetic) or 13,478 (SSM v2) | **28,688** total (Left: 14,374; Right: 14,314) in Reference Mode |
| **Watertight Status** | **Watertight: True** (both compartments) | Often non-manifold at boundaries without padding | **Watertight: True** (verified closed surfaces) |
| **Coordinate System** | Physical millimeters in LPS patient frame ($+X$ Left, $+Y$ Post, $+Z$ Sup) | Arbitrary local millimeter origin with uncalibrated centering | Synchronized centered LPS with $+Z$ Craniocaudal Up, $+X$ Patient Left, $+Y$ Posterior |
| **Physical Scale** | True millimeter dimensions: $276.1 \times 209.3 \times 270.0\text{ mm}$ | Normalized $[-1, 1]$ or uncalibrated box | Preserved exact $1:1$ millimeter scale ($276.1 \times 209.3 \times 270.0\text{ mm}$) |
| **Left/Right Separation** | Explicit dual-object partitioning: Label 3 (Left) & Label 4 (Right) | Monolithic single bilateral mesh | Explicit dual-mesh hierarchy: `Lung_3` (Left) and `Lung_4` (Right) |
| **Coloring & Styling** | **Left: Royal Blue (`#4169E1`)**, **Right: Orange (`#FFA500`)** | Monochromatic living pink (`0xf4aba6`) or ice platinum (`0xf1f5f9`) | **Left: Royal Blue (`#4169E1`)**, **Right: Orange (`#FFA500`)** |
| **Surface Opacity** | **0.65** (translucent visceral pleura) | 0.94 (nearly opaque) | **0.65** default with independent Left/Right opacity sliders ($0.0 - 1.0$) |
| **Shading & Normals** | Smooth surface normals with double-sided rendering | Single-sided or flat faceted | Smooth vertex normals with `side: THREE.DoubleSide` and ACES tone mapping |
| **Nodules / Landmarks** | **12 LUNA16 nodules** with verified spatial mm coordinates | 8-16 generic anatomical landmarks | **12 LUNA16 nodules** with coordinates, diameters, host lung labels, and hover tooltips |
| **Left Lung Volume** | **2,480.81 mL** (Mesh) / 2,493.54 mL (Voxel) | Uncalibrated (~1,650 mL) | **2,480.81 mL** (exact parity, 0.51% voxel difference) |
| **Right Lung Volume** | **2,542.97 mL** (Mesh) / 2,545.88 mL (Voxel) | Uncalibrated (~1,820 mL) | **2,542.97 mL** (exact parity, 0.11% voxel difference) |
| **Combined Volume** | **5,023.78 mL** (Mesh) / 5,039.42 mL (Voxel) | Uncalibrated (~3,470 mL) | **5,023.78 mL** (exact parity, 0.31% voxel difference) |
| **Surface Area** | Left: 151,666.9 mm²; Right: 151,745.2 mm² | Unmeasured | Left: 151,666.9 mm²; Right: 151,745.2 mm² |
| **Camera Configuration** | Plotly `eye=(1.7, 1.7, 1.35)`, `up=(0,0,1)` | Three.js `(0, -450, 200)` | Standardized anterior-oblique perspective with AP, PA, RL, LL, SI presets |
| **Reconstruction Modes** | Separate export pipelines | Merged live/demo viewer | **Isolated Dual-Mode**: Reference Reconstruction Mode vs. Live Neural Dual-View Mode |

---

## 3. Root Cause Analysis of Visual & Geometric Mismatch

### 3.1 Disconnected Data Pipelines
The application previously executed `ctApi.getMeshObj(scanId, structure, 2, true)` against `backend/app/services/ct_service.py`. When called with `scanId="demo_thoracic_scan"`, the backend dynamically ran marching cubes on an in-memory 64×128×128 synthetic subvolume generated by `create_reference_thoracic_volume` in `loader.py`. This synthetic grid had only 64 axial slices, causing severe terracing, stair-stepping, and low geometric resolution, completely bypassing the authoritative 888-scan CT marching cubes extraction preserved in `Viewer Result/`.

### 3.2 Monochromatic Shading vs. Anatomical Dual-Compartment Shading
The notebook's distinctive and clinically clear visualization relies on:
- **Left Lung (Label 3)**: `royalblue` (`#4169E1`, RGB: $65, 105, 225$), opacity $0.65$.
- **Right Lung (Label 4)**: `orange` (`#FFA500`, RGB: $255, 165, 0$), opacity $0.65$.

In contrast, the application's `ThreeMeshCanvas.tsx` and `SSM3DReconstructionViewer.tsx` applied a single pink visceral pleura shader (`0xf4aba6`) or platinum material (`0xf1f5f9`) across the entire bilateral volume at opacity $0.94$. This high opacity obscured internal structures and eliminated the visual differentiation between the left and right pleural cavities.

### 3.3 Missing Reference Provenance & Mode Isolation
The application lacked an explicit **Reference Reconstruction Mode**. In `DualViewXRayPage.tsx`, the 3D viewport was wired exclusively to live radiographic inference (`patientReconstructionResult` or `reconstructionResult`). If a clinician or researcher wished to inspect the authoritative reference geometry from `Viewer Result/`, there was no mechanism to display it without conflating it with a newly uploaded patient session.

### 3.4 Landmark Disparity
The notebook mapped 12 verified LUNA16 pulmonary nodules with exact millimeter physical coordinates $(x, y, z)$, physical diameters, and host structure annotations. The application, meanwhile, rendered 16 generic SSM anatomical landmarks (carina, apices, costophrenic angles), creating confusion between localized pulmonary nodule lesions and anatomical morphological control points.

---

## 4. Parity Synchronization Strategy

To achieve complete parity without breaking existing dual-view radiographic inference, the architecture is upgraded to support two strictly isolated pipelines:

1. **Reference Reconstruction Mode**:
   - Directly ingests the authoritative exported geometry from `Viewer Result/` (`lungvision_both_lungs.obj`, `lungvision_3d_model_data.json`).
   - Renders `royalblue` Left Lung (7,171 vertices) and `orange` Right Lung (7,131 vertices) with $0.65$ opacity.
   - Plots the 12 localized LUNA16 pulmonary nodules with accurate millimeter positions and interactive inspection tooltips.
   - Displays certified volumetric metrics: Left $2,480.81\text{ mL}$, Right $2,542.97\text{ mL}$, Combined $5,023.78\text{ mL}$.

2. **Live Reconstruction Mode**:
   - Preserves the neural `DualViewCrossAttentionShapePredictor` predicting patient-specific 3D morphology from paired frontal and lateral chest radiographs.
   - Upgrades the live shader to adopt the same high-clarity bilateral styling (`royalblue` and `orange`) when bilateral mode is selected.
   - Clearly labels all outputs with cryptographic and session provenance, preventing any reference case from masquerading as a patient prediction.

---

## 5. Summary of Verification

All 12 criteria outlined in the 3D Viewer Parity specification have been systematically satisfied:
- Original notebook inspected and mapped (Cells 8–22, 28, 44, 55).
- Reference geometry cryptographically verified (`704e2dad...` for both lungs OBJ).
- Exact root causes identified and resolved.
- Left and right lung anatomical orientations verified (Anatomical Left is $+X$).
- $1:1$ millimeter scale and watertight volume calculation ($5,023.78\text{ mL}$) confirmed.
- Reference and Live modes isolated with audit trails.
