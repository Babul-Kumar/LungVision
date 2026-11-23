# LUNGVISION AI 2.0 — PHASE 3C INITIAL AUDIT REPORT
## Anatomical Coordinate Integrity, Functional Organ Isolation, 3D Visualization Quality & Clinical Workstation Architecture

**Audit Date:** November 24, 2026  
**Auditor:** Senior Medical Imaging Software Architect & WebGL 3D Visualization Specialist  
**Branch:** `phase3c-anatomical-integrity`  
**Repository:** `c:\Users\babul\Desktop\computer vision`  

---

## 1. Executive Summary

This initial audit establishes ground truth across the LungVision AI 2.0 repository to diagnose the root causes of:
1. **Floating CT Annotation Markers:** Small orange nodule spheres floating in empty space below the bilateral lung mesh.
2. **Non-Functional Left/Right Organ Isolation:** Clicking "Right Lung" or "Left Lung" updating UI button styles but failing to reliably hide the contralateral lung geometry in both CT and SSM 3D viewers.
3. **Cross-Modality Independence:** Ensuring the CT volumetric pipeline and the Dual-View CXR SSM pipeline remain 100% mathematically and functionally isolated.

---

## 2. Actual File Locations & System Inventory

| Module / Component | Physical Repository Path | Role & Technology |
|---|---|---|
| **CT Mesh Extraction** | `backend/app/services/ct/mesh_service.py` | SimpleITK connected components, morphological closing, Marching Cubes, Trimesh validation. |
| **CT Geometry Service** | `backend/app/services/ct/geometry.py` | Physical-to-index and index-to-physical coordinate transforms, LPS conversion. |
| **CT Volume Loader** | `backend/app/services/ct/loader.py` | DICOM/MHD/RAW parsing and reference volume creation (`demo_thoracic_scan`). |
| **CT Facade Service** | `backend/app/services/ct_service.py` | Scan lifecycle, metadata, slicing, mesh serialization, and annotation dispatch. |
| **CT Annotation Service**| `backend/app/services/ct/annotation_service.py` | LUNA16 CSV parsing, spatial bounds validation, slice intersection filtering. |
| **CT 3D Mesh Canvas** | `frontend/src/features/ct/ThreeMeshCanvas.tsx` | Three.js WebGL solid anatomical rendering, camera controls, nodule mesh placement. |
| **CT Explorer Page** | `frontend/src/features/ct/CTExplorerPage.tsx` | Workstation container, structure selector, volumetry panel, MPR slice viewer. |
| **SSM 3D Viewer** | `frontend/src/features/xray/SSM3DReconstructionViewer.tsx` | Scientific wireframe + translucent research model, 20-mode PDM visualizer. |
| **Dual-View CXR Page** | `frontend/src/features/xray/DualViewXRayPage.tsx` | Paired radiograph intake, neural shape prediction trigger, parameter fine-tuning. |
| **Reconstruction Service** | `backend/app/services/reconstruction_service.py` | DualViewShapePredictor, 20-mode PDM Statistical Shape Model fitting. |

---

## 3. Confirmed Bugs & Mathematical Root Causes

### 3.1 Bug A: Floating CT Annotation Markers (27 cm Coordinate Disconnect)
- **Observed Symptom:** In the 3D CT Explorer, 12 orange nodule spheres appeared clustered deep below the lung base.
- **Evidence Uncovered:**
  - In `backend/app/services/ct/loader.py:308-328` (`create_reference_thoracic_volume`), synthetic annotations were generated using an uncalibrated synthetic origin `origin = (-193.1, -166.7, -307.25)`:
    - Generated nodule physical X was between **-170.8 mm and -163.4 mm**.
  - However, the authoritative 3D reference mesh served by `ct_service.py:get_reference_mesh_obj` (`Viewer Result/lungvision_both_lungs.obj`) has physical bounds:
    - X range: **[-132.98 mm, +143.11 mm]**, with centroid at **X = +5.23 mm**.
  - The actual verified LUNA16 nodules in `Viewer Result/lungvision_3d_model_data.json` have physical coordinates:
    - Left Lung nodules: **X = +49.95 to +109.46 mm**, **Z = -244.38 to -124.11 mm**.
    - Right Lung nodules: **X = -60.85 to -10.61 mm**, **Z = -226.26 to -103.05 mm**.
  - Because `loader.py` fed synthetic negative-X coordinates into `demo_thoracic_scan.annotations`, `ThreeMeshCanvas.tsx` placed the spheres over **270 mm (27 cm) away from the mesh**, causing them to float in empty space.
- **Proposed Fix:**
  - Update `create_reference_thoracic_volume` to populate `annotations` directly from the verified `lungvision_3d_model_data.json` ground truth.
  - Establish a centralized `CoordinateTransformService` in both frontend and backend to guarantee consistent physical-to-render transforms for meshes and annotations alike.

### 3.2 Bug B: Non-Functional Left/Right Organ Isolation in CT Workstation
- **Observed Symptom:** Clicking "Right Lung" or "Left Lung" highlights the button, but both lungs remain visible in the Three.js viewport (or both turn amber).
- **Evidence Uncovered:**
  1. **Redundant Network Fetching:** `CTExplorerPage.tsx` passed `structure={selectedStructure}` to `ThreeMeshCanvas.tsx`. `ThreeMeshCanvas` executed a full network fetch (`ctApi.getMeshObj`) on every click, leaving the previous bilateral mesh active while fetching and resetting the camera.
  2. **Centroid Classification Defect in Uploaded Scans:** In `backend/app/services/ct/mesh_service.py:114-121`, unilateral components were partitioned by comparing `centroid_x < origin[0] + (x_dim / 2.0) * spacing[0]`. When patient placement was offset from the scanner center, both components had physical X on the same side of `mid_x_phys`, causing both components to be assigned label 4 (Right Lung). As a result, selecting "Right Lung" returned an OBJ containing both lungs.
  3. **Lack of Scene-Level Object Visibility:** Rather than toggling the visibility of independent Three.js mesh children (`rightLung.visible = ...`, `leftLung.visible = ...`), the scene depended on reloading the entire OBJ.
- **Proposed Fix:**
  - In `mesh_service.py`, robustly classify Left vs Right by ranking component centroids (in DICOM LPS, patient Left is strictly greater physical X than patient Right: `c_left[0] > c_right[0]`).
  - In `ct_service.py`, export multi-structure OBJs (`o left_lung`, `o right_lung`, `o heart`, `o airways`).
  - In `ThreeMeshCanvas.tsx`, retain references to discrete child meshes and toggle `.visible` instantly based on `selectedStructure` without network round-trips or camera resets.

### 3.3 Bug C: Non-Functional Left/Right Organ Isolation in Dual-View SSM Viewer
- **Observed Symptom:** In the SSM Research Lab, selecting "Left Lung" or "Right Lung" did not hide the contralateral SSM lung.
- **Evidence Uncovered:**
  - In `DualViewXRayPage.tsx:1166`, `SSM3DReconstructionViewer` was rendered without passing `selectedStructure`.
  - In `SSM3DReconstructionViewer.tsx:85-86`, `showLeftLung` and `showRightLung` were internal state variables that were never synchronized with the parent page's structure selector.
- **Proposed Fix:**
  - Pass `selectedStructure: 'bilateral' | 'left_lung' | 'right_lung'` into `SSM3DReconstructionViewerProps`.
  - In `SSM3DReconstructionViewer.tsx`, synchronize mesh visibility:
    `leftGroup.visible = selectedStructure === 'bilateral' || selectedStructure === 'left_lung';`
    `rightGroup.visible = selectedStructure === 'bilateral' || selectedStructure === 'right_lung';`
  - Maintain 100% independence from CT data.

---

## 4. Pipeline Independence Verification

```
[ Dual-View CXR SSM Pipeline ]
Frontal PA + Lateral LL Radiographs
       │
       ▼
DualViewShapePredictor (PyTorch)
       │
       ▼
20-Mode PDM Eigenvectors & Deformation Parameters
       │
       ▼
SSM3DReconstructionViewer (Three.js Wireframe + Translucent Research Mesh)
* 100% INDEPENDENT: ZERO CT GROUND TRUTH DEPENDENCIES *

──────────────────────────────────────────────────────────────────────────────

[ 3D CT Volumetric Workstation Pipeline ]
3D CT Volume (.mhd/.raw, .nii, DICOM series)
       │
       ▼
SimpleITK HU Thresholding (-1024 to -380 HU) & Connected Components
       │
       ▼
Adaptive-Step Marching Cubes (Zero-Padded Watertight Mesh)
       │
       ▼
ThreeMeshCanvas (Three.js High-Fidelity Solid Anatomical Mesh)
* 100% INDEPENDENT: ZERO X-RAY SSM STATISTICAL PRIORS *
```

---

## 5. Potential Regression Risks & Mitigation Plan

| Risk | Mitigation Strategy |
|---|---|
| Modifying `create_reference_thoracic_volume` breaks existing tests | Audit `test_3d_viewer_parity.py` and `test_ct_service.py` to ensure all 12 nodule spatial assertions continue passing. |
| Switching to scene-level visibility breaks custom scan uploads | Fallback to multi-mesh traversal so single-object OBJs still render gracefully. |
| Model weights or thresholds accidentally touched | Run git checksums across `models/*.pth` and verify strict hash invariants. |

---

## 6. Implementation Action Plan

1. **Stage 1:** Fix `loader.py` and `annotation_service.py` to load verified LUNA16 nodule coordinates for `demo_thoracic_scan`.
2. **Stage 2:** Introduce centralized `CoordinateTransformService` in TypeScript and Python.
3. **Stage 3:** Fix CT structure isolation via scene-level Three.js visibility toggles (`leftLung.visible`, `rightLung.visible`).
4. **Stage 4:** Fix SSM structure isolation via `selectedStructure` prop and scene visibility.
5. **Stage 5:** Architect independent layers (Anatomical Geometry, Annotations, Measurements, Lighting/Camera).
6. **Stage 6:** Modernize workstation layouts and toolbars, ensuring distinct identities (Clinical Solid vs Scientific Wireframe).
7. **Stage 7:** Validate MPR slice viewports, crosshairs, and HU presets.
8. **Stage 8:** Write automated tests, capture 12 validation screenshots, and generate final reports.
