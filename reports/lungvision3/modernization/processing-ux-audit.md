# LUNGVISION AI 3.1 — UPLOAD & PROCESSING LIFECYCLE AUDIT

**Release:** LungVision AI 3.1.0  
**Date:** 2026-11-24  
**Audit Target:** Reusable Upload Component, Processing Lifecycle States & User Experience  

---

## 1. 10-STATE LIFECYCLE ARCHITECTURE

To eliminate user confusion during heavy inference and 3D polygonization, LungVision AI 3.1 implements a unified 10-state processing lifecycle encapsulated in `ProcessingStatusPanel.tsx`:

```text
[IDLE] 
  │  (File selected via drag-and-drop or file picker)
  ▼
[FILE_SELECTED]
  │  (Extract client metadata: format, dimensions, size)
  ▼
[VALIDATING]
  │  (Verify magic bytes, aspect ratio, size limits)
  ▼
[UPLOADING]
  │  (Stream bytes to FastAPI gateway with progress event)
  ▼
[UPLOAD_ACCEPTED]
  │  (Server issues session ID and allocates memory)
  ▼
[PROCESSING]
  │  (Multi-stage pipeline execution: models or marching cubes)
  ▼
[FINALIZING]
  │  (Parse response payload, format geometry, compute metrics)
  ▼
[COMPLETED] ─── (Full clinical results rendered)

* [FAILED]: Dispatched on any HTTP 4xx/5xx or validation rejection; shows clear error with Retry button.
* [CANCELLED]: Dispatched when user aborts; frees client object URLs and resets UI.
```

---

## 2. COMPONENT FEATURES

The `ProcessingStatusPanel` provides:
1. **Real-Time Timer:** Formatted `mm:ss` counter tracking elapsed time from submission.
2. **Step Tracker:** 'Step X of Y' counter with mini progress cards showing completed, active, and upcoming stages.
3. **Animated Progress Bar:** Smooth indeterminate pulse for variable-length model execution, percentage bar when progress is measurable.
4. **User Controls:** Cancel button during `UPLOADING` and `PROCESSING`; Retry button on `FAILED`; Reset button on `COMPLETED`.

---

## 3. STAGE DEFINITIONS PER PIPELINE

### 3.1 2D Chest Radiograph Screening Stages
1. **Format & Input Validation:** Verifies DICOM / PNG / JPEG format and minimum 224 × 224 resolution.
2. **Intensity Normalization:** Min-max contrast scaling and anatomical orientation verification.
3. **5-Model Orchestration:** Concurrent execution of MSD121, Phase 10A, NIH DenseNet121, and 2x ResNet18.
4. **Consensus Computation:** Disease-specific eligibility voting, confidence scoring, and Grad-CAM generation.

### 3.2 Dual-View 3D SSM Stages
1. **Dual-Image Validation:** Validates presence and aspect ratios of orthogonal PA and lateral projections.
2. **Joint Preprocessing:** Dual-channel contrast normalization and anatomical rib cage alignment.
3. **Shape Predictor (PCA):** Neural network predicts 20 principal deformation mode weights.
4. **3D Surface Synthesis:** Polygonizes watertight bilateral lung boundary mesh and divergence theorem volumetry.

### 3.3 3D CT Volumetric Stages
1. **Volume Ingestion:** SimpleITK volume decoding and voxel spacing inspection.
2. **Isotropic Resampling:** Normalizes voxel spacing to 1.0 mm × 1.0 mm × 1.0 mm.
3. **Hounsfield Windowing:** Applies lung (-600/1500 HU) and mediastinum (50/350 HU) window presets.
4. **Morphological Segmentation:** Connected-component labeling isolating Left Lung, Right Lung, and Airways.
5. **Marching Cubes Extraction:** Watertight polygon surface extraction with boundary padding.
6. **MPR Tri-Planar Slicing:** Generates Axial, Coronal, and Sagittal cross-sectional slices.
