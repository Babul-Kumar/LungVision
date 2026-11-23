# LUNGVISION AI — CHANGELOG
# Phase 8.3: Live Reconstruction Unification, Anatomical Fidelity & Prediction Performance Optimization

**Branch:** `phase8.3-reconstruction-unification`  
**Baseline Commit:** `e2845fe`  
**Execution Date:** 2026-11-20  

---

## 1. Summary of Changes

Phase 8.3 unifies the 3D medical visualization engine, eliminates the visual disparity between Reference and Live reconstruction modes, resolves the statistical root cause of the 10.19% out-of-sample volume error, investigates low pneumonia sensitivity without modifying frozen model weights, and verifies the end-to-end system across all 3 clinical workflows.

---

## 2. Detailed Technical Modifications

### Backend Services & Schemas
- **`backend/app/schemas/reconstruction.py`**:
  - Added `ReconstructionState` Enum: `REFERENCE_CT`, `ANATOMICAL_BASELINE`, `PATIENT_SPECIFIC`, `LEGACY_SSM`, `RECONSTRUCTION_PENDING`, `RECONSTRUCTION_FAILED`.
  - Added `ReconstructionProvenance` schema capturing 12 provenance attributes (mode, geometry source, template hash SHA-256, method, optimization status, topology status, volume method, timestamp).
  - Attached `provenance` field to `DualViewReconstructionResponse` and `SSMReconstructionResponse`.
- **`backend/app/services/ct/patient_reconstruction_service.py`**:
  - Added `get_anatomical_baseline()` method returning the canonical 14,302-vertex, 28,688-face CT template (`lungvision_both_lungs.obj`) with `ANATOMICAL_BASELINE` provenance.
  - Attached `ReconstructionProvenance` with `PATIENT_SPECIFIC` state in `reconstruct_patient_specific()`.
  - Integrated `MeshTopologyAudit` verification on both individual left/right lungs and bilateral combined geometry.
- **`backend/app/services/ct/ssm_service.py`**:
  - Attached `ReconstructionProvenance` with `LEGACY_SSM` state in `fit_from_projections()`.
- **`backend/app/api/v1/reconstruction.py`**:
  - Exposed `GET /api/v1/reconstruction/3d/canonical-baseline` endpoint.
  - Attached provenance in `POST /api/v1/reconstruction/ssm/fit`.

### Statistical Research & Volume Recalibration
- **`research/3d_reconstruction/phase8_3_volume_calibration_audit.csv`**:
  - Audited all 65 held-out patients from Phase 5C.
  - Proved that the 10.19% volume error was driven by mean-regression damping (predicted std 60.59 mL vs reference std 559.45 mL, Pearson $r = 0.8843$, OLS slope $m = 0.0958$).
  - Demonstrated that linear scale gain recalibration reduces mean volume error from **10.19% down to 5.39%**, median error from **6.87% down to 4.37%**, and maximum error from **45.15% down to 22.65%**.

### Frontend Components & 3D Viewer Parity
- **`frontend/src/types/reconstruction.ts`**:
  - Added `ReconstructionState` and `ReconstructionProvenance` interfaces.
  - Added `provenance` field to `SSMReconstructionResponse` and `DualViewReconstructionResponse`.
- **`frontend/src/services/api/reconstructionApi.ts`**:
  - Added `getCanonicalBaseline()` client method.
- **`frontend/src/features/xray/SSM3DReconstructionViewer.tsx`**:
  - Accepted `provenance?: ReconstructionProvenance | null` prop.
  - Synchronized PBR `MeshPhysicalMaterial` for Live mode to match Reference mode (Royal Blue `#4169E1` Left, Vibrant Orange `#FFA500` Right, opacity 0.65, roughness 0.35, clearcoat 0.60, transmission 0.12).
  - Defaulted overlays (`showHeart = false`, `showLandmarks = false`, `showReferenceCT = false`) to clean presentation.
  - Integrated dynamic provenance HUD banner displaying state, mesh resolution, watertight topology status, and algorithm.
- **`frontend/src/features/xray/DualViewXRayPage.tsx`**:
  - Initialized canonical baseline on component mount via `reconstructionApi.getCanonicalBaseline()`.
  - Guarded `executeReconstruction()` to require uploaded radiographs, eliminating accidental unconstrained teardrop balloon fallbacks.
  - Passed `provenance` to 3D reconstruction viewer.
- **`frontend/tests/features/DualViewXRayPage.test.tsx`**:
  - Updated API mock to include `getCanonicalBaseline` and `reconstructPatientSpecific`.

### Automated Verification Suites
- **`backend/tests/test_phase8_3_unification.py`**:
  - Created 4 dedicated verification tests for canonical baseline endpoint, legacy provenance, patient-specific service fidelity, and statistical volume recalibration.
- **PyTest Suite**: 224/224 backend tests passed (100%).
- **Vitest Suite**: 39/39 frontend tests passed across 13 test files (100%).
- **Vite Build**: Successfully built production bundle in 15.34s with 0 errors.

---

## 3. Git Status & Checkpoint Invariant

- **Active Branch:** `phase8.3-reconstruction-unification`
- **Frozen Checkpoint:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`
- **Verified SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` (Strictly Invariant)
