# LungVision AI 3.1.1 — Option A: Explicit Demo Mode & Isolation Audit

**Target Release:** 3.1.1  
**Base Release:** 3.1.0  
**Git Branch:** `feature/lungvision-ai-3.1.1-ux-data-integrity`  
**Audit Date:** 2026-11-24  
**Implementation Choice:** Option A (Explicit Demo Mode)  
**Acceptance Status:** `VERIFIED FIXED`

---

## 1. Architectural Intent: Option A vs. Auto-Demonstration

In clinical and research environments, accidental conflation of synthetic demo cases with actual patient data presents a serious compliance and safety concern.

LungVision AI 3.1.1 strictly implements **Option A (Explicit Demo Mode)**:
1. No demo data is loaded on launch.
2. Demo mode is entered **only** through explicit user intent:
   - Clicking `Try Demo X-Ray` in 2D X-Ray Screening.
   - Clicking `Try Demo CT Volume` in 3D CT Explorer.
   - Clicking `Try SSM Demo` in Dual-View CXR Research Lab.
   - Passing `?demo=true` or `?sample=true` explicitly in the URL query string.
3. While demo mode is active:
   - A persistent, prominent amber banner is displayed: `DEMO DATA — This examination is demonstration data from canonical synthetic priors. It is not saved to clinical history.`
   - An explicit `Exit Demo` action is available at all times, restoring the workspace to a completely clean, unpopulated initial state.
   - Demonstration runs are isolated from local storage and **never** pollute the clinical audit ledger.

---

## 2. Workspace-by-Workspace Demo Mode Verification

### A. 2D Chest X-Ray Screening (`/xray`)
* **Trigger:** User clicks `Try Demo X-Ray` or navigates with `?sample=true`.
* **Behavior:** Loads `/samples/sample_frontal.png` as `demo_frontal_chest_xray.png`. Sets `provenance = 'DEMO_EXAMINATION'`.
* **UI Indicator:** Persistent amber banner displayed above the analysis card. Header shows `Exit Demo` button.
* **History Isolation:** In `runInference()`, `addHistoryItem` is conditionally bypassed when `provenance === 'DEMO_EXAMINATION'`.
* **Exit Demo:** Resets file, preview URL, inference results, zoom scale, and clears provenance back to `null`.
* **Verified Screenshot:** `08_xray_file_selected.png`, `11_xray_consensus_results.png`.

### B. 3D CT Explorer (`/ct-explorer`)
* **Trigger:** User clicks `Try Demo CT Volume` or navigates with `?demo=true`.
* **Behavior:** Sets `activeScanId = 'demo_thoracic_scan'` and `activeScanProvenance = 'DEMO_EXAMINATION'`. Fetches scan metadata, segmentation masks, and Three.js watertight meshes.
* **UI Indicator:** Persistent amber banner displayed at the top of the workspace: `DEMO DATA — Viewing sample thoracic scan (LIDC-IDRI-0002). Results are not saved to clinical history.`
* **Exit Demo:** Calls `handleExitDemo()`, setting `activeScanId = null`, `activeScanProvenance = null`, unloading all Three.js meshes from GPU memory, and returning to the empty workspace card.
* **Verified Screenshot:** `17_ct_bilateral_lungs.png` through `22_ct_all_organs.png`.

### C. Dual-View CXR Research Lab (`/dual-view`)
* **Trigger:** User clicks `Try SSM Demo` or navigates with `?demo=true` / `?sample=true`.
* **Behavior:** Concurrently loads `/samples/sample_frontal.png` and `/samples/sample_lateral.png`. Sets `patientId = 'DEMO-LIDC-0002'` and `provenance = 'DEMO_EXAMINATION'`. Automatically triggers 3D SSM surface fitting.
* **UI Indicator:** Persistent amber banner displayed at top of workspace: `DEMO DATA — This 3D SSM reconstruction is running with synthetic demonstration radiographs. It is isolated from real patient history records.`
* **Exit Demo:** Calls `handleExitDemo()`, clearing frontal and lateral files, clearing 3D reconstruction and patient volumetry results, and resetting `patientId` to `''`.
* **Verified Screenshot:** `31_ssm_both_uploaded.png`, `33_ssm_successful_3d.png`.

---

## 3. Storage & History Isolation Verification

To verify that demo examinations cannot contaminate real clinical history:
1. Ran full inference on `demo_frontal_chest_xray.png` in `/xray`.
2. Inspected `useHistoryStore` state and `localStorage.getItem('lungvision_history')`.
3. Confirmed **zero** entries added during demo execution.
4. Uploaded a clinical file (`PATIENT_0042_PA.png`): Confirmed entry logged with `provenance: 'NEW_EXAMINATION'`.

---

## 4. Acceptance Status

**Option A (Explicit Demo Mode)** is fully functional, strictly isolated, and verified across all workspaces. Status: `VERIFIED FIXED`.
