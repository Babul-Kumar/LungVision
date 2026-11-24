# LungVision AI 3.1.1 — Data Integrity & Initial State Audit

**Target Release:** 3.1.1  
**Base Release:** 3.1.0 (commit `4545378`)  
**Git Branch:** `feature/lungvision-ai-3.1.1-ux-data-integrity`  
**Audit Date:** 2026-11-24  
**Audit Scope:** Initial application state, provenance lifecycle, and state isolation across all workspaces.  
**Acceptance Status:** `VERIFIED FIXED`

---

## 1. Executive Summary

In LungVision AI 3.1.0, several views suffered from "eager state initialization":
1. **CT Explorer:** Preloaded a 3D bilateral lung mesh and cardiac mesh from a hardcoded `demo_thoracic_scan` on mount.
2. **Dual-View CXR Lab:** Eagerly called `reconstructionApi.getCanonicalBaseline()` on mount and hardcoded `patientId = 'LIDC-IDRI-0002'`, populating a 3,400 mL lung volume without radiograph ingestion.
3. **Session History:** Did not differentiate between demo examinations, restored historical sessions, and live clinical screenings.

Under LungVision AI 3.1.1, the **Zero Eager State Principle** has been implemented across the entire application stack:
> *"No examination without an explicit source. No visualization without valid data. No historical restoration without user action. No demonstration data without explicit consent."*

---

## 2. Initial State Verification Across All 7 Views

| View Route | Target Behavior on Fresh Launch | Verification Finding | Status |
| :--- | :--- | :--- | :--- |
| `/` (Dashboard) | No active examination, clean 4-card task interface, friendly empty history state. | `activeScanId` is `null`. No model parameter counts or event loop internals displayed. | `VERIFIED FIXED` |
| `/xray` (X-Ray Screening) | Upload-first dropzone with format restrictions. No pre-analyzed pathologies. | Clean dropzone rendered. No prior predictions or simulated metrics present. | `VERIFIED FIXED` |
| `/ct-explorer` (3D CT Explorer) | Empty CT state ("Upload a CT volume to begin exploring its anatomy"). | ThreeMeshCanvas checks `if (!scanId) return;`. Zero geometry loaded into Three.js scene. | `VERIFIED FIXED` |
| `/dual-view` (Dual-View CXR Lab) | 2 clean radiograph upload cards, empty 3D viewport placeholder, no volumetry. | `patientId = ''`. Mount hook does not fetch canonical baseline. Zero meshes loaded. | `VERIFIED FIXED` |
| `/history` (Audit Ledger) | Real chronological session history or friendly empty state with zero stale items. | Search input and filter tabs active. Restored items open only on explicit user click. | `VERIFIED FIXED` |
| `/docs` (Research Docs) | Full static system architecture, model registry, and clinical benchmarks. | Clean educational view without active examination state leaks. | `VERIFIED FIXED` |
| `/settings` (Preferences) | User configuration, device telemetry, and cache management controls. | Clean isolated settings state. | `VERIFIED FIXED` |

---

## 3. Provenance Architecture & Lifecycle Enforcement

To ensure strict provenance tracking across the application, the canonical type `ExaminationProvenance` was introduced in `frontend/src/types/examination.ts`:

```typescript
export type ExaminationProvenance =
  | 'NEW_EXAMINATION'        // User uploaded files in current session
  | 'RESTORED_EXAMINATION'   // Restored from history/localStorage via explicit user action
  | 'DEMO_EXAMINATION'       // Loaded via explicit "Try Demo" action; isolated from clinical history
  | 'REFERENCE_ANATOMY';     // Reference geometry loaded for comparison purposes
```

### Lifecycle Rules:
1. **New Examination:** When a user uploads a radiograph or CT volume, `provenance` is set to `'NEW_EXAMINATION'`. Upon completion, results are logged to the clinical history ledger.
2. **Demo Examination:** When a user clicks "Try Demo", `provenance` is set to `'DEMO_EXAMINATION'`. A persistent amber `DEMO DATA` banner is displayed with an `Exit Demo` button. Inferences conducted in this mode are **never** logged to the clinical history ledger.
3. **Restored Examination:** When a user clicks "Reopen" in Session History or Dashboard, `provenance` is set to `'RESTORED_EXAMINATION'`. An indigo `RESTORED SESSION` banner is displayed with a `Close Session` button.
4. **Reference Anatomy:** Used solely for comparison overlays (e.g. held-out LUNA16 ground truth meshes).

---

## 4. Root Cause Analysis & Permanent Code Fixes

### A. CT Explorer Eager Loading
* **Root Cause:** `frontend/src/store/useAppStore.ts` and `CTExplorerPage.tsx` initialized `activeScanId = 'demo_thoracic_scan'`.
* **Fix Applied:** Changed `activeScanId` initial value to `null`. Added `activeScanProvenance` tracking. In `ThreeMeshCanvas.tsx`, added early return `if (!scanId) { setIsLoading(false); return; }`.

### B. Dual-View CXR SSM Eager Reconstruction
* **Root Cause:** `DualViewXRayPage.tsx` called `reconstructionApi.getCanonicalBaseline()` in a mount `useEffect` and set `patientReconstructionResult(baseline)`. It also hardcoded `patientId = 'LIDC-IDRI-0002'`.
* **Fix Applied:** Removed `getCanonicalBaseline()` call from mount hook; set `patientId = ''` initially. Added clean empty-state placeholders for both the 3D viewport and thoracic volumetry cards.

### C. History Isolation
* **Root Cause:** All completed screenings automatically logged into `addHistoryItem` regardless of whether they were synthetic demo cases.
* **Fix Applied:** Added guard `if (provenance !== 'DEMO_EXAMINATION') addHistoryItem(...)` in `XrayPage.tsx` and `DualViewXRayPage.tsx`.

---

## 5. Audit Conclusion

All eager-loading anti-patterns have been permanently eliminated. LungVision AI 3.1.1 strictly complies with the Zero Eager State Principle. Data integrity across all seven views is verified.
