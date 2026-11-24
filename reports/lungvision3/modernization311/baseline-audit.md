# LUNGVISION AI 3.1.1 — REPOSITORY & RUNTIME BASELINE AUDIT
## UX Refinement, Data Integrity & Examination Workflow Baseline

**Product:** LungVision AI  
**Target Release:** 3.1.1  
**Base Release:** LungVision AI 3.1.0 (Commit `4545378`)  
**Git Branch:** `feature/lungvision-ai-3.1.1-ux-data-integrity`  
**Audit Date:** 2026-11-24  
**Audit Team:** Principal Software Architect, Senior Medical Imaging Engineer, Three.js Specialist, UI/UX Lead  
**Audit Objective:** Perform exhaustive code and runtime reconnaissance to identify root causes of premature data preloading, dashboard telemetry overcrowding, state provenance ambiguity, and lack of explicit examination restoration.

---

## 1. REPOSITORY & RUNTIME STATUS

### 1.1 Git Environment
- **Branch:** `feature/lungvision-ai-3.1.1-ux-data-integrity` (branched cleanly from `feature/lungvision-ai-3.1-modernization`).
- **Base Commit:** `4545378f519869960a6641edd55e56e225431212` (`feat(v3.1): complete product modernization, visualization reconstruction & documentation consolidation`).
- **Working Tree:** Clean, 0 uncommitted changes.

### 1.2 Active Runtime Services
- **Backend Service:** FastAPI on `http://127.0.0.1:8000` (Python 3.11.9, uvicorn daemon).
  - Health endpoint `/api/v1/health` returning `{"status": "healthy", "version": "1.0.0"}`.
  - CT volume endpoints: `/api/v1/ct/*` serving SimpleITK 3D slices, marching cubes meshes, and LUNA16 nodule annotations.
  - X-ray orchestrator: `/api/v1/xray/orchestrate` executing 5 locked models.
  - SSM reconstruction: `/api/v1/reconstruction/*` executing bi-planar shape estimation.
- **Frontend Service:** React 18.3.1 + Vite 5.4.21 dev server on `http://localhost:5173`.
  - HTTP 200 OK across canonical routes.

---

## 2. CANONICAL ROUTES & ACTIVE ARCHITECTURE

| Route | Primary Component | Current Responsibility |
| :--- | :--- | :--- |
| `/dashboard` | `frontend/src/features/dashboard/DashboardPage.tsx` | Main workstation landing page, quick workspace links, recent activity, system telemetry |
| `/xray` | `frontend/src/features/xray/XrayPage.tsx` | 2D radiograph ingestion, automated 5-model orchestration, 14-disease consensus |
| `/dual-view` | `frontend/src/features/xray/DualViewXRayPage.tsx` | Bi-planar orthogonal radiographs (frontal + lateral), 20-mode 3D SSM reconstruction |
| `/ct-explorer`| `frontend/src/features/ct/CTExplorerPage.tsx` | 3D thoracic volumetric mesh inspection, functional organ isolation, MPR orthogonal slicing |
| `/research-docs` | `frontend/src/features/research/ResearchDocsPage.tsx` | Unified 8-tab research benchmarks, model registry, system architecture, technical library |
| `/history` | `frontend/src/features/history/HistoryPage.tsx` | Ephemeral session history and clinical audit ledger |
| `/settings` | `frontend/src/features/settings/SettingsPage.tsx` | Display preferences, threshold profiles, system diagnostics |

---

## 3. UNEXPECTED DATA SOURCES & ROOT CAUSE INVESTIGATION

The prompt identified two primary defects requiring deep investigation:
- **Defect A:** The dashboard is overcrowded with technical model inventory, telemetry, and internal engineering details.
- **Defect B:** The application displays 3D lung reconstructions, quantitative values, patient identifiers, or SSM geometry when no new examination has been uploaded.

Exhaustive code inspection identified the exact root causes:

### 3.1 CT Explorer Preloaded Data Root Cause (Defect B)
- **Inspected Files:** `frontend/src/features/ct/CTExplorerPage.tsx` (lines 50-65) and `frontend/src/store/useAppStore.ts` (line 52).
- **Finding:**
  ```typescript
  // CTExplorerPage.tsx
  const [activeScanId, setActiveScanId] = useState<string>('demo_thoracic_scan');
  
  // useAppStore.ts
  activeScanId: 'demo_thoracic_scan',
  ```
- **Consequence:**
  When `CTExplorerPage` mounts, `activeScanId` is hardcoded to `'demo_thoracic_scan'`. The page immediately issues asynchronous requests:
  - `ctApi.getMetadata('demo_thoracic_scan')`
  - `ctApi.getAnnotations('demo_thoracic_scan')`
  - `ctApi.getMeasurements('demo_thoracic_scan')`
  - Mounts `<ThreeMeshCanvas activeScanId={activeScanId} ... />`
  This causes Three.js to immediately load the precomputed bilateral lung mesh, heart mesh, and airways mesh for `demo_thoracic_scan` upon first navigating to `/ct-explorer`, bypassing the empty state completely without explicit user consent.

### 3.2 Dual-View SSM Preloaded Geometry & Volumetrics Root Cause (Defect B)
- **Inspected File:** `frontend/src/features/xray/DualViewXRayPage.tsx` (lines 89, 235-255, 1206-1350).
- **Finding:**
  1. Line 89: `const [patientId, setPatientId] = useState<string>('LIDC-IDRI-0002');` — Hardcoded default patient ID.
  2. Lines 235-255:
     ```typescript
     useEffect(() => {
       const fetchInitialData = async () => {
         const [info, baseline] = await Promise.all([
           reconstructionApi.getModelInfo().catch(() => null),
           reconstructionApi.getCanonicalBaseline().catch(() => null),
         ]);
         if (!isCancelled) {
           if (info) setSsmModelInfo(info);
           if (baseline) setPatientReconstructionResult(baseline); // <--- POPULATES ACTIVE RESULT
         }
       };
       fetchInitialData();
     }, []);
     ```
  3. Lines 1206-1350: The 3D viewer `<SSM3DReconstructionViewer />` and `Thoracic Organ Volumetry` card are rendered unconditionally in the JSX.
- **Consequence:**
  On initial mount, `getCanonicalBaseline()` loads a reference mesh with ~14,302 vertices and pre-populated volumetry (3,400 mL TLV, right lung 1,900 mL, left lung 1,500 mL, CTR 0.45). The user sees a fully rendered 3D lung mesh and patient measurements before uploading any frontal or lateral radiograph!

### 3.3 Dashboard Engineering Clutter Root Cause (Defect A)
- **Inspected File:** `frontend/src/features/dashboard/DashboardPage.tsx` (lines 335-460).
- **Finding:**
  The dashboard contains Section 4: "System Health & Model Readiness", which queries `modelApi.listModels()` on mount and renders:
  - Backend status, Readiness status, Runtime device (CPU/GPU), Event Loop status.
  - Active Model Inventory card with parameter counts (`8.07M`, `11.18M`), architecture names, classification head class counts, and "Frozen Checkpoint / Ready" badges.
- **Consequence:**
  The landing experience is crowded with internal machine-learning and framework telemetry rather than being a clinical workstation oriented around starting new patient examinations.

### 3.4 History Reopening & Cross-Session Isolation Gap
- **Inspected Files:** `frontend/src/features/history/HistoryPage.tsx` and `frontend/src/store/useHistoryStore.ts`.
- **Finding:**
  1. `HistoryPage.tsx` presents a read-only audit log with export and clear actions, but lacks an explicit "Reopen Examination" action.
  2. `useHistoryStore.ts` persists session logs, but there is no mechanism to selectively load an examination into the active workspace with explicit `RESTORED_EXAMINATION` provenance.
  3. No explicit `ExaminationContext` exists to track provenance (`NEW_EXAMINATION`, `RESTORED_EXAMINATION`, `DEMO_EXAMINATION`, `REFERENCE_ANATOMY`).

---

## 4. FUNCTIONALITY TO PRESERVE (NON-NEGOTIABLES)

1. **5 Locked PyTorch Model Weights & Checkpoints:**
   - `msd121_224_weighted_bce_direct.pth` (`7dc735ee00...`)
   - `phase10A_best.pth` (`cbea088f04...`)
   - `densenet121_nih_best.pth` (`8d3690cd04...`)
   - `dual_view_shape_predictor_best.pth` (`44a7ea7f24...`)
   - `dual_view_shape_predictor_v2_best.pth` (`dd592d21d3...`)
   - Zero model retraining, zero modification of locked weights.
2. **5-Model Automatic Orchestration & 14-Disease Consensus Engine:**
   - Single "Analyze Chest Radiograph" action triggering multi-label and binary screening.
   - Dual Doctor/Patient explainability modes with Grad-CAM overlays.
3. **SimpleITK 3D CT Volumetric Pipeline:**
   - Marching Cubes surface extraction, Multi-Planar Reconstruction (Axial, Coronal, Sagittal) slice generator.
   - Functional organ isolation (Lungs, Right Lung, Left Lung, Airways, Heart).
4. **Three.js 3D Visualizations & Dynamic Camera Framing:**
   - `reframeCameraToStructure` dynamic bounding-box auto-framing.
   - Watertight solid crimson cardiac material (`#be123c`) and suppression of floating points.
   - Distinctive navy SSM background (`0x070d1e`) with wireframe + translucent inner shell (`opacity: 0.28`).
5. **Unified Research & Documentation Center:**
   - Single destination `/research-docs` hosting 8 integrated tabs and Gemini Docs Assistant.

---

## 5. PLANNED REMEDIATION STRATEGY

1. **Phase 1: Examination Data Integrity & Provenance:**
   - Create unified TypeScript types for `ExaminationProvenance` (`NEW_EXAMINATION`, `RESTORED_EXAMINATION`, `DEMO_EXAMINATION`, `REFERENCE_ANATOMY`) and `ProcessingState`.
   - Implement `ExaminationState` isolating active scan ID, patient ID, mesh buffers, and quantitative volumetrics.
2. **Phase 2: Explicit Demo Mode:**
   - Add explicit `Try Demo` button in CT Explorer and Dual-View CXR.
   - Clear visual `DEMO DATA` badge whenever demo assets are active.
   - Guarantee zero demo data loading during normal page initialization.
3. **Phase 3: Task-Oriented Dashboard Redesign:**
   - 4 clean primary areas: (A) Welcome Header with minimal connection badge; (B) Start New Examination (4 clear cards); (C) Recent Examinations with real summaries and explicit Reopen action; (D) Minimal system status.
   - Relocate model inventory, parameter counts, and event-loop telemetry to `/research-docs` and `/settings`.
4. **Phase 4: CT Explorer Empty & Loaded Workflows:**
   - Clean initial empty state: "Upload a CT volume to begin exploring its anatomy" with "Upload CT" and "Try Demo" actions.
   - `activeScanId` initialized to `null`.
   - Measurements and meshes only rendered when an active examination exists.
5. **Phase 5: Dual-View SSM Empty & Auto Reconstruction:**
   - Initialize with `patientReconstructionResult = null`, `reconstructionResult = null`, `patientId = ''`.
   - Remove automatic `getCanonicalBaseline()` population on mount.
   - Render 2 upload cards and a neutral placeholder in the 3D viewer until valid radiographs are provided.
   - Automatic reconstruction execution triggered only after both frontal and lateral radiographs are validated.
6. **Phase 6 & 7: History & Explicit Restoration:**
   - Add "Reopen" action to dashboard recent activity and session history rows.
   - Ensure clean state isolation when switching between new, restored, and demo examinations.

---

**AUDIT APPROVAL:** Baseline audit complete. Ready to begin Phase 1 implementation.
