# LUNGVISION AI 3.1 — BASELINE AUDIT & REPOSITORY INTEGRITY REPORT

**Date:** 2026-11-24  
**Release:** LungVision AI 3.1.0  
**Active Branch:** `feature/lungvision-ai-3.1-modernization`  
**Base Commit:** `4428e98` ("feat(xray): remove manual model selection, implement automated 5-model orchestration UX")  
**Environment:** Windows | React 18 + TypeScript + Vite | FastAPI + PyTorch + SimpleITK + Three.js  

---

## 1. EXECUTIVE SUMMARY & BASELINE PURPOSE

This document establishes the verified baseline for the LungVision AI 3.1 product modernization. LungVision AI is an experimental decision-support and medical imaging intelligence platform featuring:
1. **2D Chest Radiograph Screening:** Automated five-model orchestration (MultiScale DenseNet121, Phase 10A, NIH DenseNet121, ResNet18) computing a 14-disease consensus matrix.
2. **Dual-View 3D Statistical Shape Modeling (SSM):** Bilateral lung surface reconstruction from paired frontal (PA/AP) and lateral chest radiographs.
3. **3D CT Volumetric Exploration:** SimpleITK-based classical lung segmentation, multi-organ mesh extraction (lungs, airways, heart reference), Multi-Planar Reconstruction (MPR), and LUNA16 pulmonary nodule correlation.
4. **Research & Documentation Center:** Unified clinical benchmarking, model registry, architecture documentation, audit history, and Gemini documentation assistant.

---

## 2. REPOSITORY & CHECKPOINT INTEGRITY VERIFICATION

As mandated by Non-Negotiable Rule 1.1, zero model retraining or weight modification is permitted. All core model checkpoints have been verified against their locked cryptographic SHA-256 digests.

| Model / Architecture | Checkpoint File Path | Expected SHA-256 Digest | Live SHA-256 Digest | Status |
|---|---|---|---|---|
| **MultiScale DenseNet121** (Phase 7) | `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth` | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` | **VERIFIED MATCH** |
| **Phase 10A MultiScale** (Fine-tuned) | `models/multiscale_densenet121/phase10A_best.pth` | `cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e` | `cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e` | **VERIFIED MATCH** |
| **NIH DenseNet121** (14-Disease) | `models/densenet121/densenet121_nih_best.pth` | `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af` | `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af` | **VERIFIED MATCH** |
| **Dual-View SSM Predictor v1** | `models/ssm_reconstruction/dual_view_shape_predictor_best.pth` | `44a7ea7f2471131a130288ca95911e7204aaa31e79b264ee06f80423ff92740b` | `44a7ea7f2471131a130288ca95911e7204aaa31e79b264ee06f80423ff92740b` | **VERIFIED MATCH** |
| **Dual-View SSM Predictor v2** | `models/ssm_reconstruction/dual_view_shape_predictor_v2_best.pth` | `dd592d21d3d9f68587a88184b1f9275089fc037dbafff5e9e6c5a0114b5be413` | `dd592d21d3d9f68587a88184b1f9275089fc037dbafff5e9e6c5a0114b5be413` | **VERIFIED MATCH** |

Integrity Check Command:
```powershell
python -c "import hashlib, os; [print(f'{f}: {hashlib.sha256(open(f, \'rb\').read()).hexdigest()}') for f in ['models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth', 'models/multiscale_densenet121/phase10A_best.pth', 'models/densenet121/densenet121_nih_best.pth', 'models/ssm_reconstruction/dual_view_shape_predictor_best.pth', 'models/ssm_reconstruction/dual_view_shape_predictor_v2_best.pth']]"
```
Result: 100% cryptographic congruence. Zero model weights or training pipelines modified.

---

## 3. FRONTEND INVENTORY & ROUTE AUDIT

The baseline application defines 10 distinct routes in `frontend/src/App.tsx` and 8 navigation entries in `frontend/src/components/layout/Sidebar.tsx`.

### 3.1 Active Routes

| Route | Component | Purpose | Baseline Status |
|---|---|---|---|
| `/` | `Navigate to /dashboard` | Root redirect | Functional |
| `/dashboard` | `DashboardPage.tsx` | Overview workstation dashboard, quick links, system status | Modernized in Phase 2; needs token harmonization |
| `/xray` | `XrayPage.tsx` | 2D X-ray automatic 5-model orchestration & consensus matrix | Modernized in previous session (`4428e98`) |
| `/dual-view` | `DualViewXRayPage.tsx` | Paired frontal + lateral radiograph 3D SSM reconstruction | Requires automatic trigger on dual upload & visual differentiation |
| `/ct-explorer` | `CTExplorerPage.tsx` | 3D CT volumetric explorer, multi-organ segmentation, MPR | Heart framing & camera reframing needed |
| `/ct` | `CTExplorerPage.tsx` | Alias for `/ct-explorer` | Functional |
| `/research` | `ResearchPage.tsx` | Research benchmarks & AUROC metrics | Separate route; to be unified into `/research-docs` |
| `/models` | `ModelsPage.tsx` | Model Registry & checkpoint inspection | Separate route; to be unified into `/research-docs` |
| `/docs` | `DocumentationPage.tsx` | Technical documentation and RAG search | Separate route; to be unified into `/research-docs` |
| `/history` | `HistoryPage.tsx` | Session history & past screening examinations | Functional |
| `/settings` | `SettingsPage.tsx` | Application settings, thresholds, display modes | Functional |

### 3.2 Navigation Consolidation Requirement

Currently, the sidebar contains separate entries for Research Benchmarks (`/research`), Model Registry (`/models`), and Docs (`/docs`). In LungVision AI 3.1, these are consolidated into 7 core items:
1. Dashboard (`/dashboard`)
2. 2D X-ray Analysis (`/xray`)
3. Dual-View CXR Lab (`/dual-view`)
4. 3D CT Explorer (`/ct-explorer`)
5. Research & Documentation (`/research-docs`)
6. Session History (`/history`)
7. Settings (`/settings`)

---

## 4. BACKEND ENDPOINT INVENTORY

The FastAPI backend runs on `http://127.0.0.1:8000` under prefix `/api/v1`.

### 4.1 Verified API Endpoints

| Endpoint | HTTP Method | Router | Description |
|---|---|---|---|
| `/api/v1/health` | GET | `health.py` | Application status, version, heartbeat |
| `/api/v1/xray/orchestrated-inference` | POST | `xray.py` | Automated 5-model execution & 14-disease consensus |
| `/api/v1/xray/predict` | POST | `xray.py` | Single-model inference with Grad-CAM heatmap |
| `/api/v1/xray/predict-phase10a` | POST | `xray.py` | Dedicated Phase 10A multiscale inference |
| `/api/v1/xray/predict-nih` | POST | `xray.py` | Dedicated NIH DenseNet121 inference |
| `/api/v1/ct/upload` | POST | `ct.py` | CT volumetric upload & metadata extraction |
| `/api/v1/ct/process` | POST | `ct.py` | SimpleITK segmentation, lung & airway mesh generation |
| `/api/v1/ct/mesh/{organ}` | GET | `ct.py` | Serve binary or OBJ mesh for specific organ structure |
| `/api/v1/ct/mpr/{orientation}/{slice_idx}` | GET | `ct.py` | Multi-Planar Reconstruction slice rendering |
| `/api/v1/reconstruction/predict` | POST | `reconstruction.py` | Paired frontal + lateral dual-view SSM 3D prediction |
| `/api/v1/models` | GET | `models.py` | Model registry list and checkpoint metadata |
| `/api/v1/research/benchmarks` | GET | `research.py` | Clinical benchmark metrics and validation datasets |
| `/api/v1/documentation/search` | POST | `documentation.py` | Vector search across indexed clinical documentation |

---

## 5. VISUALIZATION & 3D RENDERING ARCHITECTURE

### 5.1 ThreeMeshCanvas (`ThreeMeshCanvas.tsx`)
- WebGL canvas rendering CT anatomical structures (right lung, left lung, heart, airways).
- **Identified Defect:** Dynamic camera reframing was tied to the combined lung bounding box (~450mm). When the heart mesh is selected alone, the camera remained too far away, making the heart look small or off-center.
- **Reference Anatomy:** The heart mesh is a standardized anatomical reference model used when the uploaded CT scan subvolume does not fully cover the mediastinum. An explicit educational banner ("Heart — Reference Anatomy") must always accompany this view.
- **Geometry Verification:** Unwanted floating dots/points from prior experimental point-cloud loaders have been completely purged from the production pipeline.

### 5.2 Dual-View SSM Canvas (`DualViewCanvas.tsx`)
- Renders the 3D Statistical Shape Model generated by the deep neural network `dual_view_shape_predictor_best.pth`.
- **Identified Defect:** Workflow previously waited for manual button clicks even after both frontal and lateral images were uploaded.
- **Modernization:** Immediate automatic inference once both orthogonal projections are validated. Wireframe plus translucent surface rendering to clearly differentiate statistical approximation from CT volumetric geometry.

---

## 6. BASELINE TEST STATUS

| Test Target | Runner | Passed | Failed | Total | Notes |
|---|---|---|---|---|---|
| Backend Core Tests | `pytest` | 19 | 0 | 19 | Covers orchestrator, registry, inference, coordinates |
| Frontend Typecheck | `tsc --noEmit` | Clean | 0 | Clean | TypeScript strict typing verified |
| Frontend Dev Server | `vite` | Running | 0 | Running | `http://localhost:5173` |

---

## 7. MODERNIZATION SCOPE & NEXT PHASES

1. **Phase 1:** Apply global design tokens (`#F3F6FA` canvas, `#201536` primary text, `#74688B` muted, `#F59E0B` amber highlight, deep navy 3D viewport) and consolidate Sidebar into 7 items.
2. **Phase 2:** Implement unified 10-state upload & processing lifecycle component (`ProcessingStatusPanel.tsx`).
3. **Phase 3:** Reconstruct CT Heart visualization with dynamic bounding-box camera reframing and clear reference anatomy notice.
4. **Phase 4:** Refine CT lung mesh surface quality in SimpleITK service and Three.js canvas.
5. **Phase 5:** Refine MPR viewports and enable automatic Dual-View SSM reconstruction.
6. **Phase 6:** Modernize all page views (Dashboard, X-ray, CT, Dual-View, History, Settings).
7. **Phase 7:** Unify Research Benchmarks, Model Registry, Architecture, and Docs into one Research & Documentation Center (`/research-docs`).
8. **Phase 8:** Clean up and consolidate documentation files under canonical `docs/`.
9. **Phase 9:** Execute complete test suite and capture all 42 required browser verification screenshots.
10. **Phase 10:** Produce 10 comprehensive audit reports and final acceptance documentation.
