# LUNGVISION AI 3.1 — SYSTEM ARCHITECTURE SPECIFICATION

**Release:** LungVision AI 3.1.0  
**Status:** Certified Canonical Documentation  
**Architecture Classification:** Decoupled Multi-Modal Medical Imaging Intelligence Platform  

---

## 1. HIGH-LEVEL ARCHITECTURE OVERVIEW

LungVision AI 3.1 is structured into three strictly decoupled imaging pipelines coordinated by a central FastAPI REST gateway and rendered through a modern React 18 + Three.js workstation interface:

```text
                               +------------------------------------------+
                               |        React 18 Clinical Workstation     |
                               |    (Tailwind Tokens · Three.js · Vite)   |
                               +--------------------+---------------------+
                                                    |
                                          REST / JSON / Stream
                                                    |
                               +--------------------v---------------------+
                               |           FastAPI REST Gateway           |
                               |          (Port 8000 · CORS Guard)        |
                               +----+-------------------+---------------+
                                    |                   |               |
                +-------------------+                   |               +-------------------+
                |                                       |                                   |
                v                                       v                                   v
+-------------------------------+   +-------------------------------+   +-------------------------------+
|     2D Radiograph Screener    |   |     Dual-View 3D SSM Lab      |   |    3D CT Volumetric Engine    |
|   (5 Automated Neural Nets)   |   |   (20-Mode PCA Reconstruction)|   |   (SimpleITK + Marching Cubes)|
| · MultiScale DenseNet121      |   | · Orthogonal PA + Lateral     |   | · Air-Lung Thresholding       |
| · Phase 10A Sensitivity Net   |   | · Joint Normalization         |   | · Morphological Segmentation  |
| · NIH DenseNet121 Reference   |   | · Latent Eigenspace Predictor |   | · Watertight OBJ Generation   |
| · 2x ResNet18 Binary Screeners|   | · Divergence Theorem Volumetry|   | · Tri-Planar MPR Viewports    |
| · 14-Disease Consensus Engine |   | · Wireframe + Translucent 3D  |   | · LUNA16 Nodule Ground Truths |
+-------------------------------+   +-------------------------------+   +-------------------------------+
```

---

## 2. PIPELINE DECOUPLING & ISOLATION GUARANTEES

To maintain clinical validity, the three core pipelines operate under strict architectural boundaries:
1. **Zero Weight Mutation:** Neural weights are locked read-only checkpoints verified by cryptographic SHA-256 hashes.
2. **Independence of 2D Screening and 3D Volumetry:** 2D radiograph disease screening predictions do not affect or synthesize CT voxel arrays, and CT segmentation does not fabricate 2D classification labels.
3. **SSM Statistical Distinction:** The Dual-View Statistical Shape Model (SSM) generates estimated lung boundary meshes from radiographs using 20 PCA eigenvalues; it is explicitly rendered as a translucent wireframe model and never conflated with patient-specific CT voxels.
4. **Anatomical Reference Context:** When an isolated structure (such as the mediastinal heart) falls outside the active CT scan subvolume, standard reference anatomy is displayed with an explicit educational banner and never claimed to be patient-derived segmentation.

---

## 3. COMPONENT BREAKDOWN

| Subsystem | Source Path | Primary Responsibility |
|---|---|---|
| **API Gateway** | `backend/app/main.py` | Route mounting, exception handling, CORS middleware, lifespan model loader |
| **Model Orchestrator** | `backend/app/services/model_orchestrator.py` | Concurrent execution of 5 models and 14-disease consensus derivation |
| **CT Volumetric Service** | `backend/app/services/ct_service.py` | Volume caching, SimpleITK slicing, MPR base64 encoding |
| **Mesh Service** | `backend/app/services/ct/mesh_service.py` | Marching cubes isosurface extraction, boundary padding, OBJ formatting |
| **Reconstruction Service** | `backend/app/services/reconstruction_service.py` | Dual-view PCA latent projection, shape deformation, volumetry calculation |
| **Documentation Service** | `backend/app/api/v1/documentation.py` | Dynamic document indexing, RAG vector retrieval, Gemini assistant endpoint |
| **3D Three.js Viewport** | `frontend/src/features/ct/ThreeMeshCanvas.tsx` | WebGL anatomical rendering, organ isolation, dynamic bounding-box camera reframing |
| **SSM Viewer** | `frontend/src/features/xray/SSM3DReconstructionViewer.tsx` | Wireframe + translucent surface rendering of predicted lung shapes |
