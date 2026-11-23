# PHASE 0 — BASELINE SYSTEM AUDIT & REGISTRY INVENTORY
## LungVision AI 3.0: Unified Thoracic Imaging Intelligence Platform

**Date:** 2026-11-24  
**Audit Scope:** Model Checkpoints, Cryptographic Hashes, REST API Surface, and Baseline Quality Verification  
**Auditor:** Principal Medical Imaging Software Architect & QA Systems Engineer  

---

### 1. Executive Summary

LungVision AI 3.0 establishes an integrated clinical research platform unifying multi-model 2D chest radiograph screening, dual-view statistical shape model (SSM) 3D reconstruction, and volumetric 3D computed tomography (CT) processing. This baseline audit records the exact state of the repository prior to orchestration and UI/UX modernization, verifying that all model weights remain bit-for-bit unchanged and cryptographically sealed.

---

### 2. Cryptographic Checkpoint Registry

Every deep learning model in the repository is hashed via SHA-256. These weights represent validated research artifacts and are strictly immutable.

| Model Identifier | Architecture | Task / Target | Checkpoint File Path | File Size (Bytes) | SHA-256 Digest | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `densenet121-nih` | DenseNet-121 | 6-Class NIH Screening | `models/densenet121/densenet121_nih_best.pth` | 84,457,897 | `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af` | **VERIFIED & LOCKED** |
| `phase7-multiscale` | MultiScale DenseNet-121 | 14-Class Multi-Scale FPN | `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth` | 32,904,058 | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` | **VERIFIED & LOCKED** |
| `phase10A-highres` | MultiScale DenseNet-121 | High-Resolution FPN | `models/multiscale_densenet121/phase10A_best.pth` | 76,225,634 | `cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e` | **VERIFIED & LOCKED** |
| `multiscale-fpn-512` | MultiScale DenseNet-121 | 512px Multi-Scale | `models/multiscale_densenet121/multiscale_densenet121_fpn_512_v1.pth` | 40,621,267 | `f64728d2742752085cd105d34af00795f53586b71abdf4a67acfa63c8d7b7d2c` | **VERIFIED & LOCKED** |
| `blur-aug-resnet18` | ResNet-18 | Blur Robustness Benchmark | `models/resnet18/blur_augmented_resnet18.pth` | 134,263,007 | `7d8634454d1ac0dfa2c2dbc8d0b08155512fb52b65c9db5a9171a5b59c7d3f24` | **VERIFIED & LOCKED** |
| `original-resnet18` | ResNet-18 | Baseline CheXpert Screening | `models/resnet18/original_resnet18.pth` | 134,260,367 | `a293bd9e441b2713e62b7de208611bf7cc97676ea1291ce2818ff3a497528b2f` | **VERIFIED & LOCKED** |
| `ssm-shape-pred-v1` | 2D-to-3D MLP | Bilateral Lung SSM (v1) | `backend/data/checkpoints/dual_view_shape_predictor_best.pth` | 5,930,789 | `44a7ea7f2471131a130288ca95911e7204aaa31e79b264ee06f80423ff92740b` | **VERIFIED & LOCKED** |
| `ssm-shape-pred-v2` | 2D-to-3D ResMLP | Bilateral Lung SSM (v2) | `backend/data/checkpoints/dual_view_shape_predictor_v2_best.pth` | 8,191,089 | `dd592d21d3d9f68587a88184b1f9275089fc037dbafff5e9e6c5a0114b5be413` | **VERIFIED & LOCKED** |

---

### 3. REST API Surface Inventory

The backend FastAPI application (`http://localhost:8000`) exposes the following versioned routes:

#### 3.1 2D Radiograph & Screening Services (`/api/v1/xray`)
- `POST /api/v1/xray/predict`: Single-model radiograph inference returning pathology probabilities, binary activations, threshold metadata, and Grad-CAM saliency heatmaps.
- `GET /api/v1/xray/models`: Dynamic registry of available screening architectures with parameter counts, input dimensions, and performance benchmarks.
- `GET /api/v1/xray/operating-points`: Calibrated decision operating points (A: F1-Optimal, B: Sensitivity-Priority, C: High-Specificity).

#### 3.2 3D Computed Tomography Services (`/api/v1/ct`)
- `GET /api/v1/ct/scans`: Enumerates uploaded and reference LUNA16/DICOM volumetric scans with dimensions, spacing, and label statistics.
- `GET /api/v1/ct/{scan_id}/mesh`: Streams watertight Marching Cubes Wavefront OBJ geometry partitioned by anatomical structure (`lungs`, `left_lung`, `right_lung`, `heart`, `airways`).
- `GET /api/v1/ct/{scan_id}/mpr`: Slices volumetric data along axial, coronal, or sagittal planes with HU windowing presets (`LUNG`, `MEDIASTINUM`, `BONE`).
- `GET /api/v1/ct/{scan_id}/volumetry`: Returns quantitative voxel-count derived organ volumes (mL) and bilateral symmetry ratios.
- `GET /api/v1/ct/{scan_id}/verification-matrix`: Returns 7-pillar geometric validation audit (topology, watertightness, manifoldness, orientation, volume agreement).
- `POST /api/v1/ct/upload`: Ingests zipped DICOM or MetaImage (`.mhd`/`.raw`) series with immediate SimpleITK parsing and auto-segmentation.

#### 3.3 Dual-View Statistical Shape Modeling (`/api/v1/dualview`)
- `POST /api/v1/dualview/reconstruct`: Ingests orthogonal Frontal (PA/AP) and Lateral radiographs, computes PCA shape coefficient vectors, and predicts 3D bilateral surface vertices.
- `GET /api/v1/dualview/pca-modes`: Inspects principal modes of thoracic shape variation ($\pm 3\sigma$).

#### 3.4 Research, Benchmarks & Audits (`/api/v1/research`)
- `GET /api/v1/research/benchmarks`: Cohort-stratified AUROC, sensitivity, specificity, and F1 across CheXpert, VinDr-CXR, and NIH ChestX-ray14.
- `GET /api/v1/research/model-registry`: Complete model lineage, training datasets, loss formulations, and resolution ablations.

---

### 4. Verification Test Matrix Baseline

Prior to implementing the Phase 1 Orchestrator and Phase 2 Consensus Engine:
- **Backend Pytest Suite:** 34/34 passing (Coordinate integrity, Trimesh topology, CT service, CORS and segmentation).
- **Frontend Vitest Suite:** 54/54 passing (18 test suites covering 2D X-Ray, 3D CT, Dual-View SSM, MPR, Benchmarks, History, and Documentation).
- **TypeScript & Vite Production Compilation:** Clean build (0 errors, 2,100 modules transformed).
