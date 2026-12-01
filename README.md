# LungVision AI — Thoracic Imaging Intelligence, 3D Reconstruction & Volumetric Exploration Workstation

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI 0.110+](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 18.3](https://img.shields.io/badge/React-18.3-61dafb.svg?logo=react&logoColor=black)](https://reactjs.org/)
[![TypeScript 5.6](https://img.shields.io/badge/TypeScript-5.6-3178c6.svg?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Three.js r170](https://img.shields.io/badge/Three.js-r170-000000.svg?logo=threedotjs&logoColor=white)](https://threejs.org/)
[![Vite 6](https://img.shields.io/badge/Vite-6.4-646cff.svg?logo=vite&logoColor=white)](https://vitejs.dev/)
[![Tailwind CSS 3.4](https://img.shields.io/badge/Tailwind%20CSS-3.4-06b6d4.svg?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ed.svg?logo=docker&logoColor=white)](docker-compose.yml)
[![Backend Tests: 472 Passed (excl. 2 pydicom specs)](https://img.shields.io/badge/Pytest-472%20Passed%20(50%2F52%20files)-brightgreen.svg)](docs/qa/TEST_AND_VALIDATION_MATRIX.md)
[![Frontend Tests: 68/68 Passing](https://img.shields.io/badge/Vitest-68%2F68%20Passing%20(21%20files)-brightgreen.svg)](docs/testing/HYBRID_AI_TEST_REPORT.md)
[![Phase 7 Baseline: MultiScaleDenseNet121](https://img.shields.io/badge/Phase%207%20Baseline-MultiScaleDenseNet121%20(AUROC%200.8197)-success.svg)](docs/PHASE7_MODEL_INTEGRATION.md)
[![Phase 10A Fine-Tuned: MultiScaleDenseNet121](https://img.shields.io/badge/Phase%2010A%20Fine--Tuned-NIH%20%2B%20CheXpert%20(AUROC%200.9522)-blueviolet.svg)](docs/PHASE10A_MODEL_INTEGRATION_REPORT.md)
[![Phase 8: Independent Audit](https://img.shields.io/badge/Phase%208-Independent%20Statistical%20Audit%20(Frozen)-blue.svg)](research/phase8_independent_audit/phase8_final_audit.json)
[![3D Parity: 14,302 Vertices](https://img.shields.io/badge/3D%20Parity-14%2C302%20Verts%20%2F%2028%2C688%20Tris-orange.svg)](docs/NOTEBOOK_APPLICATION_3D_PARITY.md)
[![Kaggle: CSE471 Part 1](https://img.shields.io/badge/Kaggle-CSE471%20Part%201%20(IN--CXR)-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/cse471)
[![Kaggle: CSE471 Part 2](https://img.shields.io/badge/Kaggle-CSE471%20Part%202%20(NIH%20Audit)-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/cse471part2)
[![Kaggle: CSE471 Part 3](https://img.shields.io/badge/Kaggle-CSE471%20Part%203%20(Multi--Source)-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/cse471part3)
[![Kaggle: CSE471 Part 4](https://img.shields.io/badge/Kaggle-CSE471%20Part%204%20(3D%20CT%20Audit)-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/cse471part4)
[![Kaggle: NIH DenseNet121 Training](https://img.shields.io/badge/Kaggle-NIH%20DenseNet121%20Training-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification)
[![Kaggle: NIH DenseNet121 Audit & CheXpert](https://img.shields.io/badge/Kaggle-NIH%20DenseNet121%20Audit%20%26%20CheXpert-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification-part2)
[![Kaggle: Phase 7 Grid](https://img.shields.io/badge/Kaggle-Phase%207%20Grid%20(512x512)-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification512x512)
[![Kaggle: Phase 7 Part 2](https://img.shields.io/badge/Kaggle-Phase%207%20Part%202-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification512x512-part2)
[![Kaggle: Phase 7 Recovery](https://img.shields.io/badge/Kaggle-Phase%207%20Recovery%20Run-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/lungvision-ai-phase-7-complete-recovery-run)
[![Kaggle: Phase 7 Recovery Part 2](https://img.shields.io/badge/Kaggle-Phase%207%20Recovery%20Part%202-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/lungvision-ai-phase-7-recovery-run-part2)
[![Kaggle: Phase 10 Multi-Dataset](https://img.shields.io/badge/Kaggle-Phase%2010%20(NIH%20%2B%20CheXpert)-20beff.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/babulkumar07/lungvision-nih-chestxray14-phase10)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**LungVision AI (v3.1.2 / Phase 10D)** is an investigational thoracic medical imaging research workstation and reproducible deep learning platform. It unifies:
1. **Multi-model 2D chest radiograph pathology screening & consensus** across **Phase 7 MultiScaleDenseNet121** (default baseline, Macro Val AUROC `0.8197`), **Phase 10A MultiScaleDenseNet121** (NIH + CheXpert fine-tuned candidate, Macro Val AUROC `0.9522`), **DenseNet121 NIH**, and **dual ResNet18** binary screeners (`original` & `blur_augmented`).
2. **Centralized dataset-segregated threshold governance (Phase 10D)** with 13 validated/reference operating profiles, strict non-averaging comparison (`POST /api/v1/xray/compare`), and unvalidated-source protection for arbitrary uploads.
3. **Hybrid Clinical AI & workstation security governance** featuring HMAC-SHA256 JWT + RBAC authentication, fail-closed secondary AI provider controls (disabled by default; consumer LLMs blocked), deterministic 10-state evidence comparison, PHI identifier hashing, EXIF stripping, and Fernet-encrypted SQLite audit storage.
4. **Bi-planar 2D-to-3D lung surface reconstruction** combining a 20-mode Statistical Shape Model (`ssm_lung_pca_v1.json` / `v2.json`), neural dual-view shape predictors (`DualViewCrossAttentionShapePredictor`), Kendall-Gal vertex uncertainty, Divergence Theorem volumetry, and authoritative 14,302-vertex parity meshes.
5. **Volumetric 3D CT workstation & Beer-Lambert DRR Studio** with orthogonal MPR slicing, deterministic SimpleITK/SciPy segmentation (with scanner-couch air rejection and reference heart/airway subvolume fallbacks), watertight Marching Cubes ($\chi = 2$), 12 LUNA16 nodule annotations, 6-zone parenchymal HU profiling, virtual pathology simulation, DRR AI screening with 3D Grad-CAM projection, and paired 2D/3D ML training sample export.
6. **Research, Benchmark & Semantic Documentation RAG Hub** indexing repository markdown reports across 17 categories with clickable citations.

---

## 1. Technology Stack

### Frontend Workstation (`frontend/`)
| Layer | Technologies & Versions | Purpose in LungVision AI |
| :--- | :--- | :--- |
| **Core Framework & Language** | `React 18.3.1`, `React DOM 18.3.1`, `TypeScript ~5.6.2` | Strict type-checked single-page application (`noUnusedLocals`, `noUnusedParameters`) with lazy route code-splitting. |
| **Build Tool & Bundler** | `Vite 6.4.6` (`@vitejs/plugin-react 4.3`), `Rollup` | Instant HMR dev server (port `5173`, `/api` proxy to `:8000`) and manual vendor chunk splitting (`three`, `recharts`, `vendor`). |
| **Styling & Design System** | `Tailwind CSS 3.4`, `PostCSS 8.4`, `Autoprefixer 10.4`, `clsx`, `tailwind-merge`, `Lucide React` | Luminous clinical theme (`#f3f6fa` canvas, `#ffffff` cards, Aubergine `#201536`, Marigold `#f59e0b`), `Inter` / `JetBrains Mono` / `Cinzel` fonts, and `@media print` styling. |
| **3D WebGL Visualization** | `Three.js r170` (`^0.170.0`), `OrbitControls`, `OBJLoader`, WebGL2 | Physically shaded bilateral lung, cardiac, and airway surface meshes, LUNA16 3D nodule spheres, smooth camera interpolation (`threeCameraAnimator`), and 2D-to-3D Grad-CAM surface heatmaps (`heatmap3d`). |
| **2D Imaging & Charts** | `HTML5 Canvas 2D`, `Recharts 2.15` | Multi-planar CT orthogonal slicing (MPR) with HU windowing + interactive AUROC, AUPRC, calibration, and radar benchmark charts. |
| **State, Routing & HTTP** | `Zustand 5.0`, `React Router DOM 6.28`, `Axios 1.7` | Ephemeral `sessionStorage`/opt-in persistent audit stores (`useHistoryStore`, `useAppStore`), keyboard-navigable routes, hover prefetching, and RFC 7807 API client. |
| **Frontend Testing** | `Vitest 2.1.9`, `@testing-library/react 16.1`, `@testing-library/jest-dom 6.6`, `JSDOM 25.0` | Automated unit, UI hierarchy, consensus, hybrid evidence, Phase 10A/10D, and 3D CT integration tests (`68` tests across `21` suites). |

### Backend Scientific, ML & API Stack (`backend/`)
| Layer | Technologies & Libraries | Purpose in LungVision AI |
| :--- | :--- | :--- |
| **REST API & Async Server** | `Python 3.11+` (`3.11.9` verified; `3.11-slim` Docker), `FastAPI >=0.110.0`, `Uvicorn >=0.28.0`, `Starlette`, `Pydantic >=2.6.0`, `pydantic-settings >=2.2.0`, `python-multipart` | Typed OpenAPI/Swagger (`/docs`, `/redoc`) endpoints, async threadpool offloading for CPU/GPU inference, CORS middleware, and RFC 7807 structured error handlers. |
| **Deep Learning & Computer Vision** | `PyTorch >=2.0.0`, `TorchVision >=0.15.0`, `Pillow >=10.0.0` | MultiScaleDenseNet121 FPN, DenseNet121, ResNet18, `DualViewCrossAttentionShapePredictor` / ResMLP, forward/backward hooks for multi-scale Grad-CAM, and deterministic image decoding. |
| **Scientific & Statistical Computing** | `NumPy >=1.24.0`, `SciPy >=1.10.0`, `scikit-image >=0.20.0`, `scikit-learn`, `Pandas`, `Matplotlib` | L-BFGS-B SSM projection fitting, `cKDTree` surface distances, `ndimage` morphology, Lewiner Marching Cubes, calibration/ROC/bootstrap stats, dataset adapters, and Grad-CAM colormaps. |
| **3D Geometry & Volumetric CT** | `SimpleITK >=2.3.0`, `Trimesh >=4.0.0`, `pydicom` *(optional)* | LPS physical-to-voxel coordinate transforms, HU thresholding segmentation, orthogonal MPR slicing, watertight 2-manifold topology audits ($\chi = 2$), Divergence Theorem volumetry, and clinical DICOM Modality/VOI LUT decoding. |
| **Security, Auth & Persistence** | `PyJWT`, `cryptography` (`Fernet`), `SQLite3`, `HTTPX >=0.25.0`, `hashlib` / `hmac` | HS256 bearer JWT + RBAC, authenticated encryption at rest (`hybrid_audit.db`), SHA-256 checkpoint verification, HMAC PHI minimization, magic-byte/zip-slip upload guards, and TLS enterprise provider transport. |
| **RAG & Cloud Research** | `google-generativeai` *(optional)*, `Jupyter` / `ipywidgets >=8.0.0`, `Kaggle T4 GPU`, `pytest >=7.4.0` | TF-IDF/BM25 semantic documentation search (with optional Gemini augmentation & offline deterministic fallback), Kaggle GPU training notebooks, and `52` backend test suites. |

### Infrastructure, DevOps & Packaging
| Component | Files | Purpose |
| :--- | :--- | :--- |
| **Containerization & Reverse Proxy** | [`docker-compose.yml`](docker-compose.yml), [`backend/Dockerfile`](backend/Dockerfile), [`frontend/Dockerfile`](frontend/Dockerfile), [`frontend/nginx.conf`](frontend/nginx.conf) | Multi-stage Node 20 $\to$ Nginx Alpine SPA serving (ports `80`/`5173`, `150 MB` upload proxy to `/api/`, `/docs`, `/openapi.json`) paired with `python:3.11-slim` FastAPI container. |
| **Windows Native Launchers** | [`run_app.bat`](run_app.bat), [`start_backend.bat`](start_backend.bat), [`start_frontend.bat`](start_frontend.bat), [`scripts/wait_for_services.py`](scripts/wait_for_services.py) | Automatic Python 3.11 detection, frontend dependency check, synchronized backend/frontend startup, health polling, and browser launch. |

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Client ["Frontend Workstation (React 18.3 + TypeScript 5.6 + Three.js r170 + Vite 6)"]
        UI_DASH["Dashboard (/dashboard)\n- Gateway Telemetry & Readiness\n- Recent Session Reopen\n- Quick Station Launchers"]
        UI_XRAY["Unified Chest X-Ray Studio (/xray)\n- 5-Model Orchestration & 14-Disease Consensus\n- Model-Specific Grad-CAM & Doctor/Patient Modes\n- Printable Screening Report & Glossary Modals\n- Inline 3D SSM & Dual-View Tab (/dual-view redirect)"]
        UI_CT["3D CT Workstation (/ct-explorer, /ct)\n- Orthogonal MPR (Axial/Coronal/Sagittal) + HU Presets\n- Watertight Marching Cubes + Reference Heart/Airways\n- LUNA16 12-Nodule Registry & Verification Matrix\n- DRR Studio, 6-Zone HU Profile & 3D Grad-CAM Bridge"]
        UI_RES["Research & Docs Center (/research-docs)\n- Model Registry & SHA-256 Provenance\n- NIH / CheXpert / VinDr Benchmarks (Recharts)\n- Semantic Documentation Library & RAG Q&A\n- Audits & Release History"]
        UI_HIST["History & Settings (/history, /settings)\n- Ephemeral/Opt-In Session Audit Ledger & JSON Export\n- WebGL2 GPU & Gateway Latency Diagnostics"]
    end

    subgraph Gateway ["Reverse Proxy & FastAPI Gateway"]
        NGINX["Nginx SPA Proxy (Docker Port 80 / 5173)"]
        API["FastAPI REST Gateway (Port 8000 · Uvicorn)\n- Auth JWT/RBAC (/auth) & Security Validation\n- OpenAPI /docs & /redoc"]
    end

    subgraph BackendServices ["Backend Scientific, ML & Governance Engines"]
        ORCH["Model Orchestrator & Consensus Engine\n- Isolated 5-Model Execution\n- 14-Disease Taxonomy & 3-State Determination\n- Quality Gate & Model-Specific Grad-CAM"]
        HYB["Hybrid Orchestrator & Audit Store\n- ML + Secondary Clinical AI (Disabled Default)\n- 10-Outcome Evidence Matrix\n- Fernet-Encrypted SQLite & Access Log"]
        PRED["Prediction Engine & Threshold Manager\n- Phase 7 Default & Phase 10A Fine-Tuned\n- 13 Dataset-Segregated Threshold Profiles\n- DenseNet121 NIH & Dual ResNet18"]
        SSM_ENG["SSM & Patient Reconstruction Service\n- 20 PCA Eigenmodes (6,737 V) & Neural Predictor\n- 14,302-V CT Template Parity\n- Divergence Volumetry & Kendall-Gal Uncertainty"]
        CT_ENG["Volumetric CT & DRR Studio Engine\n- SimpleITK HU Segmentation & Couch-Air Filter\n- Watertight Marching Cubes & Trimesh Audit\n- Beer-Lambert DRR, 6-Zone HU & 3D Grad-CAM"]
        RAG["Documentation RAG Service\n- 17-Category Markdown Indexer\n- TF-IDF/BM25 Retrieval + Optional Gemini"]
    end

    subgraph Storage ["Persistent Checkpoints, Geometry & Research Ledgers"]
        WEIGHTS[("Frozen & Fine-Tuned Checkpoints\n- msd121_224_weighted_bce_direct.pth (Phase 7)\n- phase10A_best.pth (Phase 10A)\n- densenet121_nih_best.pth\n- original_resnet18.pth & blur_augmented_resnet18.pth\n- dual_view_shape_predictor[_v2]_best.pth")]
        PROFILES[("Centralized Governance\n- models/threshold_profiles.json\n- models/model_registry.json")]
        GEOMETRY[("3D Geometry & PCA Templates\n- Viewer Result/lungvision_both_lungs.obj (14,302 V)\n- ssm_lung_pca_v1.json & v2.json (20 Modes)")]
        BENCHMARKS[("Evaluation & Audit Ledgers\n- research/ (Phase 2, 7, 8, 3D)\n- reports/ (Phase 3–9.5, LungVision 3.x)\n- experiments/ (Phase 9.6–9.7.5)\n- phase7 result/ & phase_10_result/")]
    end

    UI_DASH --> NGINX
    UI_XRAY --> NGINX
    UI_CT --> NGINX
    UI_RES --> NGINX
    UI_HIST --> NGINX
    NGINX --> API

    API --> ORCH
    API --> HYB
    API --> PRED
    API --> SSM_ENG
    API --> CT_ENG
    API --> RAG

    ORCH --> PRED
    HYB --> ORCH
    PRED --> WEIGHTS
    PRED --> PROFILES
    SSM_ENG --> WEIGHTS
    SSM_ENG --> GEOMETRY
    CT_ENG --> GEOMETRY
    CT_ENG --> PRED
    RAG --> BENCHMARKS
```

---

## 3. Complete Feature Suite (Workstation & Platform Capabilities)

### Workstation UI Modules, Routes & UX Features

| Route | Station / Module | Key Interactive Capabilities |
| :--- | :--- | :--- |
| `/dashboard` | **Station Dashboard** | Live gateway online/offline polling & compute device readiness (`CPU`/`CUDA`), active model inventory summary, quick-launch cards, and one-click reopening of recent session studies. |
| `/xray`<br>*(`/dual-view` redirect)* | **Unified Chest X-Ray Studio (2D + 3D SSM)** | Drag-and-drop / sample radiograph ingestion (`PNG`/`JPEG`/`WebP`, $\le 20\text{ MB}$), interactive pan & zoom viewport, automated **5-model orchestration**, progressive disclosure **14-Disease Consensus Matrix**, **Patient vs. Doctor/Researcher** persona switch, model-specific **Grad-CAM** overlays, dataset validation context (`unknown`, `nih_chestxray14`, `stanford_chexpert`) & operating point selectors, **Medical Glossary** & **Disease Explainability** modals, **Printable / PDF Clinical Report**, Hybrid Secondary AI audit panel, and inline **3D Lung Studio** (`tab=3d`) for bi-planar PA + LL reconstruction & `.obj` export. |
| `/ct-explorer`<br>*(`/ct` alias)* | **3D CT Volumetric Workstation** | Reference LUNA16 demo loader (`Try Demo`) & `.zip` CT upload (`.mhd/.raw`, `.nii`, `.dcm`, $\le 150\text{ MB}$); **Tab 1 (3D Surface Explorer)**: Three.js / Interactive HTML viewer toggle, 6 anatomical isolation presets (`Bilateral Lungs`, `Left Lung`, `Right Lung`, `Heart`, `Airways`, `All Organs`), Trimesh Geometric Verification Matrix; **Tab 2 (MPR Slicer)**: Axial/Coronal/Sagittal orthogonal slicing, mouse-wheel & $\pm 1/\pm 5$ stepping, Cine playback, Zoom/Invert, 4 HU window presets, mask overlays, nodule crosshairs; **Tab 3 (LUNA16 Nodules)**: 12 physical-space nodules with click-to-jump; **Tab 4 (DRR Studio & 3D Bridge)**: Beer-Lambert PA/LL simulation, geometry & noise sliders, 3 virtual pathologies, 6-zone HU profile, DRR AI screening + 3D Grad-CAM projection, paired 2D/3D training bundle export, and Export to Dual-View Lab. |
| `/research-docs`<br>*(`/research`, `/models`, `/docs` redirects)* | **Research & Documentation Center** | 8 unified tabs: `Platform Overview`, `Model Registry` (SHA-256 digests, param counts, operating points), `Research Benchmarks` (Recharts bar/radar charts, ROC/AUPRC, calibration curves, Phase 3 / Phase 4 / External Audit sub-tabs, CSV export), `System Architecture`, `Implementation Specs`, `Testing & Audits`, `Technical Docs & RAG` (17-category split markdown reader, raw download, semantic RAG Q&A with clickable file citations), and `Release History`. |
| `/history` | **Session History & Inference Ledger** | Modality filter (`All`, `X-Ray`, `CT`, `Dual-View 3D SSM`), keyword/patient ID search, `localStorage` persistence with one-click toggle to ephemeral `sessionStorage` mode, base64/geometry payload sanitization (last 50 entries), JSON audit export, clear-ledger confirmation, and one-click study restoration into `/xray` or `/ct-explorer`. |
| `/settings` | **System Configuration & Diagnostics** | Real-time gateway ping latency (ms), `/health` & `/ready` inspection, WebGL2 unmasked GPU vendor/renderer detection, API endpoint copy tool, and documentation library entry point. |
| **Global Shortcuts & Shell** | **Workstation Navigation & Safety** | `Ctrl+K` / `Cmd+K` **Quick Command Switcher** (`QuickCommandModal`) for navigation, demo launches, and persona toggling; `Alt+1`–`Alt+6` direct station switching with hover route prefetching; persistent live UTC clock; collapsible sidebar; and mandatory non-diagnostic disclaimer banners. |

---

### A. 2D Chest Radiograph Pathology Screening, Phase 10A/10D & Consensus Engine

* **Phase 7 MultiScaleDenseNet121 (`lungvision_phase7_msd121_224_direct`) [Primary Baseline Default]**:
  * **Validation Performance**: Macro Validation AUROC **`0.819726`** across **13,501 NIH ChestX-ray14 validation cases**; NIH Test Macro AUROC **`0.7824`** ($N=25,596$); external CheXpert Macro AUROC **`0.6972`** ($N=202$).
  * **Architecture**: DenseNet121 backbone with intermediate multi-scale feature extraction ($P_2, P_3, P_4$), lateral $1\times 1$ projections, $3\times 3$ fusion at $56\times 56$ resolution, dual Global Average + Max Pooling, and 6 decoupled classification heads (**8,071,942 parameters**).
  * **Target Pathologies (Locked 6-Class Order)**: `Cardiomegaly` (`0.8857`), `Edema` (`0.8758`), `Consolidation` (`0.7945`), `Pneumonia` (`0.7591`), `Atelectasis` (`0.7936`), `Pneumothorax` (`0.8095`).
  * **Documentation**: [PHASE7_MODEL_INTEGRATION.md](docs/PHASE7_MODEL_INTEGRATION.md), [MODEL_SELECTION_REPORT.md](docs/MODEL_SELECTION_REPORT.md), [PREPROCESSING_SPECIFICATION.md](docs/PREPROCESSING_SPECIFICATION.md).

* **Phase 10A MultiScaleDenseNet121 (`lungvision_phase10a_msd121_224_direct`) [Fine-Tuned Multi-Dataset Candidate]**:
  * **Cloud Training Provenance**: Initialized from the immutable Phase 7 checkpoint (`7dc735ee...`) and fine-tuned across **NIH ChestX-ray14 + Stanford CheXpert** frontal radiographs in Kaggle notebook [`lungvision-nih-chestxray14-phase10`](https://www.kaggle.com/code/babulkumar07/lungvision-nih-chestxray14-phase10) (local copy: [`notebook/lungvision-nih-chestxray14-phase10.ipynb`](notebook/lungvision-nih-chestxray14-phase10.ipynb)), packaged in [`phase_10_result/LungVision_Phase10A_Package/`](phase_10_result/LungVision_Phase10A_Package/).
  * **Training Policy**: 8 epochs on NVIDIA Tesla T4 (`AdamW`, $\text{lr}=1\times 10^{-5}$, cosine annealing, effective batch size `16`, masked weighted BCE with CheXpert uncertainty `U-Ignore` masking, $224\times 224$ direct bilinear resize, ImageNet normalization).
  * **Epoch 8 Pooled Validation Metrics** (from [`phase10A_history.json`](models/multiscale_densenet121/phase10A_history.json)):
    * **Pooled Macro AUROC**: **`0.9522`** (`0.952183`) | **Macro AUPRC**: **`0.8290`** (`0.829040`)
    * **Per-Class AUROC / AUPRC**: Cardiomegaly `0.9870 / 0.9565`, Edema `0.9704 / 0.9334`, Consolidation `0.9385 / 0.8094`, Pneumonia `0.9689 / 0.7775`, Atelectasis `0.9599 / 0.9382`, Pneumothorax `0.8883 / 0.5592`.
  * **Documentation**: [PHASE10A_MODEL_INTEGRATION_REPORT.md](docs/PHASE10A_MODEL_INTEGRATION_REPORT.md).

* **Phase 10D Centralized Threshold Governance & Non-Averaging Comparison**:
  * **13 Segregated Threshold Profiles** ([`models/threshold_profiles.json`](models/threshold_profiles.json), managed by [`threshold_manager.py`](backend/app/inference/threshold_manager.py)): Separates `unknown` arbitrary uploads (`UNVALIDATED_THRESHOLD_REFERENCE`, suppressing diagnostic positive claims), `nih_chestxray14` profiles, `stanford_chexpert` profiles, and `balanced_clinical_screening` profiles (`phase7_nih_balanced_clinical`, `phase10a_pooled_balanced_clinical`, `densenet121_nih_balanced_clinical`).
  * **Strict Non-Averaging Comparison (`POST /api/v1/xray/compare` & `/api/v1/predictions/compare`)**: Evaluates Phase 7 baseline and Phase 10A fine-tuned weights independently on identical inputs and reports $\Delta P = P_{10A} - P_7$ without blending logits or probabilities ([PHASE10D_PRESENTATION_READINESS_REPORT.md](docs/PHASE10D_PRESENTATION_READINESS_REPORT.md)).

* **Legacy & Binary Screening Models**:
  * **DenseNet121 NIH Frozen Baseline (`densenet121_nih_6disease`)**: 6,959,750 registered parameters, NIH Macro Val AUROC `0.8206`, frozen Youden operating points.
  * **ResNet18 Binary Screeners (`original_resnet18` & `blur_augmented_resnet18`)**: 11,177,025 registered parameters each; IN-CXR $\to$ VinDr-CXR Normal vs. Abnormal classification calibrated at 90% sensitivity ($\tau_{\text{orig}} = 0.176463$, $\tau_{\text{blur}} = 0.187923$).

* **Unified 5-Model Orchestration, Consensus Matrix & Explainability (`LungVision 3.1.2`)**:
  * **Multi-Model Orchestrator (`POST /api/v1/xray/orchestrate`)**: Runs all 5 models concurrently with fault isolation (`ConsensusEngine` synthesizes agreement across the 6 multi-label diseases while tracking the full 14-disease NIH ChestX-ray14 taxonomy transparently as unsupported where models lack heads, and keeping ResNet18 signals separate from disease voting).
  * **Honest 3-State Determination**: Outputs `abnormal`, `no_abnormal_pattern`, or `inconclusive` (failing safe on quality-gate rejections rather than defaulting to normal).
  * **Pre-Inference Quality Audit Gate (`quality_checker.py`)**: Enforces bitstream decodability, $\ge 128\times 128$ resolution, aspect ratio bounds, contrast/uniformity checks, and Laplacian blur checks.
  * **Model-Specific Grad-CAM (`POST /api/v1/xray/gradcam`)**: Computes saliency strictly from the requested architecture's own weights (`Phase 7`, `Phase 10A`, or `DenseNet121`).
  * **Dual-Mode Clinical & Patient UX**: Progressive disclosure hierarchy (`ScreeningResultHeader` $\to$ `DetectedFindingsSection` $\to$ `AdvancedModelAnalysis`), centralized medically reviewed explanation catalog (`GET /api/v1/xray/explanations`), plain-language Patient View answering 6 core questions, `MedicalGlossaryModal`, `DiseaseExplainabilityModal`, and dedicated `@media print` `PrintableScreeningReport` ([modernization312 final-acceptance.md](reports/lungvision3/modernization312/final-acceptance.md)).

---

### B. Hybrid Clinical AI, DICOM Pipeline & Workstation Security Governance

* **Parallel Dual-Branch Orchestration (`HybridOrchestratorService`)**: Executes local ML orchestration alongside an optional secondary clinical AI branch via `asyncio.gather` with idempotency keys (`Idempotency-Key`), background task cancellation, and `HybridEvidenceEngine` deterministic comparison across **10 outcomes** (`AGREEMENT`, `AGREEMENT_NEGATIVE`, `DISAGREEMENT_ML_POSITIVE`, `DISAGREEMENT_AI_POSITIVE`, `ML_POSITIVE_AI_UNCERTAIN`, `ML_NEGATIVE_AI_UNCERTAIN`, `SECONDARY_AI_UNAVAILABLE_FOR_FINDING`, `ML_EVIDENCE_INCOMPLETE`, `BOTH_UNAVAILABLE`, `UNMAPPED_FINDING`), while isolating unsupported findings into `external_observations`.
* **Fail-Closed Provider Governance (`backend/services/clinical_ai/`)**: Secondary AI defaults to **`DISABLED`** (`CLINICAL_AI_ENABLED=false`, `CLINICAL_AI_APPROVED=false`). General consumer LLMs (`gemini*`, `openai-gpt4o`, etc.) are blocked by `ProviderPolicyViolationError`; `mock_sandbox` is isolated to authorized non-clinical tests; enterprise REST providers require HTTPS TLS, bearer credentials, and retry/timeout handling.
* **Authentication, RBAC & Encrypted Audit Store**: Signed HS256 bearer sessions (`POST /api/v1/auth/session`) enforcing `patient`, `clinician`, `researcher`, and `admin` permissions; keyed HMAC-SHA256 patient ID minimization; EXIF metadata stripping prior to any external dispatch; and `Fernet`-encrypted SQLite audit persistence (`hybrid_audit.db`) with `audit_access_log`, retention expiration, and record deletion. See [HYBRID_AI_ARCHITECTURE.md](docs/architecture/HYBRID_AI_ARCHITECTURE.md) and [HYBRID_AI_SECURITY_AND_PRIVACY.md](docs/security/HYBRID_AI_SECURITY_AND_PRIVACY.md).
* **Clinical DICOM Decoding Module (`dicom_processor.py`, optional `pydicom`)**: Handles 8/12/16-bit and signed `int16` DICOM pixels, pixel-padding tags `(0028,0120)`/`(0028,0121)`, Modality LUT `(0028,3000)` / Rescale Slope-Intercept, VOI LUT `(0028,3010)`, multi-window Center/Width with percentile fallback, `MONOCHROME1` radiological inversion, and `NaN`/`Inf`/zero-contrast sanitization.

---

### C. Dual-View 3D Lung Reconstruction & Authoritative Viewer Parity

* **Authoritative Reference Geometry & Complete Viewer Parity**:
  * Synchronized directly from [`lungvision-interactive-viewer (4).ipynb`](notebook/lungvision-interactive-viewer%20%284%29.ipynb) and [`Viewer Result/`](Viewer%20Result/):
    * **Combined Mesh**: **14,302 vertices**, **28,688 triangular faces** ([`lungvision_both_lungs.obj`](Viewer%20Result/lungvision_both_lungs.obj)).
    * **Left Lung**: **7,171 vertices**, **14,374 triangular faces** ([`lungvision_left_lung.obj`](Viewer%20Result/lungvision_left_lung.obj)), surface area $151,666.90\,\text{mm}^2$.
    * **Right Lung**: **7,131 vertices**, **14,314 triangular faces** ([`lungvision_right_lung.obj`](Viewer%20Result/lungvision_right_lung.obj)), surface area $151,745.22\,\text{mm}^2$.
    * **Certified Volumetry**: Left $2,480.8\,\text{mL}$, Right $2,543.0\,\text{mL}$, Total **$5,023.78\,\text{mL}$** ($0.31\%$ discrepancy vs. voxel ground truth $5,039.2\,\text{mL}$).
  * Synchronized Three.js physical shading: Left Lung in **Royal Blue** (`#4169E1`) and Right Lung in **Vibrant Orange** (`#FFA500`). See [NOTEBOOK_APPLICATION_3D_PARITY.md](docs/NOTEBOOK_APPLICATION_3D_PARITY.md).
* **Statistical Shape Model (PDM) & Neural Bi-Planar Predictors**:
  * Canonical watertight mesh (**6,737 vertices**, **13,478 faces**, 16 anatomical landmarks) with **20 PCA modes** explaining **100.00% of cohort variance** (`ssm_lung_pca_v1.json` & `ssm_lung_pca_v2.json`) calibrated across 430 LUNA16/LIDC-IDRI patients (301 Train / 64 Val / 65 Test):
    $$\mathbf{v}(\mathbf{b}) = \bar{\mathbf{v}} + \sum_{m=1}^{M} b_m \sqrt{\lambda_m}\,\mathbf{p}_m$$
  * Supports both L-BFGS-B projection fitting (`/api/v1/reconstruction/ssm/fit`) and neural bi-planar cross-attention shape prediction (`PatientReconstructionService`, `/api/v1/reconstruction/3d/patient-specific`) backed by `dual_view_shape_predictor_best.pth` and `dual_view_shape_predictor_v2_best.pth`.
  * Computes Divergence Theorem organ volumetry ($V = \frac{1}{6}|\sum_f \mathbf{v}_i \cdot (\mathbf{v}_j \times \mathbf{v}_k)|$), Kendall-Gal closed-form per-vertex uncertainty, and 2D-to-3D projected Grad-CAM heatmaps inside the Chest X-Ray Studio's `3D` tab.

---

### D. Volumetric 3D CT Workstation, Deterministic Segmentation & DRR Studio

* **Multi-Planar Reconstruction (MPR) & LUNA16 Registry**:
  * Synchronized **Axial**, **Coronal**, and **Sagittal** slicing with clinical HU window presets (*Lung* `-600/1500`, *Mediastinum* `50/350`, *Bone* `400/1800`, *Abdomen* `40/400`), cine playback, zoom/invert, and 12 LUNA16 nodules mapped via continuous LPS physical-to-voxel coordinate transforms (`CoordinateTransformService`).
* **Deterministic SimpleITK/SciPy Segmentation & Subvolume Governance (`LungVision 3.0`)**:
  * **Traditional Image Processing (Not DL)**: Bilateral lung masks are computed deterministically via SimpleITK HU thresholding (`-1024` to `-380 HU`), connected-component analysis, border-rim and scanner-couch air rejection, direction-aware sagittal midline partitioning (`Left` label 3 / `Right` label 4), and morphological hole-filling/closing ([ROOT_CAUSE_AUDIT.md](reports/lungvision3/post_release_audit/ROOT_CAUSE_AUDIT.md)).
  * **Watertight Marching Cubes & Reference Organ Fallbacks**: 1-voxel zero boundary padding produces watertight 2-manifolds ($\chi = 2$) verified by Trimesh. On LUNA16 80 mm subvolumes lacking cardiac or lower airway contours, `ct_service.py` registers watertight anatomical reference meshes (4,329-vertex Heart, 1,256-vertex Airways) labeled `Heart (Ref)` / `Airways (Ref)` and displays neutral `N/A (Outside Subvolume)` audit badges rather than false failures ([LUNGVISION_AI_3_FINAL_RELEASE.md](reports/lungvision3/LUNGVISION_AI_3_FINAL_RELEASE.md)).
* **Calibrated Beer-Lambert DRR Studio & 3D Grad-CAM Bridge**:
  * Forward-projects CT volumes onto virtual PA/LL radiographic detectors ($\text{SDD}=1800\,\text{mm}$, $\text{SOD}=1450\,\text{mm}$, magnification $1.241\times$) with configurable rotation, tilt, slab thickness/center, Poisson photon noise, silhouette overlays, and 3 virtual pathology simulations (`focal_consolidation`, `pleural_effusion`, `pneumothorax_apex`).
  * Provides **6-zone parenchymal HU profiling** (`GET /api/v1/ct/{scan_id}/hu-profile`), **DRR AI ensemble screening with 3D-mappable Grad-CAM** (`POST /api/v1/ct/{scan_id}/drr/screen`), **paired 2D/3D ML training bundle export** (`POST /api/v1/ct/{scan_id}/training-sample`), and one-click export into the Dual-View 3D Lab.

---

### E. Independent Statistical Audits (Phases 8 & 9), Dataset Adapters & Semantic Documentation RAG

* **Phase 8 Independent Audit ([`research/phase8_independent_audit/`](research/phase8_independent_audit/))**: SHA-256 verification, zero-patient-leakage split verification (`73,023` train / `13,501` val / `25,596` test), 2,000-iteration patient-cluster bootstrap 95% CIs (Test Macro AUROC `[0.7694, 0.7952]`, $1.57\times$ wider than naive image bootstrap), 12 perturbation stability checks ($<6.3\%$ flip rate), and PA vs. AP domain gap (`-0.0582` Macro AUROC on AP).
* **Phase 9 Series (Phases 9.3–9.7.5) & External Dataset Adapters**: External calibration transfer (per-class temperature scaling vs. isotonic regression on CheXpert, ECE $0.1980 \to 0.1844$), DICOM bit-depth/VOI-LUT integrity, ICU portable AP vs. PA disparity, cross-model reconciliation ([phase9_5_final_report.md](reports/phase9_5/phase9_5_final_report.md), [PHASE_9_7_5_FINAL_REPORT.md](experiments/phase9_7_5/PHASE_9_7_5_FINAL_REPORT.md)), and standardized cohort adapters ([`dataset_adapters.py`](backend/app/services/dataset_adapters.py)) for NIH ChestX-ray14, CheXpert (`U-Ignore`/`U-Zero`/`U-Ones`), MIMIC-CXR, and PadChest.
* **Semantic Documentation Library & RAG (`DocumentationRAGService`)**: Indexes repository `.md` files across 17 standardized categories with TF-IDF/BM25-weighted section retrieval, clickable document citations, raw downloads, and optional Gemini augmentation with deterministic offline fallback (`/api/v1/documentation/*`).

---

## 4. Phase-by-Phase Evolution, Application Changes & New Models

LungVision AI evolved across numbered research, reconstruction, clinical modernization, and model-integration phases. Every phase below records what changed in the application alongside any new neural networks, statistical shape models, or reference geometry introduced:

| Phase / Release | Application & Pipeline Changes | New Models / Geometry Introduced | Authoritative Evidence |
| :--- | :--- | :--- | :--- |
| **Phase 0–1**<br>*(Foundations & 2D Triage)* | Built FastAPI + PyTorch REST API, React + Three.js workstation, magic-byte upload security, MPR orthogonal CT slicing, LUNA16 nodule coordinate alignment, and 6-dataset domain-shift audits (`IN-CXR`, `NIH`, `VinDr-CXR`). | • `original_resnet18` (`original_resnet18.pth`, 11.18M params, 90%-sens binary $\tau=0.1765$)<br>• `blur_augmented_resnet18` (`blur_augmented_resnet18.pth`, 11.18M params, $\tau=0.1879$)<br>• `densenet121_nih_6disease` (`densenet121_nih_best.pth`, 6.96M params, NIH Val Macro AUROC `0.8206`) | [`cse471.ipynb`](notebook/cse471.ipynb), [`lungvision-ai-disease-classification.ipynb`](notebook/lungvision-ai-disease-classification.ipynb) |
| **Phase 2A & 2B**<br>*(CT-DRR & Multi-Patient SSM)* | Validated Beer-Lambert CT-to-DRR ray casting and LPS physical-to-voxel math; added `/api/v1/reconstruction/ssm/*` (L-BFGS-B fitting, PCA deformation, OBJ export, Divergence volumetry, Kendall-Gal uncertainty) and Dual-View 3D UI; eliminated the `spacing_zyx` metadata shortcut. | • `ssm_lung_pca_v1` (`ssm_lung_pca_v1.json` + `canonical_lung_mesh.obj` — 20 PCA modes, 6,737 V / 13,478 F, 100% variance across 430 LUNA16 scans, ASSD `0.072 mm`) | [`PHASE_2B_RESEARCH_REPORT.md`](research/3d_reconstruction/ssm/PHASE_2B_RESEARCH_REPORT.md), [`cse471part4.ipynb`](notebook/cse471part4.ipynb) |
| **Phase 3 & 3C**<br>*(External Audit & CT Coordinate Integrity)* | Expanded NIH, CheXpert, and VinDr external benchmarks with temperature scaling, uncertainty calibration, and Research UI tabs. Phase 3C enforced continuous DICOM LPS coordinate transforms across MPR planes and organ isolation (`lungs`, `left_lung`, `right_lung`, `heart`, `airways`). | *None* *(DenseNet121 & ResNet18 checkpoints frozen)* | [`PHASE_3_EXTERNAL_VALIDATION_REPORT.md`](research/evaluation/PHASE_3_EXTERNAL_VALIDATION_REPORT.md), [`PHASE3C_FINAL_RELEASE_AUDIT.md`](reports/phase3c/PHASE3C_FINAL_RELEASE_AUDIT.md) |
| **Phase 4 & 4B**<br>*(Multi-Scale FPN Prototyping)* | Added FPN multi-scale backbone definitions (`multiscale_densenet.py`), resolution ablations ($224\times 224$ vs. $512\times 512$), and Phase 4 research comparison UI panels. | • `MultiScaleDenseNet121-FPN` prototype (`multiscale_densenet121_experimental.pth`, 7.14M params, $224\times 224$ FPN + GAP/GMP + SE + Focal) | [`PHASE_4_MODEL_IMPROVEMENT_REPORT.md`](research/evaluation/PHASE_4_MODEL_IMPROVEMENT_REPORT.md) |
| **Phase 5, 5B, 5C & 5D**<br>*(Neural Dual-View 3D Reconstruction)* | Added `PatientReconstructionService` & `/api/v1/reconstruction/3d/patient-specific`, bilateral separation, Taubin non-shrinking smoothing, oracle upper-bound audits, and 65-patient held-out evaluation (dual-view ASSD `4.705 mm` vs. `5.08 mm` frontal-only). | • `ssm_lung_pca_v2` (`ssm_lung_pca_v2.json`)<br>• `dual_view_shape_predictor_v1` (`dual_view_shape_predictor_best.pth`, 1.48M params, $224\times 224$)<br>• `dual_view_shape_predictor_v2` (`dual_view_shape_predictor_v2_best.pth`, 2.05M params, $512\times 512$ heteroscedastic ResMLP) | [`PHASE_5_RECONSTRUCTION_REPORT.md`](research/3d_reconstruction/PHASE_5_RECONSTRUCTION_REPORT.md), [`PHASE_5B_RECONSTRUCTION_IMPROVEMENT_REPORT.md`](research/3d_reconstruction/PHASE_5B_RECONSTRUCTION_IMPROVEMENT_REPORT.md) |
| **Phase 6, 6B, 6C & 6D**<br>*(Failure Forensics & 512×512 FPN)* | Audited 6 clinical failure modes (CTR aspect squashing, GAP dilution, 224 px pleural-line loss, class imbalance), designed letterboxing + 3-tier operating points, and executed reproducible multi-epoch $512\times 512$ training. | • `multiscale_densenet121_fpn_512` (`multiscale_densenet121_fpn_512_v1.pth`, 7.14M params, $512\times 512$ letterbox FPN + SE + Focal) | [`PHASE_6_FORENSIC_PREDICTION_FAILURE_REPORT.md`](reports/phase6/PHASE_6_FORENSIC_PREDICTION_FAILURE_REPORT.md), [`PHASE_6D_REPRODUCIBLE_TRAINING_REPORT.md`](reports/phase6d/PHASE_6D_REPRODUCIBLE_TRAINING_REPORT.md) |
| **Phase 7**<br>*(SOTA MultiScale Integration)* | Integrated `PredictionEngine`, pre-inference `QualityChecker`, $56\times 56$ `Grad-CAM`, uncertainty/abstention tiers, Operating Points A/B/C, `/api/v1/predictions`, `/api/v1/model/health`, and `/api/v1/model/info`; promoted MultiScaleDenseNet121 as default 2D engine. | • `lungvision_phase7_msd121_224_direct` (`msd121_224_weighted_bce_direct.pth`, **8,071,942 params**, SHA-256 `7dc735ee...`, NIH Val Macro AUROC **`0.819726`**) | [`PHASE7_MODEL_INTEGRATION.md`](docs/PHASE7_MODEL_INTEGRATION.md), [`lungvision-ai-phase-7-recovery-run-part2.ipynb`](notebook/lungvision-ai-phase-7-recovery-run-part2.ipynb) |
| **Phase 8 & 8.1–8.4**<br>*(Independent Audit & 14,302-V Parity)* | Conducted zero-leakage split & 2,000-sample patient-cluster bootstrap audits, 12 perturbation stability checks, PA/AP gap analysis, adversarial topology checks, and synced Live/CT 3D meshes (`GET /api/v1/reconstruction/3d/canonical-baseline`, `/api/v1/ct/reference/*`). | • `authoritative_reference_mesh` (`Viewer Result/lungvision_both_lungs.obj` — 14,302 V / 28,688 F bilateral reference template, certified volume $5,023.78\,\text{mL}$) | [`PHASE8_EXECUTIVE_SUMMARY.md`](research/phase8_independent_audit/reports/PHASE8_EXECUTIVE_SUMMARY.md), [`NOTEBOOK_APPLICATION_3D_PARITY.md`](docs/NOTEBOOK_APPLICATION_3D_PARITY.md) |
| **Phase 9 & 9.3–9.7.5**<br>*(Calibration, DICOM & Explicit Routing)* | Added `Phase9ExperimentRunner`, external dataset adapters (`NIH`, `CheXpert`, `MIMIC-CXR`, `PadChest`), clinical DICOM decoding (`dicom_processor.py` with Modality/VOI LUT & `MONOCHROME1` fix), fail-closed explicit routing in `model_registry.py`, and metric reconciliation. | *None* *(All existing checkpoints kept byte-identical)* | [`phase9_5_final_report.md`](reports/phase9_5/phase9_5_final_report.md), [`PHASE_9_7_5_FINAL_REPORT.md`](experiments/phase9_7_5/PHASE_9_7_5_FINAL_REPORT.md) |
| **Phase 10A & 10D**<br>*(Multi-Dataset Fine-Tuning & Threshold Governance)* | Added zero-downtime Phase 10A integration (`ce7ffca`), then in Phase 10D (`3469d4a`) anchored Phase 7 as default baseline, created centralized [`models/threshold_profiles.json`](models/threshold_profiles.json) + `ThresholdManager` (`UNVALIDATED_THRESHOLD_REFERENCE` guard on arbitrary uploads), and added non-averaging `POST /api/v1/xray/compare`. | • `lungvision_phase10a_msd121_224_direct` (`phase10A_best.pth`, **8,071,942 params**, SHA-256 `cbea088f...`, fine-tuned on **NIH + CheXpert** in [Phase 10 Kaggle](https://www.kaggle.com/code/babulkumar07/lungvision-nih-chestxray14-phase10), pooled Val Macro AUROC **`0.9522`**) | [`PHASE10A_MODEL_INTEGRATION_REPORT.md`](docs/PHASE10A_MODEL_INTEGRATION_REPORT.md), [`PHASE10D_PRESENTATION_READINESS_REPORT.md`](docs/PHASE10D_PRESENTATION_READINESS_REPORT.md) |
| **LungVision 3.0–3.1.2**<br>*(Unified Consensus, CT Fixes, RAG & UX)* | **v3.0**: Added `ModelOrchestrator` (`POST /api/v1/xray/orchestrate`), `ConsensusEngine`, `DocumentationRAGService`, SimpleITK couch-air filter, point-cloud dot fix, and reference `Heart (Ref)` / `Airways (Ref)` fallbacks.<br>**v3.1 / 3.1.1**: Luminous Ice Silver/Aubergine/Marigold theme, `Ctrl+K` & `Alt+1..6`, Zero Eager State empty/demo/restore banners.<br>**v3.1.2**: Capability-filtered disease votes, 3-state screening (`abnormal`, `no_abnormal_pattern`, `inconclusive`), progressive disclosure UX, `/xray/gradcam`, `/xray/explanations`, printable reports. | *None* *(Orchestrates all 5 locked checkpoints simultaneously)* | [`LUNGVISION_AI_3_FINAL_RELEASE.md`](reports/lungvision3/LUNGVISION_AI_3_FINAL_RELEASE.md), [`modernization311`](reports/lungvision3/modernization311/final-acceptance.md), [`modernization312`](reports/lungvision3/modernization312/final-acceptance.md) |
| **Hybrid AI & Unified Studio**<br>*(Security, Calibration & CT-DRR Bridge)* | Added `HybridOrchestratorService` + `HybridEvidenceEngine` (10 comparison outcomes, fail-closed `DISABLED` secondary AI, `/auth` JWT/RBAC, `/hybrid` endpoints, Fernet `hybrid_audit.db`, EXIF/PHI guards); added `balanced_clinical_screening` profiles (`v10.5.0`); unified 2D + 3D SSM in `XrayPage.tsx`; and added **CT-DRR AI Screening + 3D Grad-CAM**, **6-Zone HU Profile**, virtual pathologies, and **Paired 2D/3D Training Sample Export**. | *None* *(Reuses locked checkpoints with updated calibration profiles & unified endpoints)* | [`HYBRID_AI_ARCHITECTURE.md`](docs/architecture/HYBRID_AI_ARCHITECTURE.md), [`HYBRID_AI_TEST_REPORT.md`](docs/testing/HYBRID_AI_TEST_REPORT.md) |

---

## 5. Verified Model Inventory & Artifact Ledger

All checkpoints below were verified on disk (paths, byte sizes, and SHA-256 digests):

| Model ID / Asset | Canonical Disk Path | Architecture | Registered Params | File Size (Bytes) | SHA-256 Digest | Role & Verified Metrics |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| `lungvision_phase7_msd121_224_direct` | `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth` | MultiScaleDenseNet121 | 8,071,942 | 32,904,058 | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` | **Primary Default Baseline**<br>NIH Val Macro AUROC: **`0.8197`**<br>NIH Test: `0.7824` · CheXpert: `0.6972` |
| `lungvision_phase10a_msd121_224_direct` | `models/multiscale_densenet121/phase10A_best.pth` | MultiScaleDenseNet121 | 8,071,942 | 76,225,634 | `cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e` | **Fine-Tuned Comparison Candidate**<br>Pooled NIH + CheXpert Val AUROC: **`0.9522`**<br>Macro AUPRC: **`0.8290`** |
| `densenet121_nih_6disease` | `models/densenet121/densenet121_nih_best.pth` | DenseNet121 | 6,959,750 | 84,457,897 | `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af` | **Frozen NIH Reference Baseline**<br>NIH Val Macro AUROC: **`0.8206`** |
| `original_resnet18` | `models/resnet18/original_resnet18.pth` | ResNet18 | 11,177,025 | 134,260,367 | `a293bd9e441b2713e62b7de208611bf7cc97676ea1291ce2818ff3a497528b2f` | **Binary Screener (Normal/Abnormal)**<br>Val AUC: `0.9332` · Test AUC: `0.9348`<br>$\tau = 0.176463$ (90% Sensitivity) |
| `blur_augmented_resnet18` | `models/resnet18/blur_augmented_resnet18.pth` | ResNet18 | 11,177,025 | 134,263,007 | `7d8634454d1ac0dfa2c2dbc8d0b08155512fb52b65c9db5a9171a5b59c7d3f24` | **Blur-Robust Binary Screener**<br>Val AUC: `0.9380` · Test AUC: `0.9411`<br>$\tau = 0.187923$ (90% Sensitivity) |
| `multiscale_densenet121_fpn_512` | `models/multiscale_densenet121/multiscale_densenet121_fpn_512_v1.pth` | DenseNet121 + FPN ($512\times 512$) | 7,144,790 | 40,621,267 | `f64728d2742752085cd105d34af00795f53586b71abdf4a67acfa63c8d7b7d2c` | **Phase 6D Research Checkpoint** ($512\times 512$ letterbox FPN) |
| `multiscale_densenet121_experimental` | `models/multiscale_densenet121/multiscale_densenet121_experimental.pth` | DenseNet121 + FPN ($224\times 224$) | 7,144,790 | 40,620,713 | `c5884ee4ff2dee85c7b46af6cda496ad0664d92c6e0f468e22a8b12addc30ec4` | **Research Experimental** (1-epoch Focal baseline) |
| `dual_view_shape_predictor_v2` | `models/ssm_reconstruction/dual_view_shape_predictor_v2_best.pth` | Dual-Branch ResMLP/ConvNet ($512\times 512$) | 2,048,452 | 8,191,089 | `dd592d21d3d9f68587a88184b1f9275089fc037dbafff5e9e6c5a0114b5be413` | **Dual-View 3D Predictor (v2)**<br>Bi-planar PA + LL shape regression |
| `dual_view_shape_predictor_v1` | `models/ssm_reconstruction/dual_view_shape_predictor_best.pth` | Dual-Branch MLP/ConvNet ($224\times 224$) | 1,480,240 | 5,930,789 | `44a7ea7f2471131a130288ca95911e7204aaa31e79b264ee06f80423ff92740b` | **Dual-View 3D Predictor (v1)**<br>Legacy baseline predictor |
| `ssm_lung_pca_v1` / `v2` | `data/3d_reconstruction/ssm_lung_pca_v1.json` & `v2.json` | Point Distribution Model | 20 Modes (6,737 V) | 4,453,201 (`v1`) | `92714969943dbdaf081c7b11b90a7b85e0023649fbf9594cfb1ce8e783746df3` (`v1`) | **100% Explained Variance** (430 LUNA16 scans; ASSD `0.072 mm`) |
| `authoritative_reference_mesh` | `Viewer Result/lungvision_both_lungs.obj` | Wavefront OBJ Dual-Mesh | 14,302 V / 28,688 F | 919,421 | `7e71ba93be3309e065af0bb27cc8cb4832dcea9a5a933d7eb4d05ba73deafc60` | **Certified Volume: $5,023.78\,\text{mL}$** (0.31% discrepancy) |

---

## 6. Cloud-Scale Model Training & Kaggle Research Run Catalog

Large-scale dataset training across **NIH ChestX-ray14 (112,120 images)**, **Stanford CheXpert**, **VinDr-CXR**, and **LUNA16** was executed on Kaggle GPU instances (NVIDIA Tesla T4) and version-controlled locally under `notebook/`:

| # | Research Run / Topic | Kaggle Notebook URL | Local Version-Controlled Notebook | Key Scientific Deliverable |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **CSE471 Part 1**<br>Multi-Dataset Audit & ResNet18 | [Kaggle Run 1](https://www.kaggle.com/code/babulkumar07/cse471) | [`notebook/cse471.ipynb`](notebook/cse471.ipynb) | 6-dataset audit, ResNet18 baseline training, Grad-CAM & occlusion interpretability, blur sensitivity, 90%-sens threshold ($\tau = 0.1765$). |
| **2** | **CSE471 Part 2**<br>NIH External Validation & Domain Shift | [Kaggle Run 2](https://www.kaggle.com/code/babulkumar07/cse471part2) | [`notebook/cse471part2.ipynb`](notebook/cse471part2.ipynb) | IN-CXR vs. NIH domain shift audit, preprocessing sensitivity, and NIH label evaluation. |
| **3** | **CSE471 Part 3**<br>Multi-Source IN-CXR + VinDr Audit | [Kaggle Run 3](https://www.kaggle.com/code/babulkumar07/cse471part3) | [`notebook/cse471part3.ipynb`](notebook/cse471part3.ipynb) | 27,600-image manifest unification, duplicate quarantine, pixel/padding audits, multi-source ResNet18 training. |
| **4** | **CSE471 Part 4**<br>3D CT Geometry & LUNA16 Mapping | [Kaggle Run 4](https://www.kaggle.com/code/babulkumar07/cse471part4) | [`notebook/cse471part4.ipynb`](notebook/cse471part4.ipynb) | 3D CT input audits, LUNA16 MHD inspection, world-to-voxel coordinate mapping, and sub-millimeter nodule projection. |
| **5** | **NIH DenseNet121 Training**<br>Multi-Label Production Baseline | [Kaggle Run 5](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification) | [`notebook/lungvision-ai-disease-classification.ipynb`](notebook/lungvision-ai-disease-classification.ipynb) | 14-cell NIH ChestX-ray14 multi-label training pipeline with class-imbalance weighting and frozen `densenet121_nih_best.pth`. |
| **6** | **NIH DenseNet121 Audit**<br>CheXpert & Threshold Calibration | [Kaggle Run 6](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification-part2) | [`notebook/lungvision-ai-disease-classification-part2.ipynb`](notebook/lungvision-ai-disease-classification-part2.ipynb) | 34-cell audit: held-out NIH test eval, validation thresholds, CheXpert zero-shot transfer, 2,000-sample bootstrap CIs, AP/PA disparity. |
| **7** | **Phase 7 Experiments Grid**<br>8-Configuration Exploration Grid | [Kaggle Run 7](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification512x512) | [`notebook/lungvision-ai-disease-classification512x512.ipynb`](notebook/lungvision-ai-disease-classification512x512.ipynb) | 8-config ablation matrix: $224\times 224$ vs. $512\times 512$, weighted BCE vs. focal loss, direct resize vs. letterbox. |
| **8** | **Phase 7 Part 2**<br>Numerical Stability & Recovery | [Kaggle Run 8](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification512x512-part2) | [`notebook/lungvision-ai-disease-classification512x512-part2.ipynb`](notebook/lungvision-ai-disease-classification512x512-part2.ipynb) | 42-cell continuation notebook with non-finite diagnostics, FP32 validation, and atomic resume checkpoints. |
| **9** | **Phase 7 Complete Recovery Run**<br>512×512 FP32 Architecture | [Kaggle Run 9](https://www.kaggle.com/code/babulkumar07/lungvision-ai-phase-7-complete-recovery-run) | [`notebook/notebook24632be2a1.ipynb`](notebook/notebook24632be2a1.ipynb) | 44-cell continuation of `msd121_512_weighted_bce_direct` from recovery checkpoint with full artifact preservation. |
| **10** | **Phase 7 Recovery Run Part 2**<br>Validation-Only Final Evaluation | [Kaggle Run 10](https://www.kaggle.com/code/babulkumar07/lungvision-ai-phase-7-recovery-run-part2) | [`notebook/lungvision-ai-phase-7-recovery-run-part2.ipynb`](notebook/lungvision-ai-phase-7-recovery-run-part2.ipynb) | 52-cell validation-only evaluation: manifest leakage verification, tensor audits, model ranking, and calibration diagnostics (outputs in [`phase7 result/`](phase7%20result/)). |
| **11** | **Phase 10 Multi-Dataset Fine-Tuning**<br>NIH + CheXpert (Phase 10.1–10.5 & 10A) | **[Kaggle Run 11 (Phase 10)](https://www.kaggle.com/code/babulkumar07/lungvision-nih-chestxray14-phase10)** | [`notebook/lungvision-nih-chestxray14-phase10.ipynb`](notebook/lungvision-nih-chestxray14-phase10.ipynb) | Multi-dataset audit (NIH, CheXpert, MIMIC inspection), patient-level split verification, CheXpert `U-Ignore` masked weighted BCE fine-tuning from Phase 7 weights (`phase10A_best.pth`, Macro Val AUROC `0.9522`), and SHA-256 package export in [`phase_10_result/`](phase_10_result/). |
| **12** | **3D Interactive Viewer**<br>High-Detail Reconstruction Parity | *(Local Notebook)* | [`notebook/lungvision-interactive-viewer (4).ipynb`](notebook/lungvision-interactive-viewer%20%284%29.ipynb) & [`lungvision-interactive-viewer.ipynb`](notebook/lungvision-interactive-viewer.ipynb) | 14,302-vertex dual-mesh reconstruction, Trimesh topology audit, certified volumetry ($5,023.78\,\text{mL}$), and standalone WebGL exports in [`Viewer Result/`](Viewer%20Result/). |

---

## 7. REST API Reference

Interactive OpenAPI documentation is available at `/docs` (Swagger UI) and `/redoc`. All endpoints below are mounted under `/api/v1`:

### Authentication & Health
* `GET /api/v1/health` & `GET /api/v1/ready` — Liveness and model-readiness probes.
* `POST /api/v1/auth/session` — Issues signed HMAC-SHA256 bearer token (`patient`, `clinician`, `researcher`, `admin`).
* `GET /api/v1/auth/me` — Inspects current authenticated caller claims.

### 2D Chest X-Ray Screening, Comparison & Orchestration
* `POST /api/v1/xray/predict` — Multi-label 6-disease inference (`lungvision_phase7_msd121_224_direct` default, `lungvision_phase10a_msd121_224_direct`, or `densenet121_nih_6disease`) with `image_source`, `operating_point`, and `generate_cam`.
* `POST /api/v1/xray/compare` — Side-by-side independent Phase 7 vs. Phase 10A comparison ($\Delta P$ without averaging).
* `POST /api/v1/xray/predict-binary` — Binary Normal/Abnormal screening (`original_resnet18` or `blur_augmented_resnet18`).
* `POST /api/v1/xray/orchestrate` — Isolated 5-model orchestration + 14-disease Consensus Matrix + `hybrid_evidence` + EXIF provenance.
* `POST /api/v1/xray/gradcam` — Model-specific Grad-CAM heatmap generation strictly from the requested architecture's weights.
* `GET /api/v1/xray/explanations` — Centralized medically reviewed explanation catalog for the 6 supported pathologies.
* `POST /api/v1/predictions`, `POST /api/v1/predictions/compare`, `GET /api/v1/model/health`, `GET /api/v1/model/info` — MultiScaleDenseNet121 clinical prediction engine & health endpoints.

### Hybrid Clinical AI & Encrypted Audit Storage
* `GET /api/v1/hybrid/providers` — Lists sanitized clinical AI provider capabilities and disabled/enabled policy posture.
* `POST /api/v1/hybrid/examinations` — Authenticated asynchronous ML + secondary AI orchestration (`Idempotency-Key` and `run_in_background=true` supported).
* `GET /api/v1/hybrid/examinations/{examination_id}` — Retrieves decrypted examination synthesis and access audit trail (owner or clinical staff).
* `POST /api/v1/hybrid/examinations/{examination_id}/review` — Records clinician/researcher review sign-off (`REVIEW_COMPLETED`).
* `POST /api/v1/hybrid/examinations/{examination_id}/cancel` — Cancels an in-flight background examination.
* `DELETE /api/v1/hybrid/examinations/{examination_id}` — Deletes an encrypted examination record.

### 3D SSM & Dual-View Lung Reconstruction
* `GET /api/v1/reconstruction/ssm/model-info` — SSM PCA eigenvalues, explained variance, 6,737 vertices, and 16 landmarks.
* `POST /api/v1/reconstruction/ssm/fit` — L-BFGS-B optimization fitting 3D lung surfaces to PA/LL radiographic projections.
* `POST /api/v1/reconstruction/ssm/deform` — Interactive PCA mode deformation, bilateral partitioning, and Divergence Theorem volumetry.
* `GET /api/v1/reconstruction/ssm/template-mesh` & `POST /api/v1/reconstruction/ssm/export-obj` — Wavefront OBJ streaming.
* `POST /api/v1/reconstruction/3d/patient-specific` — Neural bi-planar 3D reconstruction (`DualViewCrossAttentionShapePredictor`) with uncertainty and metrics.
* `GET /api/v1/reconstruction/3d/canonical-baseline` — Returns the undeformed 14,302-vertex CT reference baseline mesh.

### Volumetric 3D CT, Segmentation, DRR Studio & Reference Parity
* `POST /api/v1/ct/upload` — Ingests `.zip` archives containing CT volumes (`.mhd/.raw`, `.nii`, `.dcm`) up to 150 MB.
* `GET /api/v1/ct/{scan_id}`, `/metadata`, `/slice`, `/annotations`, `/segmentation`, `/measurements`, `/hu-profile` — Scan inspection, orthogonal MPR slicing, LUNA16 nodules, segmentation metadata, organ volumetry, and 6-zone parenchymal HU density profiles.
* `GET /api/v1/ct/{scan_id}/mesh` & `/mesh/quality` — Watertight Marching Cubes Wavefront OBJ (`lungs`, `left_lung`, `right_lung`, `heart`, `airways`, `all_organs`) and Trimesh topology audit.
* `GET /api/v1/ct/{scan_id}/drr` — Beer-Lambert forward radiographic ray projection (`frontal`/`lateral`, `sdd_mm`, `sod_mm`, rotation/tilt, slab thickness, Poisson noise).
* `POST /api/v1/ct/{scan_id}/drr/screen` — Synthesizes CT-DRR, runs multi-model AI inference + Grad-CAM, and projects 3D heatmaps + regional HU stats.
* `POST /api/v1/ct/{scan_id}/training-sample` — Generates paired 2D/3D ML training bundles (rotated PA/LL DRRs, masks, projected nodules, volumetry).
* `GET /api/v1/ct/{scan_id}/interactive-viewer` — Serves standalone Three.js interactive workstation HTML.
* `GET /api/v1/ct/reference/mesh`, `/reference/model-data`, `/reference/metrics` — Authoritative 14,302-vertex reference mesh, model data, and parity audits.

### Models, Research Benchmarks & Documentation RAG
* `GET /api/v1/models` & `GET /api/v1/models/{model_id}` — Registered neural and shape model catalog.
* `GET /api/v1/research/metrics` — Audited evaluation metrics across NIH, CheXpert, and VinDr cohorts.
* `GET /api/v1/documentation`, `/documentation/document`, `/documentation/raw`, `POST /api/v1/documentation/ask` — 17-category markdown documentation explorer and semantic RAG Q&A assistant.

---

## 8. Quickstart & Deployment Guide

### Option 1: Native Windows Launcher (Recommended for Local Dev)
```cmd
run_app.bat
```
* Automatically prioritizes Python 3.11 (`%LOCALAPPDATA%\Programs\Python\Python311\python.exe`, falling back to `python` in `PATH`) and installs `frontend/node_modules` if missing.
* Launches the FastAPI backend on `http://127.0.0.1:8000` and Vite dev server on `http://localhost:5173`.
* Dedicated launchers are also available: [`start_backend.bat`](start_backend.bat) and [`start_frontend.bat`](start_frontend.bat).

### Option 2: Docker Compose
```bash
docker compose up --build -d
docker compose ps
docker compose logs -f backend
```
* **Frontend Workstation**: `http://localhost:5173` (and port `80`)
* **Backend REST Gateway**: `http://localhost:8000` (Swagger UI at `http://localhost:8000/docs`)
* Stop with `docker compose down`.

### Option 3: Manual Setup
```bash
# 1. Backend (Python 3.11 recommended on Windows)
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt
cp backend/.env.example backend/.env  # Optional: configure secrets/CLINICAL_AI_* overrides
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# 2. Frontend (Node.js 18+)
cd frontend
npm install
npm run dev      # Dev server on http://localhost:5173
npm run build    # Strict tsc && vite production bundle
```

---

## 9. Automated Verification & Test Suite

Verification executed directly on this repository (November 30, 2026):

```powershell
# Backend Pytest (Python 3.11.9 — excluding 2 pydicom specs when pydicom is not installed)
python -m pytest backend/tests -q --tb=line --ignore=backend/tests/test_phase9_6_audit.py --ignore=backend/tests/test_phase9_6_1_audit.py

# Frontend Vitest Suite (21 test files)
npm --prefix frontend test -- --run

# Frontend TypeScript Type Check & Production Build
cd frontend && npx tsc --noEmit && npm run build
```

| Verification Pillar | Tool / Scope | Observed Result | Notes & Scope |
| :--- | :--- | :---: | :--- |
| **Backend Pytest Suite** | `pytest` on Python 3.11.9 (`50 / 52` test files) | **472 Passed** (`114.07s`) | `test_phase9_6_audit.py` (14 tests) & `test_phase9_6_1_audit.py` (11 tests) require `pydicom` (not in `backend/requirements.txt`). |
| **Frontend Vitest Suite** | `vitest 2.1.9` (`21 / 21` test files) | **68 / 68 Passed** (`16.50s`) | Full feature, consensus, hybrid AI, Phase 10A/10D, 3D CT/DRR, history, and component coverage. |
| **Frontend Type Safety** | `tsc --noEmit` (`typescript ~5.6.2`) | **0 Errors** | Clean strict TypeScript pass. |
| **Frontend Production Bundle** | `vite 6.4.6` (`tsc && vite build`) | **0 Errors** (`15.86s`) | `2,115` modules transformed with manual `three`, `recharts`, and `vendor` chunks. |

---

## 10. Repository Structure

```text
computer vision/
├── docker-compose.yml                 # Multi-container backend + Nginx frontend setup
├── .dockerignore                      # Docker build context filter
├── pytest.ini                         # Pytest discovery & deprecation filter settings
├── run_app.bat                        # Windows one-click full-stack launcher
├── start_backend.bat                  # Dedicated Windows backend launcher
├── start_frontend.bat                 # Dedicated Windows frontend launcher
├── README.md                          # Project manual & technical reference
├── CONTRIBUTING.md                    # Scientific & engineering contribution rules
├── LICENSE                            # MIT License
│
├── backend/                           # FastAPI Backend, ML Engines & 52 Test Suites
│   ├── Dockerfile                     # Python production container image
│   ├── requirements.txt               # Backend Python dependencies
│   ├── .env.example                   # Environment & Hybrid Clinical AI config template
│   ├── app/
│   │   ├── main.py                    # FastAPI app factory, CORS & model lifespan loader
│   │   ├── config.py                  # Pydantic settings & multi-path checkpoint resolution
│   │   ├── api/                       # /api/v1 routers (auth, ct, documentation, health, hybrid, models, predictions, reconstruction, research, xray)
│   │   ├── core/                      # JWT/RBAC auth, disease catalog, errors, logging, model registry, magic-byte security
│   │   ├── inference/                 # PredictionEngine, ThresholdManager, Grad-CAM, quality checker, calibration, DICOM & uncertainty
│   │   ├── models/                    # MultiScaleDenseNet121, DualViewShapePredictor, loss functions
│   │   ├── schemas/                   # Pydantic request/response contracts
│   │   ├── services/                  # ModelOrchestrator, ConsensusEngine, HybridOrchestrator, AuditStore, DocumentationRAG, dataset adapters, XRay & CT services
│   │   │   └── ct/                    # SimpleITK geometry, MPR slicing, Marching Cubes, volumetry, LUNA16 annotations, DRR, SSM, PatientReconstruction
│   │   └── training/                  # Phase 9 experiment runner
│   ├── services/                      # Decoupled Hybrid packages (clinical_ai/ providers & hybrid_evidence/ comparison rules)
│   ├── data/                          # Runtime uploads, ssm_lung_pca_v2.json, dual_view shape checkpoints
│   ├── lungvision_disease_classification/ # Legacy experimental 512 FPN checkpoint mirror
│   └── tests/                         # 52 Pytest suites covering ML, 3D CT/SSM, hybrid AI, security & parity
│
├── frontend/                          # React 18.3 + TypeScript 5.6 + Three.js r170 + Vite 6
│   ├── Dockerfile & nginx.conf        # Multi-stage Node 20 builder -> Nginx Alpine SPA proxy
│   ├── package.json & vite.config.ts  # Frontend dependencies & Rollup chunk configuration
│   ├── tailwind.config.js             # Luminous Aubergine/Marigold theme tokens & typography
│   ├── public/samples/                # Paired sample frontal & lateral radiographs
│   ├── src/
│   │   ├── App.tsx                    # Router (/dashboard, /xray, /ct-explorer, /research-docs, /history, /settings)
│   │   ├── components/                # Common UI primitives & AppLayout/Navbar/Sidebar/QuickCommandModal
│   │   ├── features/
│   │   │   ├── dashboard/             # Telemetry & quick-launch workstation overview
│   │   │   ├── xray/                  # Unified Chest X-Ray Studio (2D, Consensus, Grad-CAM, Glossary, Report, 3D SSM)
│   │   │   ├── ct/                    # 3D CT Workstation (ThreeMeshCanvas, MPR, Nodules, DRR Studio, HU Profile)
│   │   │   ├── research/              # Research & Docs 8-tab hub + Recharts Benchmarks
│   │   │   ├── models/                # Registered checkpoints & threshold profiles UI
│   │   │   ├── documentation/         # Split-panel markdown viewer & RAG assistant
│   │   │   ├── history/               # Ephemeral/opt-in session history & study reopen
│   │   │   └── settings/              # Gateway latency & WebGL2 GPU diagnostics
│   │   ├── services/                  # Typed Axios API clients & CoordinateTransformService
│   │   ├── store/                     # Zustand app & session history stores
│   │   ├── types/ & utils/            # TypeScript contracts, 3D heatmap projection, camera animation & route prefetch
│   └── tests/                         # 21 Vitest suites (68 tests)
│
├── models/                            # Centralized Model Weights & Governance Profiles
│   ├── model_registry.json            # Model specifications & metrics metadata
│   ├── threshold_profiles.json        # 13 dataset-segregated threshold profiles (Phase 10D)
│   ├── README.md                      # Model inventory & legacy threshold notes
│   ├── multiscale_densenet121/        # Phase 7, Phase 10A, 512 FPN & experimental MSD121 checkpoints
│   ├── densenet121/                   # Frozen NIH DenseNet121 checkpoint
│   ├── resnet18/                      # Original & blur-augmented ResNet18 checkpoints
│   └── ssm_reconstruction/            # Canonical mesh, SSM v1 JSON & dual-view shape predictors
│
├── data/                              # 3D Reconstruction Artifacts & Dataset Manifests
│   ├── 3d_reconstruction/             # canonical_lung_mesh.obj, ssm_lung_pca_v1.json, v2.json, luna16/ subsets
│   └── manifests/                     # nih_manifest.csv, chexpert_manifest.csv, training histories
│
├── notebook/                          # Version-Controlled Research & Kaggle Training Notebooks (13 .ipynb)
│   ├── cse471*.ipynb                  # CSE471 Parts 1–4 (ResNet18, NIH audit, VinDr, 3D CT/LUNA16)
│   ├── lungvision-ai-disease-classification*.ipynb # DenseNet121 NIH training & CheXpert audit
│   ├── lungvision-ai-disease-classification512x512*.ipynb & notebook24632be2a1.ipynb # Phase 7 grid & recovery runs
│   ├── lungvision-ai-phase-7-recovery-run-part2.ipynb # Phase 7 final validation-only evaluation
│   ├── lungvision-nih-chestxray14-phase10.ipynb # Phase 10 multi-dataset fine-tuning (NIH + CheXpert)
│   └── lungvision-interactive-viewer*.ipynb # 3D reconstruction & parity verification notebooks
│
├── phase7 result/                     # Extracted Kaggle Phase 7 final evaluation CSVs, calibration bins & plots
├── phase_10_result/                   # Extracted Kaggle Phase 10A checkpoints, metadata, history & SHA-256 checksums
├── Viewer Result/                     # Authoritative 14,302-V OBJs, model JSON, interactive HTML & 888-scan mesh audits
├── research/                          # Phase 2, Phase 7 recovery, Phase 8 independent audit, 3D SSM & CheXpert/VinDr studies
├── reports/                           # Phase 2–9.5 engineering reports & LungVision 3.0–3.1.2 release/audit deliverables
├── report/                            # Academic PDF report, PowerPoint deck & external archive link
├── experiments/                       # Phase 9.6–9.7.5 statistical, DICOM & metric reconciliation experiments
├── docs/                              # Architecture, API, clinical benchmarks, security, testing & forensic inventories
├── scripts/                           # CLI utilities (3d_reconstruction/, audit/, evaluation/, training/, verification/)
├── sample data/                       # 200 sample chest radiograph PNGs for local testing
└── test/                              # Sample pathology radiographs, dual-view test pair & LUNA16 CT test volume
```

---

## 11. Privacy, Security & Research Ethics

1. **Stateless 2D/CT Inference**: Uploaded chest radiographs and CT archives are processed in memory (`TEMP_UPLOAD_DIR` only used transiently where required for zip unpacking) without persistent patient medical record databases for standard inference.
2. **Configurable Client History & Sanitization**: Frontend examination history (`useHistoryStore.ts`) strips base64 image URIs and raw 3D vertex/face arrays, limits storage to the last 50 items, and supports one-click toggling between `localStorage` persistence and ephemeral `sessionStorage` tab-scoped mode.
3. **Upload Hardening**: Payload validation enforces magic-byte signature verification, MIME/extension checks, size limits ($20\,\text{MB}$ for 2D images, $150\,\text{MB}$ for CT archives), and path-traversal protection.
4. **Hybrid Audit Controls**: Authenticated `/api/v1/hybrid/*` endpoints apply HMAC-SHA256 patient ID hashing, EXIF stripping, RBAC isolation, and `Fernet`-encrypted SQLite storage (`hybrid_audit.db`) with explicit deletion support.
5. **Non-Certification Notice**: Implementing encryption, RBAC, and audit logging is an engineering safeguard and **does NOT constitute HIPAA, India DPDP Act, GDPR, FDA, or CDSCO regulatory compliance certification**.

---

## 12. Medical Investigational Use Disclaimer

> [!WARNING]
> **INVESTIGATIONAL RESEARCH SOFTWARE — NOT FOR CLINICAL DIAGNOSIS OR THERAPEUTIC USE**
>
> LungVision AI is an experimental computer vision and statistical shape modeling research platform intended solely for algorithmic benchmarking, educational demonstration, and scientific inquiry.
>
> * It is **NOT** cleared, certified, or approved by the FDA, EMA, CDSCO, or any regulatory authority as a medical device or Software as a Medical Device (SaMD).
> * Numerical probabilities, consensus badges, Grad-CAM heatmaps, 3D reconstructions, digitally reconstructed radiographs, and secondary AI comparisons are mathematical simulations and **MUST NEVER** be used independently for diagnosis, triage, surgical planning, or treatment decisions.
> * Unknown/arbitrary image uploads default to unvalidated reference cutoffs (`UNVALIDATED_THRESHOLD_REFERENCE`) and suppress clinical positivity claims.

---

## 13. License & Citation

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for full terms.

```bibtex
@software{lungvision_ai_2026,
  author = {LungVision AI Research and Engineering Team},
  title = {LungVision AI: Thoracic Imaging Intelligence, 3D Reconstruction, and Volumetric Exploration Workstation},
  year = {2026},
  url = {https://www.kaggle.com/code/babulkumar07/lungvision-nih-chestxray14-phase10},
  version = {3.1.2}
}
```
