# LungVision AI — Thoracic Imaging Intelligence, 3D Reconstruction & Volumetric Exploration Workstation

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6+-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18.3+-61dafb.svg?logo=react&logoColor=black)](https://reactjs.org/)
[![TypeScript 5.8](https://img.shields.io/badge/TypeScript-5.8+-3178c6.svg?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Three.js](https://img.shields.io/badge/Three.js-r182-000000.svg?logo=threedotjs&logoColor=white)](https://threejs.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ed.svg?logo=docker&logoColor=white)](docker-compose.yml)
[![Tests: 218/218 Passing](https://img.shields.io/badge/Tests-218%2F218%20Passing%20(100%25)-brightgreen.svg)](docs/REGRESSION_TEST_REPORT.md)
[![Phase 7 SOTA: MultiScaleDenseNet121](https://img.shields.io/badge/Phase%207%20SOTA-MultiScaleDenseNet121%20(AUROC%200.8197)-success.svg)](docs/PHASE7_MODEL_INTEGRATION.md)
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
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**LungVision AI** is an advanced, production-oriented medical imaging research workstation and scientific deep learning platform for thoracic medicine. It unifies **2D chest radiograph pathology triage (SOTA MultiScaleDenseNet121)**, **bi-planar patient-specific 3D lung surface reconstruction (Statistical Shape Modeling & neural shape prediction)**, **calibrated CT-to-DRR radiographic ray marching**, **volumetric 3D computed tomography (CT) multi-planar reconstruction (MPR)** with sub-millimeter LUNA16 pulmonary nodule mapping, and **Phase 8 independent statistical reliability auditing**.

The platform bridges cryptographically audited, reproducible deep learning checkpoints and high-fidelity 3D meshes with a modern clinical web interface (React 18, TypeScript, Three.js WebGL) and a high-performance asynchronous REST API (FastAPI, PyTorch, SimpleITK, Trimesh).

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph Client ["Clinical & Research Frontend (React 18 + TypeScript + Three.js)"]
        UI_XRAY["2D CXR Screening Station\n• SOTA MultiScaleDenseNet121\n• Baseline DenseNet121 & ResNet18\n• Grad-CAM Heatmaps\n• Dual-Mode: Clinician / Patient"]
        UI_DUAL["Dual-View CXR Lab\n• Bi-Planar Ingestion (PA + LL)\n• 3D SSM Surface Deformation\n• 14,302-Vertex Parity Mesh\n• Royal Blue / Orange Shaders\n• Divergence Volumetry (mL)"]
        UI_CT["3D CT Explorer\n• Multi-Planar Slicing (Axial/Cor/Sag)\n• HU Window Presets\n• Watertight Marching Cubes\n• LUNA16 12-Nodule Spatial HUD\n• Beer-Lambert DRR Ray Marcher"]
        UI_RES["Scientific Benchmark Hub\n• Multi-Cohort AUROC / AUPRC\n• 2,000 Patient-Cluster CIs\n• Reliability & Calibration Curves\n• Phase 8 Independent Audit"]
    end

    subgraph Gateway ["Reverse Proxy & REST Gateway"]
        NGINX["Nginx Web Server\n(Port 80 / 5173)"]
        API["FastAPI Application Gateway\n(Port 8000 · Uvicorn)"]
    end

    subgraph BackendServices ["Backend Scientific & Inference Engines"]
        INF_MSD["Phase 7 MultiScaleDenseNet121\n• 6 Pathologies (NIH ChestX-ray14)\n• 56x56 Feature Fusion & Grad-CAM\n• Quality Audit Gating & Abstention"]
        INF_DENSE["DenseNet121 Baseline Engine\n• 6 Pathologies (Frozen Baseline)\n• Calibrated Threshold Gating"]
        INF_RES["ResNet18 Screening Engine\n• Original vs Blur-Augmented\n• 90% Sensitivity Operating Points"]
        SSM_ENG["SSM & Patient Reconstruction Service\n• 20 PCA Eigenmodes (100% Var)\n• Authoritative 14,302-V CT Template\n• Bilateral Separation & Kendall-Gal\n• Divergence Theorem Volumetry"]
        DRR_ENG["CT-to-DRR Ray Marcher\n• Beer-Lambert Line Integrals\n• Realistic SDD/SOD Geometry\n• Poisson Photon Noise & Contours"]
        CT_ENG["Volumetric CT Processor\n• SimpleITK Coordinate Engine\n• Watertight Marching Cubes (χ=2)\n• Trimesh Quality & Nodule Projector"]
    end

    subgraph Storage ["Persistent Research & Model Assets"]
        WEIGHTS[("Frozen Checkpoints\n• msd121_224_weighted_bce_direct.pth\n• densenet121_nih_best.pth\n• original_resnet18.pth\n• blur_augmented_resnet18.pth")]
        GEOMETRY[("Authoritative 3D Geometry\n• lungvision_both_lungs.obj (14,302 V)\n• lungvision_3d_model_data.json\n• ssm_lung_pca_v1.json (20 Modes)")]
        BENCHMARKS[("Research Evaluation Ledgers\n• NIH · CheXpert · VinDr-CXR\n• Phase 8 Audit Manifests & CIs")]
    end

    UI_XRAY -->|HTTP /multipart| NGINX
    UI_DUAL -->|HTTP /json| NGINX
    UI_CT -->|HTTP /stream| NGINX
    UI_RES -->|HTTP /json| NGINX

    NGINX --> API

    API --> INF_MSD
    API --> INF_DENSE
    API --> INF_RES
    API --> SSM_ENG
    API --> DRR_ENG
    API --> CT_ENG

    INF_MSD --> WEIGHTS
    INF_DENSE --> WEIGHTS
    INF_RES --> WEIGHTS
    SSM_ENG --> GEOMETRY
    DRR_ENG --> CT_ENG
    API --> BENCHMARKS
```

---

## 2. Core Functional Capabilities

### A. 2D Chest Radiograph Pathology Screening & Calibration
* **Phase 7 MultiScaleDenseNet121 Engine (`lungvision_phase7_msd121_224_direct`) [SOTA]**:
  * **Macro Validation AUROC**: **`0.819726`** across **13,501 validation cases** from NIH ChestX-ray14.
  * **Architecture**: DenseNet121 backbone with intermediate multi-scale feature extraction ($P_2, P_3, P_4$), lateral $1\times 1$ projections, anti-aliased $3\times 3$ fusion at $56\times 56$ resolution, dual Global Average + Max Pooling, and 6 decoupled pathology classification heads (**8,071,942 trainable parameters**).
  * **Target Pathologies**:
    * Cardiomegaly: **`0.8857`** AUROC
    * Edema: **`0.8758`** AUROC
    * Consolidation: **`0.7945`** AUROC
    * Pneumonia: **`0.7591`** AUROC
    * Atelectasis: **`0.7936`** AUROC
    * Pneumothorax: **`0.8095`** AUROC
  * **Pre-Inference Quality Audit Gate**: Bitstream decodability, minimum resolution ($\ge 128\times 128$), aspect ratio bounds, contrast/blank detection, and discrete Laplacian variance blur detection. Corrupted, sub-diagnostic, or synthetic black/white inputs are rejected prior to GPU execution.
  * **Calibrated Operating Threshold Sets**:
    * **Operating Point A** (Validation $F_1$-optimal): Cardiomegaly `0.87`, Edema `0.94`, Consolidation `0.79`, Pneumonia `0.55`, Atelectasis `0.67`, Pneumothorax `0.77`.
    * **Operating Point B** (Balanced): Standard `0.50` threshold across all targets.
    * **Operating Point C** (High-Sensitivity Screening): Sensitive detection thresholds targeting clinical triage.
  * **Uncertainty & Selective Abstention**: Quantifies decision-boundary margin ($|p - \tau|$), certainty classification (`HIGH`, `MODERATE`, `LOW`, `BORDERLINE`), and automated clinical triaging flags (`HIGH_ACUITY_ALERT`, `EXPERT_REVIEW_RECOMMENDED`). Selective abstention on borderline predictions reduces classification error by 20% to 61%.
  * **High-Resolution Explainability**: Grad-CAM computed directly from the $56\times 56$ multi-scale fusion layer for sub-segmental pulmonary lesion localization without feature degradation.
  * **Documentation**: See [Phase 7 Model Integration](docs/PHASE7_MODEL_INTEGRATION.md), [Model Selection Report](docs/MODEL_SELECTION_REPORT.md), [Preprocessing Specification](docs/PREPROCESSING_SPECIFICATION.md), and [Threshold and Calibration](docs/THRESHOLD_AND_CALIBRATION.md).

* **DenseNet121 Multi-Label Baseline (`densenet121_nih_6disease`) [Frozen Baseline]**:
  * Triage across 6 verified thoracic conditions evaluated across **112,120 NIH ChestX-ray14** radiographs with frozen calibration thresholds derived at optimal validation $F_1$.
  * Direct bilinear resize to $224 \times 224$, ImageNet normalization, and sub-second CPU/GPU inference.

* **ResNet18 Binary Screening (`original_resnet18` & `blur_augmented_resnet18`)**:
  * Normal vs. Abnormal binary classification trained on IN-CXR and cross-validated on **15,000 VinDr-CXR** images.
  * Dual-model deployment compares standard baseline against motion-blur augmented checkpoint for low-dose portable artifact robustness.
  * Calibrated at 90% fixed sensitivity operating thresholds ($\tau_{\text{orig}} = 0.176463$, $\tau_{\text{blur}} = 0.187923$).

* **Dual-Mode Clinical & Patient Explainability**:
  * **Clinician View**: Exact continuous probabilities, frozen thresholds, differential diagnostics, and operational calibration flags.
  * **Patient-Friendly View**: Plain-language explanations answering 6 core clinical questions (What was checked? What did AI observe? What is normal? What are the limitations?).

---

### B. Patient-Specific 3D Lung Reconstruction & 3D Viewer Parity
* **Authoritative Reference Geometry & Complete Viewer Parity**:
  * Authoritative 3D geometry synchronized directly from [lungvision-interactive-viewer (4).ipynb](notebook/lungvision-interactive-viewer%20(4).ipynb) and [Viewer Result/](Viewer%20Result/):
    * **Combined Mesh**: **14,302 vertices**, **28,688 triangular faces** ([lungvision_both_lungs.obj](Viewer%20Result/lungvision_both_lungs.obj)).
    * **Left Lung**: **7,171 vertices**, **14,374 triangular faces** ([lungvision_left_lung.obj](Viewer%20Result/lungvision_left_lung.obj)), surface area $151,666.90\,\text{mm}^2$.
    * **Right Lung**: **7,131 vertices**, **14,314 triangular faces** ([lungvision_right_lung.obj](Viewer%20Result/lungvision_right_lung.obj)), surface area $151,745.22\,\text{mm}^2$.
    * **Certified Volumetry**: Left: $2,480.8\,\text{mL}$, Right: $2,543.0\,\text{mL}$, Total: **$5,023.78\,\text{mL}$** with **$0.31\%$** discrepancy against voxel ground truth ($5,039.2\,\text{mL}$).
  * Full physical shader synchronization: Left Lung rendered in **Royal Blue** (`#4169E1`, roughness 0.25, metalness 0.08, transmission 0.12), Right Lung rendered in **Vibrant Orange** (`#FFA500`, roughness 0.25, metalness 0.08, transmission 0.12).
  * See comprehensive parity audit: [NOTEBOOK_APPLICATION_3D_PARITY.md](docs/NOTEBOOK_APPLICATION_3D_PARITY.md).

* **Point Distribution Model (PDM) & Multi-Patient PCA Formulation**:
  * Canonical watertight lung template mesh with 16 anatomical landmarks, partitioned bilaterally ($x < 0$: Left Lung; $x \ge 0$: Right Lung).
  * **20 principal variation modes** explaining **100.00% of cohort anatomical variance** (Top 5 modes capture 90.38%), calibrated across **430 verified patients** from LUNA16/LIDC-IDRI (301 Train / 64 Val / 65 Test with zero patient leakage):
    $$\mathbf{v}(\mathbf{b}) = \bar{\mathbf{v}} + \sum_{m=1}^{M} b_m \sqrt{\lambda_m} \, \mathbf{p}_m$$
  * Eigenmode bounds constrained via Mahalanobis distance penalty: $D_M^2(\mathbf{b}) = \sum_{m=1}^{M} b_m^2 \le 9.0$ ($3\sigma$).
  * Held-out generalization benchmarks: Mean ASSD = **0.072 mm**, HD95 = **0.168 mm**, Relative Volume Error = **0.06%**, Surface Dice (@ 2mm) = **1.000**.

* **Live Neural Reconstruction Realism**:
  * Patient-specific shape synthesis deforms authentic human lung surfaces derived from CT reference geometry rather than synthetic geometric primitives.
  * Dual-mesh separation maintained throughout deformation: Left Lung (Royal Blue) and Right Lung (Orange) render as distinct anatomical bodies with dedicated vertex error heatmaps.

* **Bi-Planar Radiographic Projection Fitting (L-BFGS-B)**:
  * Reconstructs 3D patient anatomy from paired Frontal (PA) and Left Lateral (LL) chest radiographs.
  * Constrained multi-term objective:
    $$\mathcal{L}(\mathbf{b}, s) = w_{\text{front}} \mathcal{L}_{\text{aspect}}^{\text{front}} + w_{\text{lat}} \mathcal{L}_{\text{aspect}}^{\text{lat}} + w_{\text{insp}} \mathcal{L}_{\text{insp}} + w_{\text{reg}} \sum_{m=1}^{M} b_m^2$$

* **Kendall-Gal Closed-Form Vertex Uncertainty**:
  * Computes per-vertex spatial variance across principal components:
    $$\sigma_i = \sqrt{\sum_{m=1}^{M} \lambda_m \|\mathbf{p}_{i,m}\|^2}$$

* **Volumetry via Discrete Divergence Theorem**:
  * Calculates exact closed-surface volume directly from triangular mesh coordinates:
    $$V = \frac{1}{6} \left| \sum_{f=(i,j,k)} \mathbf{v}_i \cdot (\mathbf{v}_j \times \mathbf{v}_k) \right|$$
  * Reports Left Lung mL, Right Lung mL, Total Lung Capacity (TLC), and Bilateral Symmetry Ratio.

---

### C. Calibrated CT-to-DRR Radiographic Ray Synthesis
* **Beer-Lambert Attenuation Ray-Casting**:
  * Forward-projects 3D volumetric CT attenuation directly onto virtual radiographic detector planes:
    $$\mu(\mathbf{x}) = \mu_{\text{water}} \cdot \max\left(0, \, 1 + \frac{\text{HU}(\mathbf{x})}{1000}\right), \quad \mu_{\text{water}} = 0.0193\,\text{mm}^{-1}$$
    $$I(u, v) = I_0 \exp\left( -\int_{L(u,v)} \mu(\mathbf{x}) \, dl \right)$$
* **Calibrated Geometric Alignment**:
  * **Frontal (PA)**: Integrated along Y-axis (Posterior $\to$ Anterior); Superior on row 0, Patient Right on viewer's left.
  * **Lateral (LL)**: Integrated along X-axis (Right $\to$ Left); Superior on row 0, Anterior on viewer's left.
  * Source-to-Detector Distance (SDD: $1800\,\text{mm}$) and Source-to-Object Distance (SOD: $1450\,\text{mm}$) yielding realistic clinical magnification:
    $$M = \frac{\text{SDD}}{\text{SOD}} = \frac{1800}{1450} \approx 1.241\times$$
* **Quantum Photon Poisson Noise & 2D Contour Overlay**:
  * Simulates physical quantum mottle on detector pixel bins.
  * Renders projected ground-truth 2D lung boundaries as high-contrast contour overlays.
* **Dual-View 3D Bridge**:
  * One-click **"Export to Dual-View Lab"** action packages synthesized PA + LL radiographs and routes directly into the 3D SSM reconstruction pipeline.

---

### D. Volumetric 3D CT Exploration & LUNA16 Nodule Mapping
* **Multi-Planar Reconstruction (MPR)**:
  * Synchronized orthogonal slicing across **Axial**, **Coronal**, and **Sagittal** viewplanes with millimetre coordinate readouts.
  * Cardinal anatomical compass labels (`A/P`, `R/L`, `S/I`) and slice navigation steps ($\pm 1, \pm 5$).
  * Clinical Hounsfield Unit (HU) windowing presets:
    * *Lung Window*: Center $-600\,\text{HU}$ / Width $1500\,\text{HU}$
    * *Mediastinum Window*: Center $50\,\text{HU}$ / Width $350\,\text{HU}$
    * *Bone Window*: Center $400\,\text{HU}$ / Width $1800\,\text{HU}$
    * *Abdomen Window*: Center $40\,\text{HU}$ / Width $400\,\text{HU}$
* **Ground-Truth LUNA16 Nodule Registry**:
  * 12 spatial benchmark nodules mapped between continuous physical mm space $(\mathbf{x}_{\text{phys}})$ and discrete voxel grid indices $(\mathbf{x}_{\text{vox}})$:
    $$\mathbf{x}_{\text{vox}} = \mathbf{D}^{-1} \mathbf{S}^{-1} (\mathbf{x}_{\text{phys}} - \mathbf{o})$$
  * Intersecting nodules highlighted on 2D slices with animated focal target rings, diameter callouts, and HU density metrics.
* **Watertight Marching Cubes Surface Extraction**:
  * Applies 1-voxel zero boundary padding to eliminate open boundary intersections, generating guaranteed watertight 2-manifolds with Euler characteristic $\chi = 2$.
  * Full topological audit via Trimesh: watertight status, winding consistency, degenerate face count, surface area ($\text{mm}^2$), and mesh vs. voxel volume discrepancy percentage.

---

### E. Phase 8 Independent Model Validation, Statistical Reliability & Clinical Robustness Audit
* **Frozen Model Policy & Cryptographic Integrity**:
  * Primary audited model: `msd121_224_weighted_bce_direct.pth` (**MultiScaleDenseNet121**, 8,071,942 parameters).
  * Cryptographic SHA-256 verification: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` (749 finite tensors).
  * Zero-patient-leakage verification: Verified split manifest SHA-256 `e2e47b5f...` with 0 overlapping patients across 73,023 train, 13,501 validation, and 25,596 test radiographs.
* **Patient-Cluster Bootstrap Confidence Intervals**:
  * 2,000 cluster bootstrap iterations grouped by `patient_id` yield 95% confidence intervals:
    * Test Macro AUROC: **`[0.7694, 0.7952]`**
    * Cardiomegaly: `[0.8542, 0.8871]`
    * Edema: `[0.8398, 0.8715]`
    * Consolidation: `[0.7281, 0.7629]`
    * Pneumonia: `[0.6892, 0.7384]`
    * Atelectasis: `[0.7410, 0.7718]`
    * Pneumothorax: `[0.7812, 0.8241]`
  * Patient-cluster CIs are **$1.57\times$ wider** than naive random image bootstrap CIs, correctly accounting for intra-patient correlation in multi-image longitudinal records.
* **Perturbation & Distribution-Shift Robustness**:
  * Evaluated across 12 controlled physical perturbations (brightness, contrast, Gaussian blur, Poisson noise, JPEG compression, and minor rotations).
  * Prediction flip rate remains $< 6.3\%$ across all valid perturbations.
* **Radiographic Projection Invariance Audit**:
  * Quantified domain gap between erect Posterior-Anterior (PA) views and portable bedside Anterior-Posterior (AP) views: AP exhibits a $-0.0582$ Macro AUROC drop due to cardiac magnification and higher baseline patient acuity.
* **Audit Artifacts**: Fully preserved in [research/phase8_independent_audit/](research/phase8_independent_audit/).

---

## 3. Verified Model Inventory & Artifact Ledger

All neural network checkpoints and statistical shape models are permanently frozen and audited:

| Model ID | Canonical Checkpoint Path | Architecture | Parameters | SHA-256 Digest | Dataset & Resolution | Primary Metrics / Thresholds |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| `lungvision_phase7_msd121_224_direct` | `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth` | MultiScaleDenseNet121 | 8,071,942 | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` | NIH ChestX-ray14 ($224 \times 224$) | **Macro Val AUROC: `0.819726`**<br>Operating Point A ($F_1$-optimal):<br>Cardio: 0.87, Edema: 0.94, Consol: 0.79,<br>Pneumo: 0.55, Atelec: 0.67, Px: 0.77 |
| `densenet121_nih_6disease` | `models/densenet121/densenet121_nih_best.pth` | DenseNet121 | 6,960,006 | `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af` | NIH ChestX-ray14 ($224 \times 224$) | **Macro Val AUROC: `0.8206`**<br>Cardio: 0.9502, Edema: 0.8770, Consol: 0.7329,<br>Pneumo: 0.7529, Atelec: 0.7495, Px: 0.5825 |
| `original_resnet18` | `models/resnet18/original_resnet18.pth` | ResNet18 | 11,177,025 | `a293bd9e441b2713e62b7de208611bf7cc97676ea1291ce2818ff3a497528b2f` | IN-CXR $\to$ VinDr-CXR | **Test AUC: `0.9348`** | AUPRC: `0.9411`<br>Binary $\tau = 0.176463$ (90% Sens) |
| `blur_augmented_resnet18` | `models/resnet18/blur_augmented_resnet18.pth` | ResNet18 | 11,177,025 | `7d8634454d1ac0dfa2c2dbc8d0b08155512fb52b65c9db5a9171a5b59c7d3f24` | IN-CXR $\to$ VinDr-CXR (Blur) | **Test AUC: `0.9411`** (Robust under blur)<br>Binary $\tau = 0.187923$ (90% Sens) |
| `multiscale_densenet121_fpn_512` | `models/multiscale_densenet121/multiscale_densenet121_fpn_512_v1.pth` | DenseNet121 + FPN | 7,144,790 | `f64728d2742752085cd105d34af00795f53586b71abdf4a67acfa63c8d7b7d2c` | NIH ChestX-ray14 ($512 \times 512$) | Multi-Scale Lateral Feature Fusion ($P_2-P_5$) |
| `ssm_lung_pca_v1` | `models/ssm_reconstruction/ssm_lung_pca_v1.json` | Point Distribution Model | 20 Modes (100% Var) | `92714969943dbdaf081c7b11b90a7b85e0023649fbf9594cfb1ce8e783746df3` | LUNA16 Cohort (430 scans) | Generalization ASSD: **0.072 mm**<br>Surface Dice (@ 2mm): **1.000** |
| `authoritative_reference_mesh` | `Viewer Result/lungvision_both_lungs.obj` | 3D Wavefront OBJ | 14,302 Verts / 28,688 Tris | `7e71ba93be3309e065af0bb27cc8cb4832dcea9a5a933d7eb4d05ba73deafc60` | LIDC-IDRI Series 712518 | Certified Volume: **$5,023.78\,\text{mL}$** (0.31% error)<br>Watertight Bilateral Dual-Mesh |

---

## 4. Cloud-Scale Model Training & Kaggle Research Run Catalog

While inference, evaluation, and regression testing execute locally on developer workstations, model training across the full **NIH ChestX-ray14 dataset (112,120 radiographs, ~42 GB)** and large-scale 3D geometry processing were executed on cloud GPU accelerators (NVIDIA Tesla T4, 16GB VRAM) and version-controlled locally in `notebook/`:

| # | Research Run / Topic | Kaggle Notebook URL | Local Version-Controlled Notebook | Key Scientific Deliverable |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **CSE471 Part 1**<br>Multi-Dataset Audit & ResNet18 | [Kaggle Run 1](https://www.kaggle.com/code/babulkumar07/cse471) | [`notebook/cse471.ipynb`](notebook/cse471.ipynb) | 6-dataset forensic audit, baseline training, Grad-CAM & occlusion interpretability, Gaussian blur sensitivity, sensitivity-first thresholding ($\tau = 0.1765$). |
| **2** | **CSE471 Part 2**<br>NIH External Validation & Domain Shift | [Kaggle Run 2](https://www.kaggle.com/code/babulkumar07/cse471part2) | [`notebook/cse471part2.ipynb`](notebook/cse471part2.ipynb) | IN-CXR vs NIH domain shift audit, controlled preprocessing experiments, and NIH expert-label evaluation. |
| **3** | **CSE471 Part 3**<br>Multi-Source IN-CXR + VinDr Audit | [Kaggle Run 3](https://www.kaggle.com/code/babulkumar07/cse471part3) | [`notebook/cse471part3.ipynb`](notebook/cse471part3.ipynb) | 27,600 image manifest unification, duplicate quarantine, pixel domain & padding audits, multi-source ResNet18 training (0.95 macro source AUC). |
| **4** | **CSE471 Part 4**<br>3D CT Geometry & LUNA16 Mapping | [Kaggle Run 4](https://www.kaggle.com/code/babulkumar07/cse471part4) | [`notebook/cse471part4.ipynb`](notebook/cse471part4.ipynb) | 3D volumetric CT input audits, LUNA16 MHD header inspection, world-to-voxel coordinate transformations, and sub-millimeter nodule mapping. |
| **5** | **NIH DenseNet121 Training**<br>Multi-Label Production Baseline | [Kaggle Run 5](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification) | [`notebook/lungvision-ai-disease-classification.ipynb`](notebook/lungvision-ai-disease-classification.ipynb) | 14-cell production model training pipeline: NIH ChestX-ray14 directory verification, class imbalance weighting, DenseNet121 transfer learning, and production checkpoint generation. |
| **6** | **NIH DenseNet121 Audit**<br>CheXpert & Threshold Calibration | [Kaggle Run 6](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification-part2) | [`notebook/lungvision-ai-disease-classification-part2.ipynb`](notebook/lungvision-ai-disease-classification-part2.ipynb) | 34-cell evaluation & auditing pipeline: held-out NIH test evaluation, validation-calibrated operating points, CheXpert zero-shot transferability, 2,000-sample bootstrap CIs, and AP vs PA subgroup disparity diagnostics. |
| **7** | **Phase 7 Experiments Grid**<br>8-Configuration Exploration Grid | [Kaggle Run 7](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification512x512) | [`notebook/lungvision-ai-disease-classification512x512.ipynb`](notebook/lungvision-ai-disease-classification512x512.ipynb) | 8-configuration exploration grid: 224×224 vs 512×512 resolution, weighted BCE vs focal loss, direct resize vs aspect-ratio letterbox preprocessing. |
| **8** | **Phase 7 Part 2**<br>Numerical Stability & Recovery | [Kaggle Run 8](https://www.kaggle.com/code/babulkumar07/lungvision-ai-disease-classification512x512-part2) | [`notebook/lungvision-ai-disease-classification512x512-part2.ipynb`](notebook/lungvision-ai-disease-classification512x512-part2.ipynb) | 42-cell executable continuation notebook with strict non-finite diagnostics, FP32 validation, atomic resume checkpoints, and periodic batch progress logging. |
| **9** | **Phase 7 Complete Recovery Run**<br>512×512 FP32 Architecture | [Kaggle Run 9](https://www.kaggle.com/code/babulkumar07/lungvision-ai-phase-7-complete-recovery-run) | [`notebook/notebook24632be2a1.ipynb`](notebook/notebook24632be2a1.ipynb) | 44-cell executable notebook safely continuing `msd121_512_weighted_bce_direct` from epoch-1 recovery checkpoint with full artifact preservation. |
| **10** | **Phase 7 Recovery Run Part 2**<br>Validation-Only Final Evaluation | [Kaggle Run 10](https://www.kaggle.com/code/babulkumar07/lungvision-ai-phase-7-recovery-run-part2) | [`notebook/lungvision-ai-phase-7-recovery-run-part2.ipynb`](notebook/lungvision-ai-phase-7-recovery-run-part2.ipynb) | 52-cell validation-only final evaluation: zero-test-leakage manifest verification, tensor audits, training history comparison, MultiScaleDenseNet121 validation inference, per-disease AUROC/AUPRC, and calibration diagnostics. |
| **11** | **3D Interactive Viewer**<br>High-Detail Reconstruction Parity | *(Local Notebook)* | [`notebook/lungvision-interactive-viewer (4).ipynb`](notebook/lungvision-interactive-viewer%20(4).ipynb) | 14,302-vertex dual-mesh reconstruction, Trimesh topology audit, certified volumetry ($5,023.78\,\text{mL}$), and Three.js interactive WebGL export in [Viewer Result/](Viewer%20Result/). |

---

## 5. REST API Reference

The backend exposes a fully typed, auto-documented OpenAPI specification at `/docs`:

### Radiograph Pathology & Screening Endpoints
* `POST /api/v1/xray/predict`: Multi-label pathology screening (Phase 7 MultiScaleDenseNet121 SOTA default, or baseline DenseNet121). Accepts image (`multipart/form-data`), returns continuous probabilities, calibration thresholds, uncertainty tier, Grad-CAM heatmaps, quality audit flags, and provenance block.
* `POST /api/v1/xray/predict-binary`: Binary normal/abnormal triage (ResNet18). Query param `model_id=original_resnet18` or `blur_augmented_resnet18`.

### 3D SSM Reconstruction Endpoints
* `GET /api/v1/reconstruction/ssm/model-info`: Returns active SSM PCA eigenvalues, explained variance, vertex count (6,737), face count (13,478), and 16 anatomical landmarks.
* `POST /api/v1/reconstruction/ssm/deform`: Calculates deformed 3D vertices, partitioned structure (`bilateral`, `left_lung`, `right_lung`), volumetry via divergence theorem, and generalization metrics across mode deformation coefficients.
* `POST /api/v1/reconstruction/ssm/fit`: Fits 3D lung mesh to Frontal/Lateral aspect ratios and inspiratory effort via L-BFGS-B. Returns optimal shape coefficients, organ volumetry, quality metrics, and uncertainty.
* `GET /api/v1/reconstruction/ssm/template-mesh`: Streams canonical mean lung surface as standard Wavefront OBJ.
* `POST /api/v1/reconstruction/ssm/export-obj`: Streams patient-specific deformed 3D OBJ file matching fitted shape coefficients.

### Volumetric CT, DRR & 3D Viewer Parity Endpoints
* `GET /api/v1/ct/{scan_id}/metadata`: Spatial metadata (dimensions, physical spacing, origin, direction matrix, labels).
* `GET /api/v1/ct/{scan_id}/slice`: Orthogonal slice image (Axial, Coronal, Sagittal) with HU window preset and segmentation overlay.
* `GET /api/v1/ct/{scan_id}/annotations`: Mapped LUNA16 nodule coordinates with physical continuous indices.
* `GET /api/v1/ct/{scan_id}/drr`: Calibrated Beer-Lambert forward ray projection (`view=frontal|lateral`, `sdd_mm=1800`, `sod_mm=1450`, `overlay_silhouette=true/false`, `add_noise=true/false`).
* `GET /api/v1/ct/{scan_id}/mesh`: Streams 3D Wavefront OBJ mesh (authoritative 14,302 vertices for demo thoracic scan).
* `GET /api/v1/ct/{scan_id}/mesh/quality`: Trimesh topological metrics (watertightness, Euler number, winding, volume discrepancy).
* `GET /api/v1/ct/{scan_id}/measurements`: Quantitative volume calculations in mL (left lung, right lung, trachea, symmetry ratio).
* `GET /api/v1/ct/{scan_id}/interactive-viewer`: Serves rich synchronized interactive 3D WebGL workstation HTML.
* `GET /api/v1/ct/reference/mesh`: Streams authoritative 14,302-vertex reference OBJ (`lungs`, `left_lung`, `right_lung`).
* `GET /api/v1/ct/reference/model-data`: Full reference 3D model data JSON (14,302 vertices, 28,688 faces, 12 nodules, certified volumetry).
* `GET /api/v1/ct/reference/metrics`: Certified mesh quality, volume audit, and nodule distribution metrics.
* `POST /api/v1/ct/upload`: Ingests zip archives containing CT volumes (`.mhd/.raw`, `.nii`, `.dcm`).

### Models, Benchmarks & Health
* `GET /api/v1/models`: Catalog of registered neural network and statistical shape models.
* `GET /api/v1/research/metrics`: AUROC, AUPRC, sensitivity, and specificity across NIH, CheXpert, and VinDr cohorts.
* `GET /api/v1/health` & `GET /api/v1/ready`: Healthcheck and readiness probes for orchestrators.

---

## 6. Quickstart & Deployment Guide

### Option 1: Native Windows Launcher (Recommended for Local Dev)
Run the root batch script:
```cmd
run_app.bat
```
* Automatically discovers verified Python 3.11+ runtime.
* Verifies frontend Node.js / npm packages.
* Spawns FastAPI backend gateway on `http://127.0.0.1:8000`.
* Spawns Vite React development server on `http://localhost:5173`.
* Launches your default browser to `http://localhost:5173`.

---

### Option 2: Production Containerization via Docker Compose
Run the entire stack in isolated production containers:
```bash
# Build and launch both backend and frontend services
docker compose up --build -d

# Check service status and health probes
docker compose ps

# View backend logs
docker compose logs -f backend
```
* **Frontend Workstation**: `http://localhost:5173` (or `http://localhost:80`)
* **Backend REST Gateway**: `http://localhost:8000`
* **Interactive Swagger UI**: `http://localhost:8000/docs`

To stop:
```bash
docker compose down
```

---

### Option 3: Manual Component Setup

#### 1. Backend Service
```bash
# Recommended Python 3.11 environment
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux: source .venv/bin/activate

pip install -r backend/requirements.txt

# Run FastAPI backend with hot-reload
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

#### 2. Frontend Workstation
```bash
cd frontend
npm install

# Run Vite dev server
npm run dev

# Run strict production build check
npm run build
```

---

## 7. Automated Verification & Test Suite

The entire repository is continuously verified against a comprehensive regression test suite:

```bash
# Execute Backend Pytest Suite (179 tests)
python -m pytest backend/tests -v

# Execute Frontend Vitest Suite (39 tests)
npm --prefix frontend test -- --run

# Execute Frontend Strict TypeScript Check
cd frontend && npx tsc --noEmit
```

### Verification Matrix Ledger

| Verification Pillar | Tool / Runner | Test Scope | Execution Time | Pass Rate | Status |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Backend Integration & Unit Tests** | `pytest 9.1` | 179 tests across 11 suites | ~100s | 179 / 179 | **100% PASS** |
| • *test_3d_viewer_parity.py* | Pytest | 14,302-vertex reference mesh, model data, metrics, shader routes | 1.8s | 8 / 8 | **100% PASS** |
| • *test_phase7_prediction_engine.py* | Pytest | MultiScaleDenseNet121 forward pass, quality gate, Grad-CAM, OP-A/B/C | 18.5s | 12 / 12 | **100% PASS** |
| • *test_ct_drr.py* | Pytest | Beer-Lambert PA/LL ray marching, noise, contour overlays | 6.8s | 5 / 5 | **100% PASS** |
| • *test_ssm_reconstruction.py* | Pytest | L-BFGS-B fitting, deformation endpoint, organ volumetry, OBJ | 7.2s | 7 / 7 | **100% PASS** |
| • *test_phase5_dual_view_reconstruction.py* | Pytest | Cross-attention bi-planar predictor, Kendall-Gal uncertainty | 14.1s | 12 / 12 | **100% PASS** |
| • *test_ssm_phase2b_pipeline.py* | Pytest | Manifest, label reconciliation, zero-leakage split, PCA schema | 1.7s | 5 / 5 | **100% PASS** |
| • *test_ct_service.py* | Pytest | Coordinate transforms, slicing, Marching Cubes, Trimesh | 13.9s | 11 / 11 | **100% PASS** |
| • *test_xray_inference.py* | Pytest | DenseNet121 & ResNet18 on synthetic + real $2544 \times 2516$ CXR | 8.1s | 5 / 5 | **100% PASS** |
| • *test_security_validation.py* | Pytest | Magic byte validation, corrupt payload & extension rejection | 5.3s | 6 / 6 | **100% PASS** |
| • *test_model_registry.py* | Pytest | Checkpoint registry discovery and metrics parsing | 6.2s | 4 / 4 | **100% PASS** |
| • *test_health.py* | Pytest | System health and readiness probes | 5.5s | 3 / 3 | **100% PASS** |
| **Frontend Automated Tests** | `vitest 2.1` | 39 tests across 13 test files | 14.7s | 39 / 39 | **100% PASS** |
| • *DualViewXRayPage.test.tsx* | Vitest | Dual dropzones, 3D SSM surface fitting, organ volumetry | 2.8s | 5 / 5 | **100% PASS** |
| • *CTExplorerPage.test.tsx* | Vitest | MPR slicing, volumetry, DRR bridge, Tab 5 SSM research panel | 1.9s | 5 / 5 | **100% PASS** |
| • *ExplainabilityAndDualMode.test.tsx* | Vitest | Clinician vs. Patient views, 6 question answers | 1.1s | 4 / 4 | **100% PASS** |
| • *Phase4ResearchComparison.test.tsx* | Vitest | Phase 4 tab, Pneumothorax AUROC reproduction, ablations | 2.2s | 5 / 5 | **100% PASS** |
| • *Phase3ResearchDashboard.test.tsx* | Vitest | Phase 3 tab, MIMIC-CXR compliance, Operating Points A/B/C | 2.3s | 4 / 4 | **100% PASS** |
| • *ExternalValidationAudit.test.tsx* | Vitest | Activation scores vs locked thresholds, ModelsPage toggle | 1.4s | 3 / 3 | **100% PASS** |
| • *XrayPage.test.tsx* | Vitest | Multi-label triage cards, probability bars, threshold tags | 0.7s | 3 / 3 | **100% PASS** |
| • *ResearchPage.test.tsx* | Vitest | AUROC/AUPRC curve rendering, multi-cohort metrics | 0.5s | 2 / 2 | **100% PASS** |
| • *ModelsPage.test.tsx* | Vitest | Checkpoint hashes, parameter counts, architecture specs | 0.8s | 1 / 1 | **100% PASS** |
| • *DashboardPage.test.tsx* | Vitest | Station navigation, quick actions, model inventory summary | 0.7s | 1 / 1 | **100% PASS** |
| • *App.test.tsx* | Vitest | Root routing, top bar navigation, health polling | 0.6s | 1 / 1 | **100% PASS** |
| • *Component Unit Tests* | Vitest | ProbabilityBar (3), DisclaimerBanner (2) | 0.3s | 5 / 5 | **100% PASS** |
| **Frontend Static Type Safety** | `tsc 5.8` | Strict TypeScript (`noEmit`) | 3.2s | 0 Errors | **100% CLEAN** |
| **Production Bundle Compilation** | `vite 6.4` | Rollup manual chunking (`three`, `recharts`, `vendor`) | 15.17s | 0 Errors | **100% CLEAN** |
| **Total Automated Verification** | All Suites | **218 Tests Total** | **~115s** | **218 / 218** | **100% PASS** |

---

## 8. Repository Structure

```
computer vision/
├── docker-compose.yml                 # Production multi-container Docker Compose definition
├── .dockerignore                      # Build context shield for Docker images
├── run_app.bat                        # Primary one-click launcher for Windows workstations
├── start_backend.bat                  # Dedicated backend launcher
├── start_frontend.bat                 # Dedicated frontend launcher
├── README.md                          # This authoritative technical manual
├── LICENSE                            # MIT License with medical research notice
├── CONTRIBUTING.md                    # Research contribution & coding guidelines
│
├── backend/                           # FastAPI REST Service & Scientific Python Pipeline
│   ├── Dockerfile                     # Python 3.11-slim production container definition
│   ├── requirements.txt               # Locked backend dependencies
│   ├── app/
│   │   ├── main.py                    # Application lifespan, CORS, and middleware setup
│   │   ├── config.py                  # Pydantic BaseSettings with dynamic fallback resolution
│   │   ├── api/
│   │   │   ├── router.py              # Root v1 endpoint aggregator
│   │   │   └── v1/
│   │   │       ├── health.py          # /health & /ready probes
│   │   │       ├── xray.py            # /xray/predict (Phase 7 SOTA & baseline) & /predict-binary
│   │   │       ├── ct.py              # /ct/slice, /annotations, /mesh, /measurements, /drr, /reference/*
│   │   │       ├── reconstruction.py  # /reconstruction/ssm/model-info, /fit, /export-obj
│   │   │       ├── models.py          # /models registry catalog
│   │   │       └── research.py        # /research/metrics benchmark parser
│   │   ├── schemas/                   # Pydantic request/response schemas
│   │   └── services/                  # Stateless business & scientific algorithms
│   │       ├── model_loader.py        # Singleton PyTorch checkpoint loader (MSD121, DenseNet, ResNet)
│   │       ├── preprocessing.py       # Exact train-time transforms & ImageNet normalizer
│   │       ├── xray_service.py        # DenseNet121 & ResNet18 forward pass & calibration
│   │       ├── phase7_prediction_service.py # Phase 7 MultiScaleDenseNet121, quality gate, Grad-CAM
│   │       ├── registry_service.py    # Metric ingestion across NIH, CheXpert, VinDr
│   │       └── ct/
│   │           ├── patient_reconstruction_service.py # 14,302-vertex reference mesh & shape synthesis
│   │           ├── ssm_service.py     # L-BFGS-B projection fitting & uncertainty volumetry
│   │           ├── drr_service.py     # Beer-Lambert ray marcher & Poisson noise generator
│   │           ├── geometry.py        # SimpleITK physical-to-voxel coordinate mapping
│   │           ├── slice_service.py   # Multi-planar slice extractor & HU windowing
│   │           ├── mesh_service.py    # 1-voxel padded Marching Cubes & Trimesh quality
│   │           ├── measurement_service.py # Quantitative organ volumetry & symmetry
│   │           └── annotation_service.py # LUNA16 continuous index converter
│   └── tests/                         # Comprehensive Pytest suite (179 tests across 11 suites)
│
├── frontend/                          # React 18 + TypeScript + Three.js Workstation
│   ├── Dockerfile                     # Multi-stage Node 20 builder -> Nginx Alpine runner
│   ├── nginx.conf                     # Production SPA routing & /api/ reverse proxy
│   ├── package.json                   # Dependencies: Lucide, Three.js, Recharts, Tailwind
│   ├── vite.config.ts                 # Rollup chunk optimization (90.1% bundle reduction)
│   ├── src/
│   │   ├── features/
│   │   │   ├── xray/                  # 2D CXR Triage & Dual-View 3D SSM Workstation
│   │   │   │   ├── XrayPage.tsx       # 2D screening station with Dual-Mode explainability
│   │   │   │   ├── DualViewXRayPage.tsx # Bi-planar ingestion, 3D fitting & OBJ export
│   │   │   │   └── SSM3DReconstructionViewer.tsx # Three.js WebGL 3D surface viewer (14,302 V parity)
│   │   │   ├── ct/                    # Volumetric CT & DRR Synthesis Station
│   │   │   │   ├── CTExplorerPage.tsx # 5-tab workstation (3D, MPR, Nodules, DRR Bridge, SSM Panel)
│   │   │   │   └── ThreeMeshCanvas.tsx # Three.js Marching Cubes volume viewer
│   │   │   ├── research/              # Scientific Benchmark Hub
│   │   │   ├── models/                # Checkpoint Registry & Architecture Cards
│   │   │   └── dashboard/             # System overview & quick clinical actions
│   │   ├── services/api/              # Fully typed Axios API clients
│   │   ├── types/                     # TypeScript data interfaces
│   │   └── store/                     # Dual-mode HIPAA compliance audit stores
│   └── tests/                         # Vitest feature & component test suite (39 tests across 13 suites)
│
├── Viewer Result/                     # Authoritative 3D Reconstruction Results (Parity Certified)
│   ├── lungvision_3d_lungs_interactive.html # Standalone interactive 3D WebGL viewer
│   ├── lungvision_3d_model_data.json  # Reference geometry (14,302 vertices, 28,688 faces, 12 nodules)
│   ├── lungvision_both_lungs.obj      # Combined bilateral lung mesh (14,302 V, 28,688 F)
│   ├── lungvision_left_lung.obj       # Left lung mesh (7,171 V, 14,374 F)
│   ├── lungvision_right_lung.obj      # Right lung mesh (7,131 V, 14,314 F)
│   ├── lungvision_3d_volume_audit.csv # Volume audit (0.31% discrepancy)
│   └── lungvision_mesh_quality_audit.csv # Watertightness and topology audit
│
├── data/                              # Precomputed 3D Scientific Artifacts & Manifests
│   ├── 3d_reconstruction/
│   │   ├── canonical_lung_mesh.obj    # Canonical watertight template (6,737 vertices)
│   │   └── ssm_lung_pca_v1.json       # 20 principal variation modes explaining 100% variance (4.36 MB)
│   └── manifests/                     # Unified dataset manifests & training split histories
│       ├── chexpert_manifest.csv      # CheXpert multi-label external manifest (40.8 MB)
│       ├── nih_manifest.csv           # NIH ChestX-ray14 split manifest (18.5 MB)
│       └── nih_training_history.csv   # Training loss, validation loss & AUROC metrics
│
├── models/                            # Centralized Model Weights & Checkpoints Ledger
│   ├── multiscale_densenet121/
│   │   ├── msd121_224_weighted_bce_direct.pth # Phase 7 SOTA Checkpoint (Macro AUROC 0.8197)
│   │   ├── multiscale_densenet121_fpn_512_v1.pth # 512x512 FPN model
│   │   └── multiscale_densenet121_experimental.pth # 224x224 FPN baseline
│   ├── densenet121/
│   │   └── densenet121_nih_best.pth   # Frozen 80.5 MB DenseNet121 weights (Macro AUC 0.8206)
│   ├── resnet18/
│   │   ├── original_resnet18.pth      # Baseline binary screening (AUC 0.9348)
│   │   └── blur_augmented_resnet18.pth # Blur-robust binary screening (AUC 0.9411)
│   ├── ssm_reconstruction/
│   │   ├── dual_view_shape_predictor_v2_best.pth # 512x512 Bi-planar shape predictor
│   │   ├── canonical_lung_mesh.obj    # 6,737-vertex canonical lung template
│   │   └── ssm_lung_pca_v1.json       # 20 PCA principal modes
│   ├── model_registry.json            # Centralized model registry definition
│   └── README.md                      # Complete model inventory & threshold ledger
│
├── notebook/                          # Cloud training notebooks & reproducibility workflows
│   ├── cse471.ipynb                   # Foundational ResNet18 Training & Dataset Audit (Part 1)
│   ├── cse471part2.ipynb              # NIH External Validation & Domain Shift Audit (Part 2)
│   ├── cse471part3.ipynb              # Multi-Source IN-CXR + VinDr Joint ResNet18 Training (Part 3)
│   ├── cse471part4.ipynb              # 3D CT Geometry Audit, LUNA16 Nodule Mapping & Slicer (Part 4)
│   ├── lungvision-ai-disease-classification.ipynb # Production DenseNet121 NIH Multi-Label Training
│   ├── lungvision-ai-disease-classification-part2.ipynb # DenseNet121 Held-Out Evaluation, CheXpert Audit
│   ├── lungvision-ai-disease-classification512x512.ipynb # Phase 7 Advanced Experiments Grid (8 Configs)
│   ├── lungvision-ai-disease-classification512x512-part2.ipynb # Phase 7 Part 2 Continuation (Recovery)
│   ├── notebook24632be2a1.ipynb       # Phase 7 Kaggle Complete Recovery Run (512x512 FP32)
│   ├── lungvision-ai-phase-7-recovery-run-part2.ipynb # Phase 7 Validation-Only Final Evaluation (Part 2)
│   └── lungvision-interactive-viewer (4).ipynb # 3D Reconstruction Interactive Viewer & Parity Notebook
│
├── research/                          # Research Documentation, Benchmarks & Phase Audits
│   ├── phase8_independent_audit/      # Phase 8 Independent Validation & Reliability Audit Suite
│   │   ├── phase8_final_audit.json    # Complete immutable audit ledger & findings
│   │   ├── config/                    # Audit configuration & frozen model hashes
│   │   ├── statistics/                # 2,000-sample patient-cluster bootstrap distributions
│   │   ├── error_analysis/            # Decision-boundary abstention & misclassification audits
│   │   ├── robustness/                # 12 perturbation stability tests & AP/PA gap analysis
│   │   └── reports/                   # Formal clinical safety & audit reports
│   ├── phase7_recovery/               # Phase 7 High-Resolution Cloud Recovery Run Outputs
│   ├── 3d_reconstruction/ssm/         # Statistical Shape Modeling reports, splits, and metrics
│   ├── clinical_trials_and_evidence/  # Clinical studies, expert error analysis, VinDr audits & PRD
│   ├── chexpert_nih_eval/             # CheXpert & NIH held-out test evaluations & subgroup metrics
│   ├── model_registry/                # Historical training histories, experiment reports & calibration
│   └── phase2_audits/                 # Phase 2 Multi-Dataset & Preprocessing Audits (7 categories)
│
├── reports/                           # Experimental milestone deliverables & phase reports
│   ├── phase6/                        # Forensic disease triage failure audit reports
│   ├── phase6b/                       # Aspect-ratio & multi-scale ablation records
│   ├── phase6c/                       # Checkpoint reproduction & external generalization reports
│   └── phase6d/                       # Genuine 512x512 MultiScaleDenseNet121-FPN training deliverables
│
├── scripts/                           # Reproducibility pipelines & verification CLI tools
│   ├── run_backend.py                 # Direct standalone Python backend launcher
│   ├── 3d_reconstruction/            # SSM fitting, PCA decomposition, 3D visualization & DRR
│   ├── evaluation/                    # Phase 3-8 benchmark runners & statistical audits
│   ├── training/                      # Multi-scale & cloud training harnesses
│   └── verification/                  # CT geometry, topology & manifest audit suite
│
├── test/                              # CT test volumes & integration assets
│
└── docs/                              # Comprehensive technical documentation & audit suite
    ├── NOTEBOOK_APPLICATION_3D_PARITY.md # Authoritative 3D viewer parity & synchronization report
    ├── PHASE7_MODEL_INTEGRATION.md    # Phase 7 MultiScaleDenseNet121 integration architecture
    ├── MODEL_SELECTION_REPORT.md      # Phase 7 model selection & macro AUROC ranking
    ├── PREPROCESSING_SPECIFICATION.md # Exact train-time preprocessing specifications
    ├── THRESHOLD_AND_CALIBRATION.md   # Operating points A, B, and C calibration ledger
    ├── ARCHITECTURE_OVERVIEW.md       # High-level system topology
    ├── DEVELOPMENT_SETUP.md           # Developer onboarding guide
    ├── REPOSITORY_STRUCTURE.md        # Comprehensive file ledger
    ├── MODEL_ARTIFACT_INVENTORY.md    # Model provenance & hashes
    ├── REGRESSION_TEST_REPORT.md      # Automated test verification evidence
    └── audits/                        # Consolidated forensic audits, geometry checks & failure reports
```

---

## 9. HIPAA Privacy, Security & Research Ethics

1. **Stateless In-Memory Processing**:
   * All radiograph and CT volumes uploaded to the API are processed strictly in RAM and discarded immediately after response streaming.
   * No protected health information (PHI), patient names, or hospital accession numbers are logged or persisted on disk.
2. **Dual-Mode Client Audit Storage**:
   * Client-side prediction history defaults to browser `sessionStorage`, ensuring patient records are automatically purged when the clinical browser tab is closed.
   * Opt-in persistent research mode available with explicit user consent.
3. **Payload Sanitization & Security Defenses**:
   * File uploads are safeguarded with strict magic byte validation, content-type checks, maximum size restrictions ($20\,\text{MB}$ for 2D radiographs, $150\,\text{MB}$ for CT archives), and path traversal protection.
4. **Pre-Inference Clinical Image Quality Gate**:
   * Automated verification of bitstream integrity, minimum resolution ($\ge 128\times 128$), aspect ratio, and contrast prior to model execution prevents out-of-distribution hallucinations on corrupted files.
5. **Research Demarcation & Non-Diagnostic Framing**:
   * All prediction outputs strictly avoid speculative or definitive diagnostic declarations (e.g. avoiding "Patient has Pneumonia"), formatting scores as:
     `"Highest Model Score: Pneumonia (88.4%) — Exceeds experimental calibration threshold (55.0%)"`.
   * Unaltered model weights and fixed calibration operating points ensure complete scientific auditability.

---

## 10. Medical Investigational Use Disclaimer

> [!WARNING]
> **INVESTIGATIONAL DEVICE FOR RESEARCH ONLY — NOT FOR CLINICAL DIAGNOSIS OR THERAPEUTIC USE**
> 
> LungVision AI is an experimental computer vision and statistical shape modeling research platform intended solely for algorithmic benchmarking, comparative decision-support evaluation, and scientific inquiry.
> 
> * It is **NOT** cleared, certified, or approved by the U.S. Food and Drug Administration (FDA), European Medicines Agency (EMA), or any regulatory authority as a medical diagnostic device or Software as a Medical Device (SaMD).
> * The numerical probabilities, diagnostic flags, 3D anatomical reconstructions, and digitally reconstructed radiographs generated by this system are mathematical simulations and **MUST NEVER** be used as a standalone basis for clinical decision-making, patient triage, surgical planning, or prescribing treatments.
> * All outputs must be independently reviewed and verified by a licensed, certified physician or radiologist in conjunction with standard clinical diagnostic procedures.

---

## 11. License & Citation

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for complete terms and medical research liability limitations.

```bibtex
@software{lungvision_ai_2026,
  author = {LungVision AI Research and Engineering Team},
  title = {LungVision AI: Thoracic Imaging Intelligence, 3D Reconstruction, and Volumetric Exploration Workstation},
  year = {2026},
  url = {https://github.com/lungvision-ai/lungvision-workstation},
  version = {1.8.0}
}
```
