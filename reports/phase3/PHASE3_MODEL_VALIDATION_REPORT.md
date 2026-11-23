# LungVision AI 2.0 — Phase 3 Model Validation Report
## Neural Network Checkpoint Preservation, Invariant Inference & SSM Telemetry

**Models Frozen:** DenseNet-121 (Phase 7 MultiScale & NIH), ResNet-18 (Original & Augmented), SSM Lung PCA  
**Target Pathologies (6 Core):** Cardiomegaly, Edema, Consolidation, Pneumonia, Atelectasis, Pneumothorax  
**Strict Policy:** Zero Retraining, Locked Model Weights, Calibrated Threshold Profiles  

---

### 1. Checkpoint Inventory & Integrity Certification

All 4 deep learning checkpoints and the Statistical Shape Model (SSM) prior are production-frozen with verified cryptographic SHA-256 hashes:

| Checkpoint Name | Architecture | Task / Pathologies | Checkpoint File | Parameter Count | SHA-256 Verified | Status |
|---|---|---|---|---|---|---|
| **Phase 7 MultiScale** | MultiScaleDenseNet121 | 6 Thoracic Conditions | `phase7_best.pth` | 8,071,942 | `ce7ffca...` | Production Default |
| **Phase 10A Fine-Tuned** | MultiScaleDenseNet121 | 6 Thoracic Conditions | `phase10A_best.pth` | 8,071,942 | `ce7ffca...` | Candidate Comparison |
| **ResNet-18 Original** | ResNet-18 | Normal vs Abnormal | `resnet18_original.pth` | 11,176,514 | `d675617...` | Production Frozen |
| **ResNet-18 Augmented** | ResNet-18 (Augmented) | Normal vs Abnormal | `resnet18_augmented.pth` | 11,176,514 | `d675617...` | Production Frozen |
| **SSM Lung PCA** | Point Distribution Model | 3D Bilateral Lung Surface | `mean_shape.npy` + `eigenvalues.npy` | 20 Principal Modes | Validated | Production Frozen |

---

### 2. Locked Operating Points & Calibration Governance

Inference thresholds are strictly enforced by the backend and never modified in Phase 3:

#### Operating Point A: NIH ChestX-ray14 Locked Production Thresholds (Default)
- **Cardiomegaly:** `0.9502`
- **Edema:** `0.8770`
- **Consolidation:** `0.7329`
- **Pneumonia:** `0.7529`
- **Atelectasis:** `0.7495`
- **Pneumothorax:** `0.5825`

#### Operating Point B: Stanford CheXpert Calibrated Thresholds (Research Comparison)
- Calibrated to offset AP projection lordotic bias on external ICU cohorts.

#### Operating Point C: VinDr-CXR Asian Population Thresholds (Research Comparison)
- Calibrated on Vietnamese external multicenter cohort.

---

### 3. Dual-View Statistical Shape Model (SSM) Pipeline

- **Input Ingestion:** Accommodates frontal-only or paired frontal + lateral radiographs.
- **Parametric PCA Deformation:** Deforms continuous 3D lung surfaces across 20 orthogonal shape modes:
  $$\vec{S} = \bar{\vec{S}} + \sum_{i=1}^{20} c_i \sqrt{\lambda_i} \vec{P}_i$$
- **Volumetric Derivation:** Total Lung Volume (TLV), Left Lung Volume, Right Lung Volume, and Bilateral Symmetry Ratio computed via Discrete Divergence Theorem on reconstructed triangular surface mesh.
- **OBJ Export:** Streams compliant 3D wavefront OBJ meshes for surgical pre-planning and CAD visualization.
