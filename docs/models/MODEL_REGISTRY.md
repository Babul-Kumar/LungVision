# LUNGVISION AI 3.1 — MODEL REGISTRY SPECIFICATION

**Release:** LungVision AI 3.1.0  
**Status:** Certified Canonical Documentation  
**Governance:** Non-Negotiable Rule 1.1 (Zero Model Retraining / Locked Checkpoints)  

---

## 1. LOCKED CHECKPOINT REGISTRY & CRYPTOGRAPHIC VERIFICATION

Every neural network model deployed in LungVision AI 3.1 is verified against an immutable cryptographic SHA-256 digest:

| Model ID | Display Name | Architecture | Parameters | Target Tasks | Checkpoint Path | Verified SHA-256 Digest |
|---|---|---|---|---|---|---|
| `lungvision_phase7_msd121_224_direct` | Phase 7 MultiScale | MultiScaleDenseNet121 | 8.07M | 6 Core Thoracic Diseases | `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth` | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` |
| `lungvision_phase10a_msd121_224_direct` | Phase 10A MultiScale | MultiScaleDenseNet121 | 8.07M | High-Sensitivity Emergency Screen | `models/multiscale_densenet121/phase10A_best.pth` | `cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e` |
| `densenet121_nih_6disease` | DenseNet121 NIH Reference | DenseNet121 | 6.96M | 14-Disease Standard Reference | `models/densenet121/densenet121_nih_best.pth` | `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af` |
| `original_resnet18` | Original ResNet18 | ResNet-18 | 11.18M | Normal vs Abnormal Triage | `models/resnet18/original_resnet18.pth` | `b7a0fba75496a75f8582725fa58097b8979c323f46f4eb272d3e91d8e1c6670a` |
| `blur_augmented_resnet18` | Blur-Augmented ResNet18 | ResNet-18 | 11.18M | Motion-Robust Normal/Abnormal | `models/resnet18/blur_augmented_resnet18.pth` | `3c31828f729ae5534c5689844f2bb73cbb7b95a8947fcf64ea1525a81ca4daeb` |
| `dual_view_shape_predictor_best` | Dual-View Shape Predictor v1 | Heteroscedastic MLP | 1.45M | 20 PCA Shape Modes (SSM) | `models/ssm_reconstruction/dual_view_shape_predictor_best.pth` | `44a7ea7f2471131a130288ca95911e7204aaa31e79b264ee06f80423ff92740b` |
| `dual_view_shape_predictor_v2_best` | Dual-View Shape Predictor v2 | Residual Shape Predictor | 1.82M | 20 PCA Modes with Uncertainty | `models/ssm_reconstruction/dual_view_shape_predictor_v2_best.pth` | `dd592d21d3d9f68587a88184b1f9275089fc037dbafff5e9e6c5a0114b5be413` |

---

## 2. OPERATING POINT PROFILES

### Operating Point A (Locked Production Baseline)
- **Target:** Balanced F1-optimal triage calibrated on NIH ChestX-ray14 validation partition.
- **Enforcement:** Default threshold profile enforced on `/api/v1/xray/predict` and `/api/v1/xray/orchestrated-inference`.
- **Thresholds:**
  - Cardiomegaly: `0.9502`
  - Edema: `0.8770`
  - Consolidation: `0.7329`
  - Pneumonia: `0.7529`
  - Atelectasis: `0.7495`
  - Pneumothorax: `0.5825`

### Operating Point B (Stanford CheXpert External Cohort)
- **Target:** External institutional domain-shift adaptation (AP portable radiographs, ICU populations).
- **Enforcement:** Research comparison mode.

### Operating Point C (High-Sensitivity Screening Triage)
- **Target:** Rule-out screening targeting ≥ 80% sensitivity across critical acute presentations.
