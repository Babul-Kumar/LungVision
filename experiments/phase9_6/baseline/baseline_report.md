# LUNGVISION AI — PHASE 9.6 BASELINE AUDIT REPORT

**Date:** 2026-11-21 01:41:17 UTC  
**Auditor:** Senior Computer Vision Research Engineer & Independent ML Auditor  
**Primary Checkpoint:** `C:\Users\babul\Desktop\computer vision\models\multiscale_densenet121\msd121_224_weighted_bce_direct.pth`  
**Cryptographic Hash (SHA-256):** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`  
**Architecture:** `Phase7MultiScaleDenseNet121` (8,071,942 parameters; frozen)  

---

### 1. REPOSITORY & EXPERIMENTAL CONTEXT
- **Target Branch:** `phase9-external-error-analysis`
- **Baseline Commit Reference:** `3328c8f` (Phase 9.5 external calibration & domain shift completion)
- **Model Configuration:** 6 independent sigmoid heads, weighted binary cross-entropy, ImageNet direct bilinear 224x224 normalization.
- **External Evaluation Cohort:** Stanford CheXpert Official Validation Cohort (202 frontal radiographs from 200 patients; 32 lateral views excluded).
- **Label Provenance:** 3-board-certified-radiologist consensus; strictly binary ground truth (0 uncertain labels).

### 2. BASELINE EXTERNAL DISCRIMINATION METRICS (CHEXPERT N=202)
- **Cardiomegaly:** AUROC = **0.8028**, AUPRC = **0.6640** (Pos: 66, Neg: 136, Prev: 32.7%)
- **Edema:** AUROC = **0.7371**, AUPRC = **0.5285** (Pos: 42, Neg: 160, Prev: 20.8%)
- **Consolidation:** AUROC = **0.8028**, AUPRC = **0.4261** (Pos: 32, Neg: 170, Prev: 15.8%)
- **Pneumonia:** AUROC = **0.5348**, AUPRC = **0.0769** (Pos: 8, Neg: 194, Prev: 3.96%)
- **Atelectasis:** AUROC = **0.6925**, AUPRC = **0.5494** (Pos: 75, Neg: 127, Prev: 37.1%)
- **Pneumothorax:** AUROC = **0.6132**, AUPRC = **0.0586** (Pos: 7, Neg: 195, Prev: 3.47%)
- **Macro Average:** AUROC = **0.6972**, AUPRC = **0.3839**

### 3. BASELINE LIMITATIONS
- Severe class imbalance on external test set (Pneumonia $N=8$, Pneumothorax $N=7$).
- High baseline prevalence on Cardiomegaly (32.7%) vs. NIH training domain (2.0%) creates substantial prior shift.
- Model discrimination on Pneumonia is barely above chance (AUROC 0.5348).
