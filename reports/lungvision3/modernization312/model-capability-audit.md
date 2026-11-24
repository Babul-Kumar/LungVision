# LUNGVISION AI 3.1.2 — MODEL CAPABILITY AUDIT REPORT
**Target Release:** 3.1.2  
**Audit Date:** 2026-11-24  
**Audit Status:** COMPLETE — ROOT CAUSE IDENTIFIED & VERIFIED ON DISK  
**Branch:** `feature/lungvision-ai-3.1.2-model-capability-consensus`

---

## 1. EXECUTIVE SUMMARY

An exhaustive hardware, checkpoint, and code-level investigation of the neural network checkpoints loaded in LungVision AI was conducted to resolve the defect where the Chest X-ray Analysis interface displayed 14 pathology rows, 8 of which showed `Not Evaluated` (`"requires extended classifier"`).

### Core Findings
1. **Physical Model Inventory:** There are exactly five (5) active neural network checkpoints on disk.
2. **Multi-Label Classifiers (3 models):**
   - `phase10A_best.pth` (MultiScaleDenseNet121, 6 classification heads)
   - `msd121_224_weighted_bce_direct.pth` (MultiScaleDenseNet121, 6 classification heads)
   - `densenet121_nih_best.pth` (DenseNet121, linear classifier `[6, 1024]`)
   - **Supported Pathology Set:** Exactly 6 diseases:
     `['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax']`.
   - **Zero (0)** models evaluate the remaining 8 NIH ChestX-ray14 categories (`Infiltration`, `Effusion`, `Nodule`, `Mass`, `Emphysema`, `Fibrosis`, `Pleural_Thickening`, `Hernia`).
3. **Binary Screening Models (2 models):**
   - `original_resnet18.pth` (ResNet18, fc layer `[1, 512]`, task: Normal vs Abnormal)
   - `blur_augmented_resnet18.pth` (ResNet18, fc layer `[1, 512]`, task: Normal vs Abnormal)
   - These are binary screening models and have no per-pathology output heads.
4. **Root Cause of Defect:**
   - `backend/app/services/consensus_engine.py` contained a hardcoded loop over `CANONICAL_14_DISEASES`. When `len(eligible_models) == 0`, it synthetically injected a `DiseaseConsensusItem` with `consensus_status="NOT_EVALUATED"`.
   - `frontend/src/features/xray/components/ConsensusMatrixView.tsx` looped over `CANONICAL_14_DISEASES`, rendering 8 rows as `Not Evaluated` with caption `"Requires extended 14-disease classifier"`.
   - This violated the core medical imaging principle: *"If a model cannot genuinely evaluate a disease, that disease must not appear as an evaluated finding. If no eligible model supports it, exclude it from the standard prediction interface. Never manufacture a prediction to fill an empty row."*

---

## 2. VERIFIED DISK CHECKPOINT AUDIT

Each checkpoint was inspected directly using Python and PyTorch state dictionary analysis:

| Model ID | Checkpoint Path | Architecture | Output Layer Shape | Verified Labels | Capability Classification |
|---|---|---|---|---|---|
| `lungvision_phase10a_msd121_224_direct` | `models/multiscale_densenet121/phase10A_best.pth` | MultiScaleDenseNet121 | 6 heads: `heads.0`..`heads.5` (`[1, 512]`) | `['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax']` | `MULTILABEL_DISEASE_CLASSIFIER` |
| `lungvision_phase7_msd121_224_direct` | `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth` | MultiScaleDenseNet121 | 6 heads: `heads.0`..`heads.5` (`[1, 512]`) | `['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax']` | `MULTILABEL_DISEASE_CLASSIFIER` |
| `densenet121_nih_6disease` | `models/densenet121/densenet121_nih_best.pth` | DenseNet121 | `classifier.weight`: `[6, 1024]` | `['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax']` | `MULTILABEL_DISEASE_CLASSIFIER` |
| `original_resnet18` | `models/resnet18/original_resnet18.pth` | ResNet18 | `fc.weight`: `[1, 512]` | `{0: 'Normal', 1: 'Abnormal'}` | `BINARY_NORMAL_ABNORMAL_CLASSIFIER` |
| `blur_augmented_resnet18` | `models/resnet18/blur_augmented_resnet18.pth` | ResNet18 | `fc.weight`: `[1, 512]` | `{0: 'Normal', 1: 'Abnormal'}` | `BINARY_NORMAL_ABNORMAL_CLASSIFIER` |

### Cryptographic SHA-256 Digest Verification
- `phase10A_best.pth`: `cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e` (VERIFIED)
- `msd121_224_weighted_bce_direct.pth`: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` (VERIFIED)
- `densenet121_nih_best.pth`: `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af` (VERIFIED)
- `original_resnet18.pth`: `a293bd9e441b2713e62b7de208611bf7cc97676ea1291ce2818ff3a497528b2f` (VERIFIED)
- `blur_augmented_resnet18.pth`: `7d8634454d1ac0dfa2c2dbc8d0b08155512fb52b65c9db5a9171a5b59c7d3f24` (VERIFIED)

---

## 3. DISEASE TAXONOMY RECONCILIATION

### 3.1 Evaluated Pathology Set (Supported by Model Capabilities)
The union of labels evaluated by all registered, eligible disease classifiers is:
1. **Cardiomegaly** (Cardiac enlargement, CTR > 0.50)
2. **Edema** (Pulmonary alveolar / interstitial fluid)
3. **Consolidation** (Alveolar opacification / exudate)
4. **Pneumonia** (Infectious parenchymal consolidation)
5. **Atelectasis** (Lung segment collapse / volume loss)
6. **Pneumothorax** (Pleural air accumulation)

Total Evaluated Pathologies = **6**.

### 3.2 Excluded Capabilities (Unsupported in Loaded Checkpoints)
The following 8 NIH ChestX-ray14 categories have zero corresponding output heads in any loaded model checkpoint:
1. **Infiltration**
2. **Effusion**
3. **Nodule**
4. **Mass**
5. **Emphysema**
6. **Fibrosis**
7. **Pleural_Thickening**
8. **Hernia**

**Governance Decision:** These 8 categories must be excluded from the standard results panel. They must not appear as empty rows, `Not Evaluated` placeholders, or simulated negative predictions. They are formally documented in the API response under `excluded_capabilities` for audit transparency.

---

## 4. CONSENSUS ENGINE MATHEMATICAL SPECIFICATION

### 4.1 Eligibility Rules
For each pathology $d$:
$$\text{EligibleModels}(d) = \{ m \in \text{ActiveModels} \mid \text{status}(m) = \text{SUCCESS} \land \text{model\_type}(m) = \text{MULTILABEL\_DISEASE\_CLASSIFIER} \land d \in \text{supported\_diseases}(m) \}$$

- Binary models (`original_resnet18`, `blur_augmented_resnet18`) are **strictly excluded** from $\text{EligibleModels}(d)$.
- Failed models ($\text{status} = \text{FAILED}$) are **strictly excluded**.
- Unsupported pathologies have $|\text{EligibleModels}(d)| = 0$ and are **never added** to the consensus matrix.

### 4.2 Agreement Calculation
For each evaluated pathology $d$ where $N_d = |\text{EligibleModels}(d)| > 0$:
$$\text{Agreement}(d) = \frac{\sum_{m \in \text{EligibleModels}(d)} \mathbb{I}[p_{m, d} \ge \tau_{m, d}]}{N_d}$$
$$\text{MeanActivation}(d) = \frac{1}{N_d} \sum_{m \in \text{EligibleModels}(d)} p_{m, d}$$

### 4.3 Classification Status Tiers
- **PRIMARY_CONSENSUS:** $\text{Agreement}(d) \ge 0.66$ (at least 2 of 3 models agree positive)
- **CONCURRENCE_NEGATIVE:** $\text{Agreement}(d) = 0.0$ (0 of $N_d$ models flag positive)
- **ADDITIONAL_FINDINGS:** $0.0 < \text{Agreement}(d) < 0.66$ AND at least one model has $p_{m, d} \ge 0.60$
- **DISAGREEMENT:** $0.0 < \text{Agreement}(d) < 0.66$ with low margin or sub-0.60 split

---

## 5. REMEDIATION PLAN

1. **Model Registry & Governance (`backend/app/core/model_registry.py`, `backend/app/services/registry_service.py`):**
   - Add `model_type` and `is_consensus_eligible` attributes.
   - Implement `get_supported_diseases()` dynamically returning the union of verified labels.
2. **Consensus Engine (`backend/app/services/consensus_engine.py`):**
   - Iterate only over supported diseases.
   - Eliminate synthetic `NOT_EVALUATED` item generation.
   - Correct denominator and narrative text.
3. **API Contracts (`backend/app/schemas/xray.py`):**
   - Add `evaluated_diseases: List[str]` and `excluded_capabilities: List[Dict[str, str]]`.
4. **Frontend Workstation (`ConsensusMatrixView.tsx`, `XrayPage.tsx`):**
   - Update header to `Multi-Model Chest X-ray Screening Results`.
   - Update grid header to `Evaluated Thoracic Pathology Results`.
   - Map dynamically over evaluated diseases.
   - Remove `Not Evaluated` UI elements and badges.
5. **Automated Testing:**
   - Update `test_model_orchestrator.py` to assert that only supported diseases appear in `consensus_matrix` and none have `NOT_EVALUATED`.
