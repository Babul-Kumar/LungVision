# PHASE 9 — Loss Function Comparison Report

**Project:** LungVision AI — Chest X-Ray Disease Classification  
**Phase:** 9.4 — Loss Function Experiments  
**Frozen Baseline:** `msd121_224_weighted_bce_direct.pth`  
**SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`  
**Date:** 2026-11-19  
**Author:** Phase 9 Deep Learning Team

---

## 1. Executive Summary

The LungVision Phase 7 model was trained using **Weighted Binary Cross-Entropy (BCE)** loss with per-class positive weights derived from NIH ChestX-ray14 class imbalance ratios. While this achieved a macro AUROC of **0.8197**, Phase 8.4 audit identified specific weaknesses:

- Pneumonia sensitivity: **64.3%** (clinically suboptimal)
- Pneumonia ECE: **0.214** (poorly calibrated)
- Root cause analysis (Phase 9.1): direct bilinear resize causes **21.9% area distortion** in standard 14×17 chest X-ray films

Phase 9.4 proposes two alternative loss functions — **Asymmetric Loss (ASL)** and **Focal Loss** — trained with letterbox preprocessing, to address these weaknesses. This document provides mathematical foundations, known issues, hypotheses, and a decision framework for experiment selection.

> [!IMPORTANT]
> EXP_001 (Weighted BCE) is **FROZEN**. The checkpoint IS the Phase 7 result. It must never be retrained. Its SHA-256 must remain unchanged throughout the entire Phase 9 lifecycle.

---

## 2. Prerequisite: Letterbox Preprocessing (Phase 9.1 Finding)

EXP_002 and EXP_003 **require retraining** with letterbox-bilinear preprocessing.

### Why letterbox is required

Standard PA chest radiographs are captured on 14×17 inch film (aspect ratio ≈ 0.824). Resizing directly to 224×224 squares introduces **21.9% horizontal compression** of anatomy:

```
Distortion = (224/224) / (14/17) - 1 = 1/0.824 - 1 ≈ +21.4% area ratio error
```

Specifically for structures:
- Cardiac silhouette appears narrowed (bias against Cardiomegaly detection)
- Costophrenic angles distorted (bias against Pneumothorax)
- Consolidation and infiltrate patterns geometrically warped

**Letterbox-bilinear** (Variant B, Phase 9.1) preserves aspect ratio by padding with zero values, ensuring the content region accurately represents the original anatomy.

> [!NOTE]
> EXP_001 (the Phase 7 frozen baseline) used `direct_bilinear` preprocessing. Any fair comparison between EXP_001 and EXP_002/EXP_003 must account for this preprocessing difference — improvements may be partly attributable to letterboxing rather than the loss function alone.

---

## 3. Loss Function Formulations

### 3.1 Phase 7 Baseline — Weighted Binary Cross-Entropy (WeightedBCE)

**Mathematical formulation:**

For a single sample with label $y \in \{0, 1\}$ and logit $z$ (sigmoid output $\hat{p} = \sigma(z)$):

$$\mathcal{L}_\text{wBCE}(y, z) = -\left[ w_+ \cdot y \cdot \log \sigma(z) + (1-y) \cdot \log(1 - \sigma(z)) \right]$$

where $w_+ = \frac{N_\text{neg}}{N_\text{pos}}$ is the per-class positive weight.

**Per-class positive weights (EXP_001):**

| Class         | $N_\text{pos}$ | $N_\text{neg}$ | $w_+$  |
|---------------|----------------|----------------|--------|
| Cardiomegaly  | 2,772          | 109,232        | **39.4** |
| Edema         | 2,303          | 109,901        | **47.7** |
| Consolidation | 4,667          | 107,204        | **23.0** |
| Pneumonia     | 1,431          | 110,769        | **77.4** |
| Atelectasis   | 11,559         | 100,641        |  **8.7** |
| Pneumothorax  | 5,302          | 106,898        | **20.1** |

**Known Issue — Logit Shift (Pneumonia):**

Positive weighting introduces a systematic **logit bias**. For Pneumonia ($w_+ = 77.4$):

$$\Delta z = +\ln(w_+) = \ln(77.4) \approx +4.35 \text{ nats}$$

This means the model's decision boundary is artificially shifted toward positives. At inference, raw sigmoid outputs are interpreted directly — the threshold of 0.5 no longer corresponds to the optimal operating point. The model over-predicts Pneumonia (high false-positive rate) while still missing low-contrast infiltrates (high false-negative rate), resulting in poorly calibrated probabilities (ECE = 0.214).

**Additional known issues:**
- Treats all false positives and all false negatives equally within each class
- Does not differentiate between easy negatives (confident correct predictions) and hard negatives
- Large $w_+$ values amplify gradient noise from mislabelled positives

---

### 3.2 EXP_002 — Asymmetric Loss (ASL)

**Reference:** Ridnik et al. (2021) *"Asymmetric Loss For Multi-Label Classification"*. ICCV 2021. arXiv:2009.14119

**Mathematical formulation:**

$$\mathcal{L}_\text{ASL}(y, \hat{p}) = \begin{cases}
  (1 - \hat{p})^{\gamma_+} \log(\hat{p})            & \text{if } y = 1 \quad \text{(positive term)} \\
  (\hat{p}_m)^{\gamma_-}   \log(1 - \hat{p}_m)      & \text{if } y = 0 \quad \text{(negative term)}
\end{cases}$$

where $\hat{p}_m = \max(\hat{p} - \text{clip}, 0)$ applies a probability margin to the negative term.

**EXP_002 parameters:**
- $\gamma_- = 4.0$: Strong suppression of easy negatives (high-confidence correct rejections contribute negligible gradient)
- $\gamma_+ = 0.0$: Positive samples are **not** down-weighted — full gradient from all positives
- `clip = 0.05`: Probabilities below 0.05 are shifted to 0 before computing the negative loss, completely ignoring very confident negative predictions

**Why ASL addresses the WeightedBCE false-positive problem:**

In highly imbalanced multi-label settings, the model is overwhelmed by easy negatives (images with no disease). These easy negatives contribute disproportionate gradient that pushes logits toward zero. WeightedBCE compensates by multiplying positive loss by $w_+$, but this introduces the logit-shift problem above.

ASL instead **asymmetrically down-weights easy negatives** via $\gamma_- > \gamma_+$:

```
Easy negative: p̂ ≈ 0.02 → p̂^4 ≈ 1.6×10⁻⁷ → near-zero gradient contribution
Hard negative: p̂ ≈ 0.3  → p̂^4 ≈ 0.0081   → retained gradient
```

This eliminates the need for explicit class weights while maintaining focus on difficult samples.

**Expected behaviour:**
- Reduction in false-positive rate (fewer noise predictions)
- Maintained or improved sensitivity on hard positives
- More calibrated probabilities (no logit shift)
- Higher F1 scores on rare classes (Pneumonia, Cardiomegaly)

---

### 3.3 EXP_003 — Focal Loss (FL)

**Reference:** Lin et al. (2017) *"Focal Loss for Dense Object Detection"*. ICCV 2017. arXiv:1708.02002

**Mathematical formulation:**

$$\mathcal{L}_\text{FL}(y, \hat{p}) = -\alpha_t \cdot (1 - \hat{p}_t)^{\gamma} \cdot \log(\hat{p}_t)$$

where:
- $\hat{p}_t = \hat{p}$ if $y = 1$, else $1 - \hat{p}$
- $\alpha_t = \alpha$ if $y = 1$, else $1 - \alpha$
- $(1 - \hat{p}_t)^\gamma$ is the **modulating factor** that down-weights well-classified examples

**EXP_003 parameters (standard RetinaNet defaults):**
- $\alpha = 0.25$: balancing factor (mild emphasis on positives)
- $\gamma = 2.0$: focusing parameter

**How the modulating factor works:**

| $\hat{p}_t$ (correctness confidence) | $(1-\hat{p}_t)^\gamma$ at $\gamma=2$ | Gradient scaled by |
|--------------------------------------|---------------------------------------|--------------------|
| 0.95 (easy, correct)                | 0.0025                                | ~400× reduction    |
| 0.70 (moderate)                     | 0.09                                  | ~11× reduction     |
| 0.30 (hard)                         | 0.49                                  | ~2× reduction      |
| 0.05 (very hard)                    | 0.9025                                | ≈1× (no scaling)   |

**FL vs ASL tradeoffs:**

| Property               | Focal Loss        | Asymmetric Loss        |
|------------------------|-------------------|------------------------|
| Symmetry               | Symmetric ($\gamma_+ = \gamma_-$) | Asymmetric |
| Positive handling      | Down-weighted by $(1-p)^\gamma$ | Full gradient ($\gamma_+=0$) |
| Negative handling      | Down-weighted by $p^\gamma$ | Harder down-weighting + clip |
| Class balancing        | Via $\alpha$     | Via asymmetry itself   |
| False positive control | Moderate          | Stronger               |
| Hyperparameter tuning  | 2 params          | 3 params               |
| Medical imaging use    | Established       | SOTA in multi-label    |

> [!TIP]
> ASL is generally expected to outperform FL on multi-label medical imaging tasks (see Ridnik et al. Table 1). However, FL's symmetric formulation makes it easier to reason about and debug during training.

---

### 3.4 Class-Balanced Loss (Reference Only)

**Reference:** Cui et al. (2019) *"Class-Balanced Loss Based on Effective Number of Samples"*. CVPR 2019.

**Effective Number Theory:**

Rather than weighting by the inverse of class frequency, Cui et al. propose weighting by the **effective number** of samples:

$$E_n = \frac{1 - \beta^n}{1 - \beta}, \quad \beta = \frac{N-1}{N}$$

The class-balanced weight is:

$$w_i = \frac{1}{E_{n_i}} = \frac{1 - \beta}{1 - \beta^{n_i}}$$

**Key insight:** As $n \to \infty$, $E_n \to N$, recovering the uniform weighting. As $n \to 0$, $E_n \to 1$, giving maximum weight. The effective number accounts for the diminishing marginal return of additional samples due to data overlap.

**Status:** Not proposed as a Phase 9 experiment (complexity vs expected gain). Included as reference for future Phase 10 considerations.

---

## 4. Experiment Hypotheses

### EXP_001 (WeightedBCE) — COMPLETED
**Hypothesis (confirmed):** Weighted BCE achieves baseline multi-label performance with macro AUROC 0.819. Known Pneumonia sensitivity deficit (64.3%) and calibration error (ECE 0.214) are attributed to logit shift and direct bilinear preprocessing distortion.

### EXP_002 (Asymmetric Loss)
**Hypothesis:** ASL with letterbox preprocessing should:
- ✅ **Improve:** Pneumonia sensitivity (target: >69.3%, i.e., +5pp from baseline)
- ✅ **Improve:** Precision on Pneumonia, Cardiomegaly (fewer false positives)
- ✅ **Improve:** Calibration (lower ECE, no logit-shift effect)
- ✅ **Maintain or improve:** Cardiomegaly, Edema AUROC
- ⚠️ **May regress:** Atelectasis AUROC (high-prevalence class benefits most from explicit weighting)
- ⚠️ **May regress:** Specificity on some classes if sensitivity improves

**Risk:** ASL is sensitive to the `clip` hyperparameter. Clip too large → loss too sparse. Clip too small → reverts to symmetric FL. `clip=0.05` is the Ridnik et al. recommendation for multi-label classification.

### EXP_003 (Focal Loss)
**Hypothesis:** FL with letterbox preprocessing should:
- ✅ **Improve:** Relative sensitivity on hard, rare classes (Pneumonia, Cardiomegaly)
- ✅ **Improve:** Macro AUROC (better focus on hard examples)
- ⚠️ **May be worse than ASL:** Positive down-weighting ($\gamma_+ = 2$) is not ideal when positives are already rare
- ⚠️ **May regress:** Atelectasis or Edema AUROC (symmetric focus can harm well-learning classes)

---

## 5. Reproducibility

### Environment

| Component          | Version |
|--------------------|---------|
| Python             | 3.11    |
| PyTorch            | 2.1.0   |
| torchvision        | 0.16.0  |
| scikit-learn       | 1.3.2   |
| numpy              | 1.26.0  |
| Pillow             | 10.1.0  |

### Exact Seeds and Config

All experiments use `random_seed=42`. The following operations must be seeded identically:
```python
import random, numpy as np, torch

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

### Dataset Split
- Use identical train/val/test splits as Phase 7 (official NIH ChestX-ray14 split)
- Test set: **never used for any training or calibration decision**
- Val set: used for early stopping and calibration fitting only

---

## 6. Decision Framework: Replacing the Baseline

> [!WARNING]
> The frozen Phase 7 baseline checkpoint must not be replaced unless ALL of the following criteria are met.

### Primary Criteria (ALL required)

| Criterion | Threshold | Rationale |
|-----------|-----------|-----------|
| No AUROC regression | No class drops > 0.02 | Prevents silent performance degradation |
| Pneumonia sensitivity | Improves by > 5pp absolute | Primary clinical safety target |
| Pneumonia sensitivity floor | ≥ 75% | Minimum clinically acceptable |
| Macro AUROC | Does not decrease | Ensures overall system quality |

### Secondary Criteria (supporting evidence)

| Criterion | Target | Rationale |
|-----------|--------|-----------|
| Pneumonia ECE | < 0.15 (from 0.214) | Calibration improvement |
| Macro ECE | < 0.10 (from 0.121) | Overall calibration |
| Pneumonia Brier score | Improvement | Probabilistic accuracy |
| Independent validation | Required | Prevents test-set leakage |

### Process

```
EXP_002 or EXP_003 completes training
         ↓
Run Phase9ModelComparison.compare_against_baseline()
         ↓
     REJECTED? → Archive, do not deploy
     ELIGIBLE? → Proceed to independent validation
  INCONCLUSIVE? → Review per-class table, consider threshold tuning
         ↓
Independent validation on held-out cohort
         ↓
Clinical review (sensitivity/specificity tradeoff sign-off)
         ↓
Production promotion (requires coordinator approval)
```

---

## 7. Notes on Library Versions for ASL and FL

### Asymmetric Loss
No standard PyTorch implementation — use the reference implementation from:
- Repository: https://github.com/Alibaba-MIIL/ASL
- File: `src/loss_functions/losses.py`, class `AsymmetricLossOptimized`

### Focal Loss
Available in `torchvision.ops.sigmoid_focal_loss` (torchvision ≥ 0.9):
```python
from torchvision.ops import sigmoid_focal_loss
loss = sigmoid_focal_loss(inputs=logits, targets=labels, alpha=0.25, gamma=2.0, reduction='mean')
```

---

*Report generated by Phase 9 Deep Learning Team — LungVision AI*  
*Do not modify the frozen baseline checkpoint or its SHA-256 hash.*
