# LungVision AI — Phase 8.4: Controlled Improvement Experiment Plan (Phase 9 Roadmap)

**Document:** `PHASE8_4_IMPROVEMENT_EXPERIMENT_PLAN.md`  
**Phase:** Phase 8.4 — Root-Cause Prediction Reliability Investigation  
**Date:** 2026-11-20  
**Repository:** https://github.com/Babul-Kumar/LungVision.git  
**Branch:** `phase8.4-prediction-reliability-investigation`  
**Status:** PROPOSED & CONTROLLED SPECIFICATION (ZERO EXPERIMENTS EXECUTED IN BASELINE AUDIT)  

---

## 1. Governance & Strict Non-Execution Statement

> [!IMPORTANT]
> **COMPLIANCE NOTICE:** In accordance with Phase 8.4 Non-Negotiable Constraints, **NO retraining, fine-tuning, or model optimization experiments were executed during this investigation.**  
> The baseline checkpoint `msd121_224_weighted_bce_direct.pth` (SHA-256: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`) remains 100% frozen and unaltered.  
> This document specifies the controlled, hypothesis-driven experimental design for Phase 9.

---

## 2. Experimental Hypotheses & Target Objectives

| Hypothesis ID | Proposed Intervention | Underlying Defect Addressed | Expected Measurable Outcome |
| :--- | :--- | :--- | :--- |
| **HYP-01** | Multi-Label Focal Loss ($\gamma = 2.0$) | Weighted BCE logit inflation & false positive surge | Reduce Brier score by $\ge 30\%$; cut Pneumonia FP by $\ge 40\%$. |
| **HYP-02** | Square-Root Inverse Weighting ($w_+ = \sqrt{(N-P)/P}$) | Extreme logit shift ($\Delta z > 3.0$) from naive linear ratio | Normalize probability calibration without sacrificing recall. |
| **HYP-03** | Soft Probabilistic Label Smoothing | Ground-truth ambiguity between "Infiltration" and "Pneumonia" | Improve Pneumonia precision from $4.54\% \to > 15\%$. |
| **HYP-04** | Aspect-Preserving Letterbox Preprocessing | CTR geometric distortion in direct $224 \times 224$ resize | Eliminate AP vs PA cardiomegaly sensitivity disparity ($31.0\% \to > 50\%$). |
| **HYP-05** | $512 \times 512$ Resolution Backbone (Swin-B / ConvNeXt) | Downsampling loss of subtle apical lines & reticular opacities | Boost Macro AUROC from $0.8197 \to \ge 0.840$. |

---

## 3. Detailed Experimental Protocols

### Experiment 1: Multi-Label Focal Loss vs Weighted BCE
- **Baseline:** $\mathcal{L}_{\text{WBCE}} = -\sum_k [w_+ y_k \ln \sigma(z_k) + (1 - y_k) \ln(1 - \sigma(z_k))]$
- **Intervention:** Asymmetric Focal Loss (ASL) or Multi-label Focal Loss:
  $$\mathcal{L}_{\text{Focal}} = -\sum_{k=1}^6 \Big[ \alpha_k (1 - p_k)^\gamma y_k \ln(p_k) + (1 - \alpha_k) p_k^\gamma (1 - y_k) \ln(1 - p_k) \Big]$$
  Where $\gamma = 2.0$ dynamically suppresses loss from easy negatives ($p_k < 0.10$), allowing the optimizer to focus exclusively on difficult border cases.
- **Evaluation Criteria:** Comparison of ECE (Expected Calibration Error) and F1 on validation split.

### Experiment 2: Square-Root Inverse Frequency Re-weighting
- **Baseline:** Linear ratio $w_+ = \frac{N - P}{P}$ (e.g. $w_+ \approx 77.4$ for pneumonia).
- **Intervention:** Damped square-root ratio:
  $$w_+^{\text{damped}} = \sqrt{\frac{N - P}{P}} \approx \sqrt{77.4} \approx 8.8$$
- **Expected Result:** Damps the logit shift from $\Delta z = \ln(77.4) \approx +4.35$ down to $\Delta z = \ln(8.8) \approx +2.17$, immediately improving precision.

### Experiment 3: Label Uncertainty Smoothing for Infiltration
- **Baseline:** NIH radiographs with `"Infiltration"` but lacking `"Pneumonia"` are treated as hard binary negatives ($y_{\text{pneu}} = 0$).
- **Intervention:** Map labels with co-occurring descriptive findings to probabilistic soft targets:
  $$y_{\text{pneu}} = 
  \begin{cases} 
  1.0, & \text{if explicitly labeled Pneumonia} \\
  0.40, & \text{if labeled Infiltration without Pneumonia} \\
  0.0, & \text{if labeled No Finding}
  \end{cases}$$
- **Loss:** Soft binary cross-entropy with Kullback-Leibler divergence regularization.

### Experiment 4: Geometric Letterbox Preprocessing
- **Baseline:** Direct bilinear resize to $224 \times 224$ (squashing).
- **Intervention:** Uniform aspect-ratio scaling with symmetric zero padding:
  $$S = 224, \quad s = \min(S/W, S/H), \quad \text{pad to } (224, 224)$$
- **Evaluation Criteria:** Verify that CTR is preserved within $\pm 0.5\%$ across all non-square radiograph aspect ratios.

---

## 4. Controlled Progression Gates for Phase 9

No proposed candidate model will be promoted to production without passing the following four validation gates:

| Validation Gate | Requirement | Baseline Reference |
| :--- | :--- | :--- |
| **Gate 1: Discrimination** | Held-out Test Macro AUROC $\ge 0.825$ | Baseline: $0.7824$ (Test), $0.8197$ (Val) |
| **Gate 2: Pneumonia Safety** | Held-out Pneumonia Sensitivity $\ge 50.0\%$ at $\ge 85.0\%$ Specificity | Baseline: $39.64\%$ at $81.55\%$ |
| **Gate 3: Calibration** | Expected Calibration Error (ECE-10) $\le 0.100$ across all 6 heads | Baseline: $0.168 - 0.341$ |
| **Gate 4: Runtime Budget** | CPU Inference Latency $\le 50.0\text{ ms}$ for $224 \times 224$ | Baseline: $24.8\text{ ms}$ |

---

## 5. Experimentation Summary

This experimental roadmap isolates the mathematical, architectural, and dataset root causes identified in Phase 8.4. Execution will proceed in dedicated, isolated git branches during Phase 9 with complete statistical logging.
