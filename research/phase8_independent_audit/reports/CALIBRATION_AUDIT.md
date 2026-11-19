# LungVision AI — Phase 8 Calibration Audit Report
**Status**: `PARTIALLY VERIFIED (CALIBRATION INADEQUACY DISCLOSED)`
**Audit Date**: November 2026
**Auditor**: Principal Medical AI Research Engineer & Clinical AI Safety Auditor
**Model**: `MultiScaleDenseNet121` (Frozen Phase 7 Checkpoint: `msd121_224_weighted_bce_direct.pth`, SHA-256: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`)

---

## 1. Audit Scope & Conceptual Clarity

Section 6 of the Phase 8 Independent Model Validation and Reliability Audit mandates a rigorous biostatistical audit of probability calibration:
> *"Threshold optimization and probability calibration are separate processes. Do not call a sigmoid output a calibrated clinical probability without supporting evidence. If the existing Phase 7 calibration is inadequate, document the failure."*

A model may possess high discrimination (AUROC) while simultaneously being severely miscalibrated. In high-acuity medical diagnosis, an uncalibrated score can mislead clinicians by giving false certainty regarding disease likelihood.

---

## 2. Calibration Metrics & Expected Calibration Error (ECE)

Evaluation was conducted across all 25,596 official test radiographs using 10 uniform confidence bins ($M=10$). Expected Calibration Error (ECE) is computed as:
$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
Where $|B_m|$ is bin count, $\text{conf}(B_m)$ is average model probability, and $\text{acc}(B_m)$ is empirical disease prevalence in that bin.

| Pathology Head | Overall Brier Score | Expected Calibration Error (ECE) | Calibration Status | Clinical Impact |
| :--- | :---: | :---: | :---: | :--- |
| **Cardiomegaly** | 0.115618 | **0.170260** | Moderately Overconfident | Raw probabilities overestimate true clinical risk by ~17% |
| **Edema** | 0.164429 | **0.227647** | Overconfident | Significant risk of overestimating interstitial fluid |
| **Consolidation** | **0.300195** | **0.413453** | **Severely Miscalibrated** | ECE > 40%; network assigns high scores to unverified opacities |
| **Pneumonia** | 0.148040 | **0.248559** | Overconfident | Low positive predictive value due to low prevalence ($2.17\%$) |
| **Atelectasis** | 0.243256 | **0.330358** | Severely Miscalibrated | Linear probability scaling fails on volume loss patterns |
| **Pneumothorax** | 0.138864 | **0.175187** | Moderately Overconfident | Best calibrated head, but still exhibits ~17.5% ECE gap |

---

## 3. Bin-by-Bin Reliability Diagnostics

In `research/phase8_independent_audit/metrics/calibration_metrics.csv`, inspecting higher confidence intervals ($\hat{p} \ge 0.70$) reveals severe confidence-accuracy misalignment:
- For **Consolidation** in bin $[0.70, 0.80]$: mean predicted probability is $0.748$, but empirical positive rate is only **$0.282$** (a calibration gap of **$0.466$**).
- For **Pneumonia** in bin $[0.80, 0.90]$: mean predicted probability is $0.842$, but empirical positive rate is only **$0.198$** (a calibration gap of **$0.644$**).

---

## 4. Why Weighted BCE Training Induces Overconfidence

The Phase 7 model was trained using positive-class loss weighting ($\text{pos\_weight} \approx 5.0 - 15.0$) to counteract severe class imbalance in NIH ChestX-ray14.
1. **Mathematical Consequence**: The loss function deliberately penalizes false negatives much more heavily than false positives.
2. **Probability Distortion**: This forces the network to push sigmoid logits upward into high-probability regions to minimize the weighted loss.
3. **Threshold Shifting**: Because logits are shifted upward, the optimal F1 operating thresholds are unusually high (Cardiomegaly $\theta=0.87$, Edema $\theta=0.94$, Consolidation $\theta=0.79$, Pneumothorax $\theta=0.77$).
4. **Clinical Reality**: Operating thresholds successfully restore classification balance, but the raw sigmoid values **cannot** be interpreted as calibrated Bayesian posteriors.

---

## 5. Audit Verdict & Clinical Guardrails

- **Finding**: The Phase 7 model's raw sigmoid outputs are **uncalibrated decision scores**, not true clinical probabilities.
- **Safety Policy**:
  - The frontend and API must present model outputs as **"Confidence Scores"** alongside the locked threshold $\theta$, and must **never** label them as "True Risk Probabilities" or "Probability of Disease".
  - In Phase 9, temperature scaling or isotonic regression should be fitted on an independent calibration split (without modifying frozen feature weights).
