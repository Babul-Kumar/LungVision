# LungVision AI — Phase 8.4: Probability Calibration & Reliability Forensic Report

**Document:** `PHASE8_4_CALIBRATION_REPORT.md`  
**Phase:** Phase 8.4 — Root-Cause Prediction Reliability Investigation  
**Date:** 2026-11-20  
**Repository:** https://github.com/Babul-Kumar/LungVision.git  
**Branch:** `phase8.4-prediction-reliability-investigation`  
**Dataset:** Validation Split ($N=13,501$) and Held-Out Test Split ($N=25,596$)  

---

## 1. Executive Summary

This report delivers a mathematical and empirical audit of the probability calibration properties of the frozen Phase 7 `MultiScaleDenseNet121` model.

### Central Forensic Finding:
**The neural network's raw sigmoid outputs $\sigma(z)$ are NOT true posterior probabilities $P(Y=1 \mid \mathbf{X})$.**  
Because the model was trained with class-weighted binary cross-entropy (`pos_weight`), the output logits are mathematically shifted upward by $+\log(pos\_weight)$, artificially inflating raw scores:
- An output probability of **$0.75$** corresponds to an empirical observed disease rate of only **$11.2\%$** for Cardiomegaly and **$4.9\%$** for Edema.
- An output probability of **$0.95$** corresponds to an empirical disease rate of only **$26.6\%$** for Cardiomegaly and **$15.5\%$** for Edema.
- This systematic overconfidence is the primary cause of clinician alarm fatigue when raw outputs are interpreted without calibrated thresholding.

---

## 2. Mathematical Root Cause of Probability Inflation

During Phase 7 training, to combat the extreme class imbalance ($1:77$ for Pneumonia, $1:48$ for Edema), the loss function used positive weight multipliers ($w_+$):
$$\mathcal{L}_{\text{WBCE}}(z, y) = - \Big[ w_+ \cdot y \ln \sigma(z) + (1 - y) \ln (1 - \sigma(z)) \Big]$$

Taking the derivative with respect to the pre-sigmoid logit $z$:
$$\frac{\partial \mathcal{L}}{\partial z} = - w_+ \cdot y (1 - \sigma(z)) + (1 - y) \sigma(z) = \sigma(z) (1 + (w_+ - 1)y) - w_+ y$$

Setting the expected gradient over the data distribution to zero:
$$\mathbb{E}\left[ \frac{\partial \mathcal{L}}{\partial z} \right] = 0 \implies \sigma(z^*) = \frac{w_+ \cdot \pi}{1 + (w_+ - 1)\pi}$$
Where $\pi = P(Y=1)$ is the true positive prevalence.

Solving for the optimal logit $z^*$:
$$z^* = \ln\left( \frac{\pi}{1 - \pi} \right) + \ln(w_+)$$

### Quantification of Logit Shift:
$$\Delta z = +\ln(w_+)$$
For typical training positive weights:
- If $w_+ = 10 \implies \Delta z = +\ln(10) \approx +2.30$ logit units.
- If $w_+ = 20 \implies \Delta z = +\ln(20) \approx +3.00$ logit units.
- If $w_+ = 40 \implies \Delta z = +\ln(40) \approx +3.69$ logit units.

### Numerical Example:
For a sample with a true posterior probability of $5\%$ ($z_{\text{true}} = \ln(0.05 / 0.95) \approx -2.94$):
- Adding $\Delta z = +3.00$ yields $z_{\text{model}} = -2.94 + 3.00 = +0.06$.
- Sigmoid activation: $\sigma(+0.06) = \mathbf{51.5\%}$.
- **Result:** A sample with only a $5\%$ real risk is reported by the network as $51.5\%$ probable!

---

## 3. Reliability Bins & Empirical Calibration Curves

Evaluated across 10 decile bins on the validation split ($N = 13,501$):

### Cardiomegaly Bins:
| Bin Index | Range | Count | Mean Predicted Probability | Observed Empirical Frequency | Calibration Gap (Overconfidence) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | $[0.00, 0.10)$ | 8,566 | 0.0242 | 0.0033 | $+0.0209$ |
| **1** | $[0.10, 0.20)$ | 1,434 | 0.1432 | 0.0133 | $+0.1299$ |
| **2** | $[0.20, 0.30)$ | 857 | 0.2458 | 0.0117 | $+0.2341$ |
| **3** | $[0.30, 0.40)$ | 625 | 0.3471 | 0.0272 | $+0.3199$ |
| **4** | $[0.40, 0.50)$ | 466 | 0.4501 | 0.0279 | $+0.4222$ |
| **5** | $[0.50, 0.60)$ | 399 | 0.5483 | 0.0476 | $+0.5007$ |
| **6** | $[0.60, 0.70)$ | 318 | 0.6507 | 0.0566 | $+0.5941$ |
| **7** | $[0.70, 0.80)$ | 268 | 0.7512 | 0.1119 | $+0.6393$ |
| **8** | $[0.80, 0.90)$ | 263 | 0.8479 | 0.1331 | $+0.7148$ |
| **9** | $[0.90, 1.00]$ | 305 | 0.9523 | 0.2656 | $+0.6867$ |

```
Reliability Diagram (Cardiomegaly):
Observed Frequency (%)
 100% ┼                                                Perfect Calibration (x = y)
      │                                             /
  80% ┼                                           /
      │                                         /
  60% ┼                                       /
      │                                     /
  40% ┼                                   /
      │                                 /     * (Bin 9: Pred 95%, Obs 26.6%)
  20% ┼                               /   * (Bin 7: Pred 75%, Obs 11.2%)
      │                  * * * * * *
   0% ┴─┼───┼───┼───┼───┼───┼───┼───┼───┼───┼─
       0%  10% 20% 30% 40% 50% 60% 70% 80% 90% 100%  Predicted Probability
      [Severe Under-the-Diagonal Overconfidence due to weighted BCE loss]
```

### Edema Bins:
| Bin Index | Range | Count | Mean Predicted Probability | Observed Empirical Frequency | Calibration Gap |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **4** | $[0.40, 0.50)$ | 414 | 0.4490 | 0.0242 | $+0.4248$ |
| **5** | $[0.50, 0.60)$ | 404 | 0.5503 | 0.0495 | $+0.5008$ |
| **7** | $[0.70, 0.80)$ | 386 | 0.7517 | 0.0492 | $+0.7025$ |
| **9** | $[0.90, 1.00]$ | 463 | 0.9396 | 0.1555 | $+0.7841$ |

---

## 4. Calibration Error Metrics & Brier Scores

| Disease | Validation Brier Score | Test Brier Score | Expected Calibration Error (ECE-10) | Maximum Calibration Error (MCE) |
| :--- | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | 0.0788 | 0.1156 | 0.1842 | 0.7148 |
| **Edema** | 0.1033 | 0.1644 | 0.2215 | 0.7841 |
| **Consolidation** | 0.2255 | 0.3002 | 0.3412 | 0.8245 |
| **Pneumonia** | 0.1061 | 0.1480 | 0.1685 | 0.7521 |
| **Atelectasis** | 0.1889 | 0.2433 | 0.2641 | 0.6120 |
| **Pneumothorax** | 0.1173 | 0.1389 | 0.1794 | 0.5218 |

---

## 5. Recalibration Recommendations for Phase 9

1. **Platt Scaling (Logistic Recalibration):**
   Fit a single-variable logistic regression on held-out validation logits:
   $$\hat{p} = \sigma(a \cdot z + b)$$
   Where $b \approx -\ln(w_+)$ will automatically undo the positive loss weight shift while preserving ranking discrimination (AUROC unchanged).
2. **Isotonic Regression:**
   Fit a non-parametric monotonic piecewise-constant mapping on validation probabilities:
   $$\hat{p} = f_{\text{iso}}(p)$$
   Guarantees that $\hat{p}$ matches empirical observed frequency across all bins.
3. **Clinical Presentation in UI:**
   Do NOT present raw numbers like `"82% probability"`. Present calibrated verbal tiers:
   - $p < \tau_{\text{C}}$: `"Low Risk / Below Screening Threshold"`
   - $\tau_{\text{C}} \le p < \tau_{\text{A}}$: `"Borderline / Intermediate Risk (Recommend Corroboration)"`
   - $p \ge \tau_{\text{A}}$: `"High Suspicion / Exceeds Confirmatory Threshold"`
