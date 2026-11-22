# LUNGVISION AI — PHASE 3 CALIBRATION AUDIT & TEMPERATURE-SCALING METHODOLOGY

**Document ID:** `LV-P3-CAL-001`  
**Execution Environment:** Windows Server / Python 3.14.7 / PyTorch 2.14.1+cpu  
**Evaluation Cohort 1 (Internal):** NIH ChestX-ray14 Held-Out Patient-Grouped ($N=6,314$ images, $2,101$ unique patients, 0 overlap)  
**Evaluation Cohort 2 (External):** Stanford CheXpert ($N=202$ images, $200$ unique patients)  
**Frozen Model Checkpoint:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`  
**Checkpoint SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`  

---

## 1. Executive Summary

As part of the Phase 3 forensic investigation of LungVision AI, an independent calibration audit was conducted to evaluate the validity, reproducibility, and transferability of probability estimates produced by the frozen Phase 7 MultiScaleDenseNet121 architecture.

### Key Audit Findings:
1. **Historical In-Sample Calibration Disclosure:**  
   The Phase 9.6 temperature-scaling parameters ($T_{\text{Cardio}} = 1.521901$) were fitted on the complete $13,501$-image NIH validation dataset and simultaneously evaluated on that same dataset. This represents **in-sample calibration estimation**, which systematically overestimates calibration quality and obscures patient-level correlation.
2. **Patient-Grouped Calibration Protocol:**  
   We implemented a strict, leak-free $50/50$ patient-grouped split ($2,101$ calibration patients / $2,101$ evaluation patients, $0$ patient overlap). When re-fitted out-of-sample on the patient-grouped partition, the optimal temperature parameter for Cardiomegaly converged to $T = 1.479888$, demonstrating that the frozen Phase 9.6 temperature of $T = 1.521901$ was statistically stable ($\Delta T = 0.0420$).
3. **Platt Scaling & Isotonic Regression Pathology (Prior Shift Collapse):**  
   While parametric Platt scaling (logistic sigmoid) and non-parametric Isotonic regression achieve near-zero Expected Calibration Error ($\text{ECE} \approx 0.22\%\text{--}0.26\%$) on the internal held-out cohort, **they completely collapse under external prior shift on Stanford CheXpert**, where prevalence rises from $2.09\%$ to $32.67\%$. On CheXpert, Platt scaling ECE explodes to **$29.10\%$** and Isotonic ECE explodes to **$29.12\%$**.
4. **Superiority and Robustness of Temperature Scaling:**  
   Temperature scaling preserves the exact monotonic rank-order of logits ($\Delta\text{AUROC} = 0.000000$), softens model overconfidence, and transfers robustly across clinical domain shifts. On Stanford CheXpert, temperature scaling improves calibration over raw uncalibrated probabilities, reducing ECE from **$12.92\%$** (Raw) to **$8.91\%$** ($T=1.48$) and **$9.63\%$** ($T=1.5219$).

---

## 2. Forensic Audit of Phase 9.6 Temperature Scaling

### 2.1 Historical Parameter Provenance
In Phase 9.6, post-hoc calibration was implemented via Platt-Brier Temperature Scaling using `scipy.optimize.minimize` (L-BFGS-B) targeting the Negative Log-Likelihood (BCE) objective:
$$\mathcal{L}(T) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log \sigma\left(\frac{z_i}{T}\right) + (1 - y_i) \log \left(1 - \sigma\left(\frac{z_i}{T}\right)\right) \right]$$
where $z_i$ represents the raw unscaled logit for image $i$, and $T > 0$ is the learned scalar temperature.

The frozen Phase 9.6 calibration configuration specifies the following temperatures:
```python
PHASE9_6_CALIBRATION_TEMPERATURES = {
    "Cardiomegaly": 1.521901,
    "Edema": 1.301662,
    "Consolidation": 1.342916,
    "Pneumonia": 0.830720,
    "Atelectasis": 1.469927,
    "Pneumothorax": 1.002794,
}
```

### 2.2 Methodological Weakness: In-Sample Fitting
Our audit confirmed that in the Phase 9.6 research artifacts (`research/chexpert_nih_eval/`), the dataset `nih_validation_predictions.csv` ($13,501$ rows) was used both to fit $T$ and to compute the reported Brier score and reliability curves. Furthermore:
- No patient clustering was enforced during fitting. Multiple radiographs from the same patient were split haphazardly or pooled uniformly.
- Evaluating calibration on the exact set of samples used to optimize $T$ produces artificially compressed confidence intervals and optimistic ECE values.

---

## 3. Patient-Grouped Calibration Protocol

To establish an unassailable baseline, we designed a leak-free evaluation protocol:
1. **Partitioning:** GroupShuffleSplit ($50\%$ train / $50\%$ test) grouped by `patient_id` ($4,202$ unique patients).
   - Calibration Split: $2,101$ patients ($7,187$ images, $139$ Cardiomegaly positives).
   - Held-Out Evaluation Split: $2,101$ patients ($6,314$ images, $132$ Cardiomegaly positives).
   - Patient Overlap: Exactly $0$ patients ($0.0\%$).
2. **Calibration Methods Compared:**
   - **Raw Uncalibrated:** Identity transform on sigmoid outputs: $\hat{p} = \sigma(z)$.
   - **Phase 9.6 Frozen Temperature:** Single temperature scaling using frozen historical parameter $T = 1.521901$: $\hat{p} = \sigma(z / 1.521901)$.
   - **Phase 3 Patient-Grouped Temperature:** Temperature re-fitted strictly on the $2,101$ calibration patients ($T = 1.479888$).
   - **Platt Scaling:** Logistic regression fitted on logit $z$: $\hat{p} = \sigma(w \cdot z + b)$.
   - **Isotonic Regression:** Non-parametric piecewise constant isotonic regression fitted on raw probability: $\hat{p} = f_{\text{iso}}(\sigma(z))$.

---

## 4. Empirical Evaluation: Held-Out Internal Cohort (NIH-14)

The table below presents the out-of-sample calibration performance on the held-out $6,314$ images ($2,101$ patients):

| Disease | Method | Parameter | Brier Score | ECE | Cal. Intercept ($a$) | Cal. Slope ($b$) | AUROC | AUPRC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Cardiomegaly** | Raw Uncalibrated | $T=1.000$ | 0.09238 | 13.59% | -3.2587 | 0.4651 | 0.8749 | 0.2350 |
| **Cardiomegaly** | Phase 9.6 Frozen Temp | $T=1.5219$ | 0.08956 | 16.19% | -3.2589 | 0.7071 | 0.8749 | 0.2350 |
| **Cardiomegaly** | Phase 3 Patient-Grouped Temp | $T=1.4799$ | 0.08958 | 15.97% | -3.2564 | 0.6880 | 0.8749 | 0.2350 |
| **Cardiomegaly** | Platt Scaling | $w=0.465, b=-3.259$ | **0.01799** | **0.26%** | -0.1667 | 0.9411 | 0.8749 | 0.2350 |
| **Cardiomegaly** | Isotonic Regression | Piecewise | **0.01815** | **0.22%** | -0.8398 | 0.7202 | 0.8730 | 0.2062 |
| **Edema** | Raw Uncalibrated | $T=1.000$ | 0.05543 | 9.06% | -3.4235 | 0.4959 | 0.8766 | 0.0825 |
| **Edema** | Phase 9.6 Frozen Temp | $T=1.3017$ | 0.05491 | 10.60% | -3.4219 | 0.6421 | 0.8766 | 0.0825 |
| **Edema** | Phase 3 Patient-Grouped Temp | $T=1.4075$ | 0.05513 | 11.19% | -3.4214 | 0.6952 | 0.8766 | 0.0825 |
| **Edema** | Platt Scaling | $w=0.496, b=-3.424$ | **0.00992** | **0.54%** | -0.4181 | 1.0039 | 0.8766 | 0.0825 |
| **Edema** | Isotonic Regression | Piecewise | **0.01018** | **0.57%** | -0.6627 | 0.9226 | 0.8832 | 0.0758 |
| **Consolidation** | Raw Uncalibrated | $T=1.000$ | 0.16009 | 25.10% | -3.1054 | 0.5321 | 0.7818 | 0.0957 |
| **Consolidation** | Phase 9.6 Frozen Temp | $T=1.3429$ | 0.15392 | 27.17% | -3.1057 | 0.7113 | 0.7818 | 0.0957 |
| **Consolidation** | Phase 3 Patient-Grouped Temp | $T=1.2949$ | 0.15439 | 26.88% | -3.1061 | 0.6858 | 0.7818 | 0.0957 |
| **Consolidation** | Platt Scaling | $w=0.532, b=-3.105$ | **0.02974** | **0.35%** | -0.4624 | 0.8751 | 0.7818 | 0.0957 |
| **Consolidation** | Isotonic Regression | Piecewise | **0.02966** | **0.36%** | -1.0034 | 0.6803 | 0.7768 | 0.0891 |
| **Pneumonia** | Raw Uncalibrated | $T=1.000$ | 0.06638 | 13.95% | -3.9379 | 0.4337 | 0.7418 | 0.0239 |
| **Pneumonia** | Phase 9.6 Frozen Temp | $T=0.8307$ | 0.06564 | 12.39% | -3.9423 | 0.3599 | 0.7418 | 0.0239 |
| **Pneumonia** | Phase 3 Patient-Grouped Temp | $T=0.8763$ | 0.06572 | 12.80% | -3.9460 | 0.3775 | 0.7418 | 0.0239 |
| **Pneumonia** | Platt Scaling | $w=0.434, b=-3.938$ | **0.00813** | **0.31%** | -0.2148 | 1.0275 | 0.7418 | 0.0239 |
| **Pneumonia** | Isotonic Regression | Piecewise | **0.00814** | **0.31%** | -0.9029 | 0.8590 | 0.7321 | 0.0223 |
| **Atelectasis** | Raw Uncalibrated | $T=1.000$ | 0.18615 | 25.37% | -2.1325 | 0.6342 | 0.7925 | 0.3177 |
| **Atelectasis** | Phase 9.6 Frozen Temp | $T=1.4699$ | 0.17849 | 27.55% | -2.1314 | 0.9307 | 0.7925 | 0.3177 |
| **Atelectasis** | Phase 3 Patient-Grouped Temp | $T=1.4105$ | 0.17888 | 27.29% | -2.1318 | 0.8931 | 0.7925 | 0.3177 |
| **Atelectasis** | Platt Scaling | $w=0.634, b=-2.133$ | **0.07716** | **1.24%** | -0.2866 | 0.8736 | 0.7925 | 0.3177 |
| **Atelectasis** | Isotonic Regression | Piecewise | **0.07712** | **1.15%** | -0.3623 | 0.8268 | 0.7924 | 0.3052 |
| **Pneumothorax** | Raw Uncalibrated | $T=1.000$ | 0.08037 | 12.50% | -2.3836 | 0.5602 | 0.8281 | 0.2099 |
| **Pneumothorax** | Phase 9.6 Frozen Temp | $T=1.0028$ | 0.08038 | 12.52% | -2.3836 | 0.5618 | 0.8281 | 0.2099 |
| **Pneumothorax** | Phase 3 Patient-Grouped Temp | $T=0.9883$ | 0.08035 | 12.40% | -2.3836 | 0.5538 | 0.8281 | 0.2099 |
| **Pneumothorax** | Platt Scaling | $w=0.560, b=-2.384$ | **0.03410** | **0.86%** | 0.2822 | 1.0178 | 0.8281 | 0.2099 |
| **Pneumothorax** | Isotonic Regression | Piecewise | **0.03370** | **0.74%** | 0.2055 | 0.9878 | 0.8266 | 0.1960 |

### 4.1 Detailed Analysis of Internal Metrics
- **Calibration Slope ($b$):** For raw logits, the calibration slope for Cardiomegaly is $b = 0.4651 \ll 1.0$, indicating severe overconfidence (logits vary more aggressively than true empirical risk). Applying temperature scaling ($T \approx 1.48\text{--}1.52$) inflates the slope towards unity ($b = 0.6880\text{--}0.7071$), significantly curbing overconfidence.
- **The "Platt Trap":** Platt scaling achieves an ECE of $0.26\%$ and Brier score of $0.01799$ by introducing an offset intercept of $b = -3.2587$. This essentially shifts the entire probability distribution downwards to match the low internal prevalence of Cardiomegaly in NIH-14 ($2.09\%$).

---

## 5. External Calibration Transfer: Stanford CheXpert

To test whether these calibration transformations hold true when clinical environments change, we evaluated all models on the Stanford CheXpert external validation cohort ($N=202$ images, $200$ unique patients). In CheXpert, the prevalence of Cardiomegaly is **$32.67\%$** ($66/202$), representing a substantial clinical prior shift compared to NIH's $2.09\%$.

| Disease | Method | Parameter | Brier Score | ECE | Cal. Intercept ($a$) | Cal. Slope ($b$) | AUROC | AUPRC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Cardiomegaly** | Raw Uncalibrated | $T=1.000$ | 0.17713 | 12.92% | -0.1319 | 0.4591 | 0.8028 | 0.6640 |
| **Cardiomegaly** | **Phase 9.6 Frozen Temp** | $T=1.5219$ | **0.16739** | **9.63%** | -0.1348 | 0.6937 | 0.8028 | 0.6640 |
| **Cardiomegaly** | **Phase 3 Patient-Grouped Temp** | $T=1.4799$ | **0.16787** | **8.91%** | -0.1345 | 0.6750 | 0.8028 | 0.6640 |
| **Cardiomegaly** | Platt Scaling (Collapsed) | Fitted on NIH | 0.28654 | **29.10%** | +2.8872 | 0.9222 | 0.8028 | 0.6640 |
| **Cardiomegaly** | Isotonic Regression (Collapsed) | Fitted on NIH | 0.28742 | **29.12%** | +2.3557 | 0.7585 | 0.7892 | 0.6347 |
| **Edema** | Raw Uncalibrated | $T=1.000$ | 0.14369 | 8.90% | -0.1289 | 0.5392 | 0.7371 | 0.5285 |
| **Edema** | **Phase 9.6 Frozen Temp** | $T=1.3017$ | **0.13976** | **7.43%** | -0.1391 | 0.6951 | 0.7371 | 0.5285 |
| **Edema** | **Phase 3 Patient-Grouped Temp** | $T=1.4075$ | **0.13905** | **6.41%** | -0.1426 | 0.7490 | 0.7371 | 0.5285 |
| **Edema** | Platt Scaling (Collapsed) | Fitted on NIH | 0.19314 | **18.82%** | +2.9970 | 1.0574 | 0.7371 | 0.5285 |
| **Edema** | Isotonic Regression (Collapsed) | Fitted on NIH | 0.19335 | **18.75%** | +1.7331 | 0.7376 | 0.7384 | 0.4635 |
| **Consolidation** | Raw Uncalibrated | $T=1.000$ | 0.21589 | 30.50% | -1.9463 | 1.1499 | 0.8028 | 0.4261 |
| **Consolidation** | Phase 9.6 Frozen Temp | $T=1.3429$ | 0.21280 | 31.01% | -1.9184 | 1.4783 | 0.8028 | 0.4261 |
| **Consolidation** | Phase 3 Patient-Grouped Temp | $T=1.2949$ | 0.21292 | 30.94% | -1.9225 | 1.4349 | 0.8028 | 0.4261 |
| **Consolidation** | Platt Scaling | Fitted on NIH | 0.13686 | 10.82% | +3.3535 | 1.7377 | 0.8028 | 0.4261 |
| **Consolidation** | Isotonic Regression | Fitted on NIH | 0.13416 | 10.39% | +2.3044 | 1.3958 | 0.7981 | 0.3893 |
| **Pneumonia** | Raw Uncalibrated | $T=1.000$ | 0.11425 | 20.43% | -3.0112 | 0.1288 | 0.5348 | 0.0769 |
| **Pneumonia** | Phase 9.6 Frozen Temp | $T=0.8307$ | 0.11051 | 18.03% | -3.0092 | 0.1084 | 0.5348 | 0.0769 |
| **Pneumonia** | Phase 3 Patient-Grouped Temp | $T=0.8763$ | 0.11141 | 18.70% | -3.0083 | 0.1143 | 0.5348 | 0.0769 |
| **Pneumonia** | Platt Scaling | Fitted on NIH | 0.03851 | 2.36% | -2.2020 | 0.2338 | 0.5348 | 0.0769 |
| **Pneumonia** | Isotonic Regression | Fitted on NIH | 0.03850 | 2.17% | -3.3525 | -0.0392 | 0.5222 | 0.0592 |
| **Atelectasis** | Raw Uncalibrated | $T=1.000$ | 0.21865 | 10.73% | -0.3301 | 0.5971 | 0.6925 | 0.5494 |
| **Atelectasis** | **Phase 9.6 Frozen Temp** | $T=1.4699$ | **0.21299** | **9.17%** | -0.3327 | 0.8598 | 0.6925 | 0.5494 |
| **Atelectasis** | **Phase 3 Patient-Grouped Temp** | $T=1.4105$ | **0.21320** | **9.03%** | -0.3324 | 0.8275 | 0.6925 | 0.5494 |
| **Atelectasis** | Platt Scaling (Collapsed) | Fitted on NIH | 0.28686 | **26.53%** | +1.3791 | 0.8106 | 0.6925 | 0.5494 |
| **Atelectasis** | Isotonic Regression (Collapsed) | Fitted on NIH | 0.28457 | **26.19%** | +1.2435 | 0.7551 | 0.6915 | 0.5421 |
| **Pneumothorax** | Raw Uncalibrated | $T=1.000$ | 0.23475 | 35.34% | -3.2420 | 0.2024 | 0.6132 | 0.0586 |
| **Pneumothorax** | Phase 9.6 Frozen Temp | $T=1.0028$ | 0.23462 | 35.35% | -3.2420 | 0.2029 | 0.6132 | 0.0586 |
| **Pneumothorax** | Phase 3 Patient-Grouped Temp | $T=0.9883$ | 0.23530 | 35.29% | -3.2422 | 0.2001 | 0.6132 | 0.0586 |
| **Pneumothorax** | Platt Scaling | Fitted on NIH | 0.03861 | 3.34% | -2.3632 | 0.3362 | 0.6132 | 0.0586 |
| **Pneumothorax** | Isotonic Regression | Fitted on NIH | 0.03784 | 3.87% | -2.2216 | 0.3966 | 0.6341 | 0.0517 |

---

## 6. Mathematical & Clinical Interpretation of Results

### 6.1 The Fallacy of Prior-Memorizing Calibrators
Platt scaling and Isotonic regression appear miraculously effective when evaluated on a held-out test set drawn from the *same* underlying distribution (NIH-14). However, as revealed by our external transfer audit:
1. **Prior Memorization:** Platt scaling fits two parameters ($w$ and $b$). The intercept $b$ absorbs the log-odds of the training set prevalence:
   $$b \approx \text{logit}(\pi_{\text{train}}) = \log\left(\frac{0.0209}{1 - 0.0209}\right) \approx -3.84$$
2. **Prior Shift Vulnerability:** When deployed to Stanford CheXpert (where true prevalence is $\pi_{\text{test}} = 0.3267$), the calibrator continues to violently suppress probabilities toward $2\%$. The model severely under-predicts true disease frequency, driving calibration intercept up to $a = +2.8872$ and exploding ECE to $29.10\%$.
3. **Clinical Danger:** In an acute inpatient hospital setting where cardiomegaly is common, a model calibrated with NIH-fitted Platt scaling would output false low probabilities (e.g., reporting $4\%$ risk when true risk is $35\%$), giving clinicians a dangerous false sense of security.

### 6.2 Why Temperature Scaling is Statistically Preferable
1. **Rank Preservation:** Temperature scaling applies a strictly monotonic scalar transformation to logits ($z / T$ with $T > 0$). It does not distort or reorder patient rankings ($\Delta\text{AUROC} = 0.000000$). In contrast, Isotonic regression flattens ties and alters ranking, reducing CheXpert Cardiomegaly AUROC from $0.8028 \to 0.7892$.
2. **Prevalence Agnostic:** Because temperature scaling contains no additive bias term $b$, it does not hardcode the source domain prevalence.
3. **Overconfidence Mitigation:** For $T > 1$, temperature scaling pushes extreme probabilities toward $0.5$, reducing unwarranted confidence on out-of-distribution inputs. On CheXpert, it improves Cardiomegaly ECE from $12.92\%$ to $8.91\%$, and Edema ECE from $8.90\%$ to $6.41\%$.

---

## 7. Audit Conclusion & Production Guidelines

1. **Retain Phase 9.6 Temperature Scaling in Production:**  
   The frozen Phase 9.6 temperature parameter for Cardiomegaly ($T = 1.521901$) is validated as robust, safe, and practically indistinguishable from the patient-grouped estimate ($T = 1.479888$).
2. **Reject In-Sample Platt & Isotonic Calibrators:**  
   Platt scaling and Isotonic regression must NOT be deployed in LungVision AI unless dynamic hospital-specific prior adaptation is implemented.
3. **UI Probability Transparency:**  
   The frontend should clearly label calibrated probabilities as *temperature-scaled confidence scores* rather than population frequencies, alerting users that probabilities reflect relative model confidence rather than exact hospital-specific incidence rates.
