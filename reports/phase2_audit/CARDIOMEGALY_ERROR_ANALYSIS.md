# CARDIOMEGALY MODEL FAILURE INVESTIGATION & CLINICAL ERROR ANALYSIS

**Investigation Phase:** Phase 2 Forensic Deep-Dive  
**Auditor:** Principal Computer Vision Research Engineer & Medical AI Auditor  
**Date:** 2026-11-22  
**Cohort Evaluated:** NIH ChestX-ray14 Phase 7 Validation Cohort ($N=13,501$ images, $4,202$ patients)  
**External Cohort:** Stanford CheXpert External Validation Cohort ($N=202$ images, $200$ patients)  

---

## 1. Ground Truth & Provenance of the Problematic Image

The user-supplied test case [test/Cardiomegaly.jpg](file:///c:/Users/babul/Desktop/computer%20vision/test/Cardiomegaly.jpg) ($64,031$ bytes, SHA-256 `342e4f1d...`) was cross-referenced against all official data manifests:
1. **NIH ChestX-ray14 Manifest (`data/manifests/nih_manifest.csv`):** 0 matches found.
2. **Stanford CheXpert Manifest (`data/manifests/chexpert_manifest.csv`):** 0 matches found.
3. **Embedded Metadata:** Contains Adobe Photoshop CS / XMP metadata (`adobe:docid:photoshop:9123a0df-baf6-11e1-bd29-a04f17694ef8`), indicating historical export from an external graphics editor.

> [!IMPORTANT]
> **Definitive Classification:** `test/Cardiomegaly.jpg` has **no radiologist-verified ground-truth label** in any project dataset. In accordance with strict forensic guidelines, this case is classified as an **Unverified Case Study**, NOT a confirmed false negative.

---

## 2. Cardiomegaly Prediction Breakdown for `test/Cardiomegaly.jpg`

Under the frozen `Phase7MultiScaleDenseNet121` model:
- **Raw Logit:** $+0.978655$
- **Raw Sigmoid Probability:** $72.6841\%$ ($\approx 0.7268$)
- **Per-Class Temperature Scaled Probability ($T=1.5219$):** $65.5444\%$ ($\approx 0.6554$)

### Operating Point Sensitivity

| Operating Point | Threshold ($\tau$) | Status Flag | Margin | Clinical Interpretation |
|---|---:|:---:|---:|---|
| **F1-Optimal (Point A)** | 87.00% (0.8700) | **Negative** | $-14.32\%$ | Standard high-specificity production profile |
| **Balanced Youden (Point B)** | 37.50% (0.3750) | **Positive** | $+35.18\%$ | Balanced sensitivity/specificity screening profile |
| **High Sensitivity (Point C)** | 35.00% (0.3500) | **Positive** | $+37.68\%$ | Triage rule-out profile |
| **Standard Baseline** | 50.00% (0.5000) | **Positive** | $+22.68\%$ | Uncalibrated midpoint cutoff |

> [!NOTE]
> The image is classified as **Positive** under Balanced Youden, High Sensitivity, and Standard 0.50 thresholds. The Negative classification is **strictly an artifact of Operating Point A's high threshold (0.87)**.

---

## 3. Frozen Model Performance on NIH Validation Data ($N=13,501$)

To determine whether the model is systematically underperforming on Cardiomegaly, we evaluated the frozen checkpoint on the complete NIH validation split ($13,501$ radiographs across $4,202$ patients, completely disjoint from the training partition):

### Cohort Demographics & Prevalence
- **Total Images:** $13,501$
- **Unique Patients:** $4,202$
- **True Cardiomegaly Positives:** $270$ images
- **True Negatives:** $13,231$ images
- **Cardiomegaly Prevalence:** **2.000%** ($270 / 13,501$)

### Discrimination & Overall Metrics
- **AUROC:** **0.8877** ($0.887695$)
- **AUPRC:** **0.3279** ($0.327888$, baseline prevalence $0.020$)
- **Uncalibrated Brier Score:** $0.1156$
- **Uncalibrated Expected Calibration Error (ECE):** **17.03%** ($0.17026$)
- **Temperature-Scaled Brier Score ($T=1.5219$):** **0.0788**
- **Temperature-Scaled ECE:** **9.63%**

---

## 4. Why Threshold 0.87 was Chosen (The Positive Predictive Value Proof)

A natural question arises: *Why did the Phase 7 engineering team choose a threshold as high as 0.87 instead of 0.50 or 0.70?*

We conducted an empirical boundary-slice analysis on all $13,501$ validation images:

### The Critical Slice: Probabilities between 0.70 and 0.87
In the probability window $[0.70, 0.87)$ where `test/Cardiomegaly.jpg` ($72.68\%$) resides:
- **True Cardiomegaly Positives in this window:** $29$
- **True Negatives (Normal hearts) in this window:** $445$

$$\text{Positive Predictive Value (PPV)} = \frac{29}{29 + 445} = \frac{29}{474} = \mathbf{6.12\%}$$
$$\text{False Discovery Rate (FDR)} = 1.0 - 0.0612 = \mathbf{93.88\%}$$

> [!CAUTION]
> **The Empirical Truth:** If the classification threshold were lowered to $0.70$ to capture this image, **$93.88\%$ of all patients flagged by the model in this range would be FALSE POSITIVES (healthy hearts misdiagnosed as enlarged).**  
> In a clinical screening environment, a $93.9\%$ false alarm rate produces dangerous alarm fatigue and unnecessary downstream echocardiograms. The Phase 7 F1-optimal calibration selected $0.87$ precisely to protect against this flood of false positives caused by the uncalibrated model's overconfidence.

---

## 5. Operating Point Comparison on the Same Cohort

| Operating Point | Threshold | Sensitivity (Recall) | Specificity | Precision (PPV) | F1-Score | True Positives | False Positives | True Negatives | False Negatives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Operating Point A (F1-Optimal)** | 0.8700 | 45.93% | **95.87%** | **18.51%** | **0.2638** | 124 | 546 | 12,685 | 146 |
| **Operating Point B (Balanced Youden)** | 0.3750 | **77.41%** | 85.55% | 9.85% | 0.1748 | 209 | 1,912 | 11,319 | 61 |
| **Delta ($\text{Youden} - \text{F1}$)** | -0.4950 | +31.48% | -10.32% | -8.66% | -0.0890 | +85 | **+1,366** | -1,366 | -85 |

### Analysis of the Trade-Off:
- Switching from Operating Point A to Operating Point B recovers $85$ true cases (reducing false negatives from $146$ to $61$).
- However, it generates **$1,366$ additional false positive patients** ($1,912$ total false alarms).
- For every 1 additional true positive gained, the clinician must review **16 additional false alarms**.
- The choice of operating point is an operational policy decision, not an engineering bug.

---

## 6. Analysis of Verified Cardiomegaly False Negatives ($N=146$)

Among the $146$ verified false negatives in the validation set under Operating Point A:
- **Probability Distribution:**
  - Min probability: $0.0001$
  - 25th percentile: $0.2104$
  - Median probability: $0.4469$
  - 75th percentile: $0.6832$
  - Max probability: $0.8623$
- **Near-Boundary Cases ($0.70 \le p < 0.87$):** Only $29$ cases ($19.9\%$ of false negatives) lie near the threshold. The remaining $80.1\%$ ($117$ cases) produced probabilities $< 0.70$, indicating true representational limitation rather than a boundary rounding artifact.

### Co-Occurring Pathology Interference
In the false negative cohort:
- **Atelectasis:** Present in $12.3\%$ of ground-truth labels, predicted $\ge 0.50$ in **$38.4\%$** of cases.
- **Consolidation:** Present in $3.4\%$, predicted $\ge 0.50$ in **$30.8\%$** of cases.
- **Edema:** Present in $6.8\%$, predicted $\ge 0.50$ in **$21.9\%$** of cases.
- **Pneumonia:** Present in $2.7\%$, predicted $\ge 0.50$ in **$21.9\%$** of cases.

In `test/Cardiomegaly.jpg`, the model simultaneously predicted:
- Pneumonia: $79.95\%$
- Consolidation: $77.38\%$
- Edema: $71.85\%$

**Radiological Mechanism:** Severe pulmonary opacity, vascular congestion (edema), and consolidative infiltrates obscure the clear cardiac borders (silhouetting the left and right ventricular margins). When cardiac borders are obscured, the convolutional filters cannot resolve the cardiothoracic ratio (CTR), leading the network to hedge its prediction ($p \approx 0.72$).

---

## 7. Anatomic and Algorithmic Root Causes

The underlying reasons for the model's inability to achieve higher confidence on marginal Cardiomegaly cases are:

1. **Aspect-Ratio Distortion via Direct Bilinear Resizing:**  
   The source image is $504 \times 422$ ($1.194 : 1$ landscape ratio). Direct resizing to $224 \times 224$ ($1 : 1$) compresses the horizontal axis relative to the vertical axis by approximately **$19.4\%$**, artificially narrowing the transverse cardiac diameter and reducing the visible cardiothoracic ratio (CTR).
2. **Sub-Nyquist Spatial Resolution ($224 \times 224$):**  
   A clinical radiograph is typically $2048 \times 2048$ or higher. At $224 \times 224$, each pixel spans $> 1.8\text{ mm}$. Subtle cardiac borders against basal atelectasis are blurred over several pixels.
3. **Severe Class Imbalance (2% Prevalence):**  
   With only $2\%$ positive examples in NIH training, standard binary cross-entropy (even with class weighting) penalizes false alarms heavily, pushing model logits toward conservative predictions in ambiguous or obscured regions.
4. **Lack of Anatomical Explicit Priors:**  
   The model does not segment the thoracic cage or compute explicit CTR ($D_{\text{heart}} / D_{\text{thorax}} > 0.50$). It relies solely on texture and feature-map heuristics.
