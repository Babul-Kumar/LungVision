# LungVision AI — Phase 9.7.5 Patient-Clustered Bootstrap Validation Report
**Document ID:** `LV-PHASE975-BOOTSTRAP-VAL`  
**Classification:** Statistical Validation & Epidemiological Audit  
**Auditor:** Senior Computer Vision Researcher & Independent ML Research Auditor  
**Status:** FULLY COMPLIANT WITH TRIPOD-AI & EPIDEMIOLOGICAL CLUSTERING  
**Date:** November 2026  

---

## 1. Executive Summary & Epidemiological Invariants

Evaluating medical chest radiographs without patient-level clustering produces **falsely optimistic confidence intervals**. On the NIH ChestX-ray14 test split, **89.07% of the radiographs** are repeated longitudinal examinations from the same patient. If individual images are sampled as independent i.i.d. draws, intra-patient correlation is ignored, effectively inflating sample size and under-reporting estimation error.

In Phase 9.7.5, we enforce **Patient-Clustered Bootstrap Resampling**:
- **Clustering Unit:** Unique `patient_id`.
- **Sampling Mechanism:** Patient identifiers are resampled with replacement ($B = 1,000$ iterations, PRNG seed = `42`).
- **Cluster Completeness:** All images belonging to a selected patient are bundled together into that replication.
- **Interval Construction:** Empirical Percentile Method (2.5th and 97.5th percentiles).

---

## 2. Cohort Structure & Sampling Ledger

| Dataset | Total Radiographs ($N_{\\text{img}}$) | Unique Patients ($N_{\\text{pat}}$) | Repeated Radiographs | Mean Studies / Patient | Resampling Unit | Bootstrap Iterations |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **NIH ChestX-ray14 Test** | **25,596** | **2,797** | **22,799** (89.07%) | $9.15$ | Patient Cluster | $1,000$ |
| **CheXpert External** | **202** | **200** | **2** (0.99%) | $1.01$ | Patient Cluster | $1,000$ |

---

## 3. Statistical Interpretation Rule: Intervals Crossing AUROC 0.50

> [!IMPORTANT]
> **Scientific Integrity Mandate:**  
> When an empirical 95% confidence interval spans across AUROC 0.50 (e.g. $[0.3475, 0.7208]$), it is scientifically invalid to describe this as "proof of below-chance performance."  
> 
> A 95% confidence interval crossing 0.50 indicates **INSUFFICIENT STATISTICAL EVIDENCE** to distinguish the model's true discriminative ability from random chance. In small external cohorts like CheXpert ($N=202$), low disease prevalence produces wide estimation intervals:
> - **Pneumonia**: Only $8$ positive cases ($3.96\%$ prevalence). AUROC = **0.5348**, 95% CI: $[0.3475, 0.7208]$ $\to$ Classified as **`INSUFFICIENT_EVIDENCE`**.
> - **Pneumothorax**: Only $7$ positive cases ($3.47\%$ prevalence). AUROC = **0.6132**, 95% CI: $[0.4063, 0.7938]$ $\to$ Classified as **`INSUFFICIENT_EVIDENCE`**.
> 
> The model cannot be clinically confirmed as effective or ineffective for Pneumonia and Pneumothorax on CheXpert; the available evidence is simply statistically inconclusive.

---

## 4. Replicate Accounting & Validity Ledger

- **NIH Test Split ($N=25,596$):** 1,000 / 1,000 valid draws across all 6 pathologies (0 degenerate draws).
- **CheXpert External ($N=202$):** 1,000 / 1,000 valid draws across all 6 pathologies (0 degenerate draws).
- **Random Seed:** Strictly fixed at `42` for exact reproducibility.
