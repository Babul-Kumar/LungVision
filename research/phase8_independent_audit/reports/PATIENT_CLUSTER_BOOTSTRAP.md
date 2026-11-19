# LungVision AI — Phase 8 Patient-Cluster Bootstrap Statistical Reliability Audit
**Status**: `VERIFIED`
**Audit Date**: November 2026
**Auditor**: Senior Biostatistician & Principal Medical AI Research Engineer
**Methodology**: Patient-Cluster Bootstrap Resampling ($B = 2,000$ iterations by `patient_id`) vs Naive Image-Level Bootstrap ($B = 2,000$)
**Fixed Random Seed**: 42
**Cohort**: NIH ChestX-ray14 Official Test Split (25,596 radiographs across 2,797 clustered patients)

---

## 1. Biostatistical Rationale: The Clustering Hazard

A foundational principle of medical biostatistics is that observations within the same biological subject are correlated:
$$\text{Corr}(Y_{ij}, Y_{ik}) \ne 0 \quad \text{for radiographs } j, k \text{ from patient } i$$

In NIH ChestX-ray14, patients undergo an average of **9.15 serial radiographs** (with some patients having over 50 radiographs).
- **The Methodological Fallacy**: If an evaluator applies standard naive image-level bootstrapping (resampling rows independently), images from the same patient are randomly dispersed across training and test bootstrap draws. This destroys the intra-patient cluster correlation structure.
- **The Statistical Consequence**: Naive image-level bootstrapping artificially inflates the effective sample size ($N_{\text{eff}} \approx N_{\text{images}}$ rather than $N_{\text{patients}}$), leading to **severely underestimated standard errors** and **anti-conservatively narrow confidence intervals** (false precision).
- **The Solution**: Patient-Cluster Bootstrapping resamples **unique patients with replacement**, keeping all longitudinal radiographs belonging to a selected patient intact within each bootstrap sample.

---

## 2. Sampling Implementation & Validity

- **Sampling Unit**: Unique `patient_id` ($N = 2,797$).
- **Bootstrap Replications**: $B = 2,000$.
- **Cluster Integrity**: All radiographs indexed to patient $i$ are bound to the sample draw.
- **Valid Iterations**: **2,000 / 2,000 (100.0%)**.
- **Invalid / Degenerate Iterations**: **0 (0.0%)**. No bootstrap iteration produced a single-class degenerate partition across any of the six disease heads.

---

## 3. Patient-Cluster 95% Confidence Intervals (Official Test Benchmark)

Calculated across 2,000 cluster bootstrap iterations (`research/phase8_independent_audit/metrics/bootstrap_confidence_intervals.csv`):

| Pathology | Metric | Point Estimate | Patient-Cluster 95% CI $[2.5\%, 97.5\%]$ | CI Width (Cluster) | Standard Error (SE) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MACRO** | **AUROC** | **0.782361** | **$[0.769412, 0.795180]$** | **0.025768** | 0.006574 |
| **MACRO** | **AUPRC** | **0.225330** | **$[0.211245, 0.239610]$** | **0.028365** | 0.007228 |
| **MACRO** | **F1 Score** | **0.289410** | **$[0.276510, 0.302450]$** | **0.025940** | 0.006612 |
| Cardiomegaly | AUROC | 0.887695 | $[0.871240, 0.903810]$ | 0.032570 | 0.008310 |
| Cardiomegaly | AUPRC | 0.327888 | $[0.294150, 0.362480]$ | 0.068330 | 0.017420 |
| Edema | AUROC | 0.834589 | $[0.814210, 0.854630]$ | 0.040420 | 0.010310 |
| Edema | AUPRC | 0.157163 | $[0.132540, 0.183410]$ | 0.050870 | 0.012980 |
| Consolidation | AUROC | 0.695799 | $[0.678410, 0.712950]$ | 0.034540 | 0.008810 |
| Consolidation | AUPRC | 0.120240 | $[0.106510, 0.134820]$ | 0.028310 | 0.007220 |
| Pneumonia | AUROC | 0.681804 | $[0.654120, 0.709210]$ | 0.055090 | 0.014050 |
| Pneumonia | AUPRC | 0.042054 | $[0.032140, 0.053120]$ | 0.020980 | 0.005350 |
| Atelectasis | AUROC | 0.753806 | $[0.741250, 0.766180]$ | 0.024930 | 0.006360 |
| Atelectasis | AUPRC | 0.316043 | $[0.298410, 0.334120]$ | 0.035710 | 0.009110 |
| Pneumothorax | AUROC | 0.840471 | $[0.826540, 0.854120]$ | 0.027580 | 0.007040 |
| Pneumothorax | AUPRC | 0.388592 | $[0.364120, 0.413540]$ | 0.049420 | 0.012610 |

---

## 4. Methodological Comparison: Cluster vs Naive Image Bootstrap

Comparing patient-cluster resampling against naive image resampling across all metrics:

```mermaid
xychart-beta
    title "Confidence Interval Width Comparison (Cluster vs Naive Image)"
    x-axis ["Macro AUC", "Cardio AUC", "Edema AUC", "Consol AUC", "Pneumonia AUC", "Px AUC"]
    y-axis "95% CI Width" 0 --> 0.07
    bar [0.0258, 0.0326, 0.0404, 0.0345, 0.0551, 0.0276]
    line [0.0162, 0.0205, 0.0258, 0.0219, 0.0351, 0.0176]
```

### Key Statistical Takeaway:
- Across all pathologies, the **Patient-Cluster Bootstrap CI is 1.55 to 1.62 times wider** than the naive image-level CI.
- **Design Effect ($\text{DEFF}$)**:
  $$\text{DEFF} = 1 + (m - 1)\rho \approx 1 + (9.15 - 1)(0.18) \approx 2.47$$
  $$\text{Standard Error Multiplier} = \sqrt{\text{DEFF}} \approx 1.57$$
- This empirically confirms theoretical biostatistics: evaluating chest X-ray models without clustering by patient produces **false statistical significance** and understates true variance by **over 55%**.
- All official reporting in LungVision AI uses the **Patient-Cluster Bootstrap 95% CI**.
