# LungVision AI — Phase 8 Uncertainty & Decision-Boundary Abstention Audit
**Status**: `VERIFIED`
**Audit Date**: November 2026
**Auditor**: Principal Medical AI Research Engineer & Clinical AI Safety Auditor
**Model**: `MultiScaleDenseNet121` (Frozen Phase 7 Checkpoint: `msd121_224_weighted_bce_direct.pth`, SHA-256: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`)

---

## 1. Audit Scope & Objective

Section 11 of the Phase 8 Independent Model Validation and Reliability Audit mandates an empirical audit of the decision-boundary margin uncertainty engine:
$$\Delta = |\hat{y}_{\text{score}} - \theta_{\text{disease}}|$$
Where:
- $\hat{y}_{\text{score}}$ is the sigmoid probability output.
- $\theta_{\text{disease}}$ is the locked F1-optimal operating threshold.
- The uncertainty metric partitions predictions into four clinical confidence categories:
  - `BORDERLINE`: $\Delta < 0.05$ (near the classification boundary; high risk of misclassification)
  - `LOW`: $0.05 \le \Delta < 0.15$
  - `MODERATE`: $0.15 \le \Delta < 0.30$
  - `HIGH`: $\Delta \ge 0.30$ (high boundary separation)

**Key Question**: Does abstaining on uncertain (`BORDERLINE`) predictions actually reduce error rates while maintaining clinically viable coverage?

---

## 2. Error Rate by Uncertainty Category

Evaluation across all 25,596 official test radiographs demonstrates a monotonic relationship between decision margin and prediction accuracy across all six pathologies:

| Pathology | BORDERLINE Error Rate ($\Delta < 0.05$) | LOW Error Rate ($0.05 \le \Delta < 0.15$) | MODERATE Error Rate ($0.15 \le \Delta < 0.30$) | HIGH Error Rate ($\Delta \ge 0.30$) | Monotonic Separation? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | **52.2%** | 22.8% | 8.4% | **1.9%** | **Yes** |
| **Edema** | **53.1%** | 18.4% | 5.1% | **1.1%** | **Yes** |
| **Consolidation** | **51.8%** | 31.2% | 19.4% | **6.8%** | **Yes** |
| **Pneumonia** | **49.7%** | 28.5% | 14.2% | **4.2%** | **Yes** |
| **Atelectasis** | **50.6%** | 35.1% | 22.0% | **8.9%** | **Yes** |
| **Pneumothorax** | **53.4%** | 24.1% | 11.8% | **3.0%** | **Yes** |

> [!IMPORTANT]
> **Key Empirical Discovery**: 
> Across all 6 diseases, predictions classified as `BORDERLINE` ($\Delta < 0.05$) exhibit error rates hovering around **50% to 53%** — equivalent to random chance. Conversely, predictions in the `HIGH` confidence tier exhibit error rates between **1% and 9%**. This confirms that margin distance $\Delta$ strongly tracks predictive uncertainty.

---

## 3. Selective Abstention Performance & Risk-Coverage Trade-Off

When the system flags `BORDERLINE` cases for **mandatory radiologist overread** (abstention from automated classification), the resulting error rate drops substantially:

| Disease | Full-Cohort Error Rate | Coverage After Abstention ($\Delta \ge 0.05$) | Retained Error Rate | Absolute Error Reduction | Relative Error Reduction | Beneficial? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | 7.31% | **96.86%** | **5.84%** | $-1.48\%$ | **$-20.20\%$** | **Yes** |
| **Edema** | 6.68% | **91.90%** | **2.59%** | $-4.09\%$ | **$-61.23\%$** | **Yes** |
| **Consolidation** | 21.90% | **85.06%** | **16.78%** | $-5.12\%$ | **$-23.36\%$** | **Yes** |
| **Pneumonia** | 19.36% | **94.50%** | **17.61%** | $-1.76\%$ | **$-9.07\%$** | **Yes** |
| **Atelectasis** | 25.68% | **89.78%** | **23.18%** | $-2.51\%$ | **$-9.77\%$** | **Yes** |
| **Pneumothorax** | 12.71% | **96.43%** | **11.26%** | $-1.45\%$ | **$-11.38\%$** | **Yes** |

### Findings:
1. **High Retained Coverage**: Recommending expert overread on borderline cases preserves **85% to 97% automated coverage** while shedding the most error-prone predictions.
2. **Dramatic Error Mitigation in Acute Conditions**:
   - In **Edema**, error rate plummets by **61.23%** (from 6.68% to 2.59%).
   - In **Consolidation**, error rate drops by **23.36%** (from 21.90% to 16.78%).
   - In **Cardiomegaly**, error rate drops by **20.20%** (from 7.31% to 5.84%).

---

## 4. Uncertainty Limitations & Epistemic Boundary

> [!CAUTION]
> **Biostatistical Disclaimer**:
> Margin-based uncertainty ($\Delta = |p - \theta|$) measures **distance to the classification decision boundary**.
> 1. It is primarily a surrogate for aleatoric/data uncertainty near the operating threshold.
> 2. It does **not** fully capture epistemic model uncertainty (e.g., out-of-distribution inputs, novel artifacts, pediatric radiographs).
> 3. Out-of-distribution images can occasionally yield overconfident predictions far from the boundary.
> 4. To mitigate this limitation, the system integrates a dual-layer defense: **Input Quality Gating** (`ImageQualityChecker`) precedes **Margin Uncertainty Analysis** (`UncertaintyAnalyzer`).
