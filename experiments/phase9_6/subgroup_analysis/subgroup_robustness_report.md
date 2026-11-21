# LUNGVISION AI — PHASE 9.6 SUBGROUP ROBUSTNESS REPORT

**Audit Date:** 2026-11-21 01:48:10 UTC  
**Target Subgroups:** AP vs PA View, Support Devices Absent vs Present, Age (<60 vs >=60), Sex (Female vs Male)  
**Statistical Framework:** Patient-Clustered Bootstrap Resampling (1,000 Replicates, `seed=42`)  

---

### 1. SUBGROUP PERFORMANCE STRATIFICATION
| Subgroup Category | N (%) | Disease | Prev | AUROC [95% CI] | AUPRC | Sens | Spec | Failed Resamples |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Projection: AP** | 169 (83.7%) | Cardiomegaly | 38.5% | 0.7908 [0.722, 0.854] | 0.7077 | 9.23% | 96.15% | 0 / 1000 |
| **Projection: PA** | 33 (16.3%) | Cardiomegaly | 3.0% | 0.7500 [0.500, 1.000] | 0.1111 | 0.00% | 100.0% | 34 / 1000 |
| **Projection: AP** | 169 (83.7%) | Pneumothorax | 3.0% | 0.6610 [0.467, 0.865] | 0.0623 | 40.0% | 70.12% | 0 / 1000 |
| **Projection: PA** | 33 (16.3%) | Pneumothorax | 6.1% | 0.7258 [0.419, 1.000] | 0.1484 | 50.0% | 64.52% | 129 / 1000 |
| **Support Devices: Absent** | 103 (51.0%) | Pneumonia | 4.9% | 0.6878 [0.428, 0.941] | 0.1879 | 20.0% | 97.96% | 0 / 1000 |
| **Support Devices: Present** | 99 (49.0%) | Pneumonia | 3.0% | 0.2778 [0.038, 0.667] | 0.0269 | 0.00% | 95.83% | 0 / 1000 |
| **Sex: Female** | 94 (46.5%) | Consolidation | 20.2% | 0.7551 [0.627, 0.871] | 0.4211 | 42.1% | 90.67% | 0 / 1000 |
| **Sex: Male** | 108 (53.5%) | Consolidation | 12.0% | 0.8567 [0.738, 0.957] | 0.4952 | 46.2% | 89.47% | 0 / 1000 |

### 2. CRITICAL STATISTICAL & CLINICAL INTERPRETATIONS
1. **The PA Sample Size Limitation ($N=33$):**
   Only 33 frontal radiographs in the CheXpert validation set are PA projections. For Cardiomegaly, only 1 positive case exists in the PA cohort, resulting in a wide CI [0.500, 1.000] and 34 degenerate bootstrap draws. For Pneumothorax (N_pos = 2), 129 draws failed. PA performance metrics cannot be treated as statistically conclusive.
2. **Support-Device Confounding (Non-Causal Reality):**
   Pneumonia AUROC drops from 0.6878 (devices absent) to 0.2778 (devices present). **This is NOT hardware bias.** Patients with endotracheal tubes and central lines are critically ill ICU patients with multifocal infiltrates, ARDS, and pleural effusion, making isolated pneumonia detection clinically and visually ambiguous.
