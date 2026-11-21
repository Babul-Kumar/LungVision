# LUNGVISION AI — PHASE 9.4 ERRATA REPORT

**Audit Date:** 2026-11-21  
**Target Reference:** Phase 9.4 Verification & Phase 9.3 Reports  
**Status:** ALL INCONSISTENCIES RESOLVED & RECONCILED  

---

### 1. CheXpert Pneumothorax versus Pneumonia Bootstrap Failure Counts
- **Issue in Previous Texts:** Prior summaries contained ambiguity between local cohort bootstrap failures and external CheXpert bootstrap failures, occasionally misattributing single-class draw failures to Pneumonia instead of Pneumothorax.
- **Forensic Truth on CheXpert (N=202 cases, 200 patients):**
  - **Pneumothorax ($N_{pos} = 7$ across 6 unique patients):** In 1,000 patient-clustered bootstrap replicates (`seed=42`), exactly **1 replicate** (Resample #829) drew zero positive patients. Hence, valid AUROC replicates = **999 / 1,000** (1 failed draw).
  - **Pneumonia ($N_{pos} = 8$ across 8 unique patients):** In 1,000 patient-clustered bootstrap replicates (`seed=42`), **0 replicates** drew zero positive patients. Hence, valid AUROC replicates = **1,000 / 1,000** (0 failed draws).
- **Forensic Truth on Local 200 Cohort (`sample data/`, 199 patients):**
  - Cardiomegaly ($N_{pos} = 2$): **131 failed resamples** (valid = 869 / 1,000) due to 1.0% prevalence.
  - Pneumonia ($N_{pos} = 3$): **39 failed resamples** (valid = 961 / 1,000).
  - Edema ($N_{pos} = 4$): **3 failed resamples** (valid = 997 / 1,000).
  - Pneumothorax ($N_{pos} = 9$): **0 failed resamples** (valid = 1,000 / 1,000).
- **Resolution:** The CheXpert external cohort has exactly **1 failed resample for Pneumothorax and 0 for Pneumonia**. The local cohort had **39 failed resamples for Pneumonia and 0 for Pneumothorax**. These distributions are now distinct and explicitly decoupled.

---

### 2. Preliminary versus Corrected AUROC Values
In the Phase 9.3 markdown draft summary (`reports/phase9_3/audit_summary.md`), preliminary placeholder numbers were printed in markdown tables that differed from the true computed outputs in `external_evaluation.json`.

| Disease | Preliminary Draft Value | Recomputed & Corrected AUROC | Cause of Discrepancy |
| :--- | :---: | :---: | :--- |
| **Cardiomegaly** | 0.792 | **0.8028** | Preliminary draft placeholder vs. final evaluation run |
| **Edema** | 0.737 | **0.7371** | Exact match (delta = 0.0001) |
| **Consolidation** | 0.681 | **0.8028** | Erroneous draft placeholder (0.681); actual data is 0.8028 |
| **Pneumonia** | 0.535 | **0.5348** | Exact match (delta = 0.0002) |
| **Atelectasis** | 0.693 | **0.6925** | Exact match (delta = 0.0005) |
| **Pneumothorax** | 0.613 | **0.6132** | Exact match (delta = 0.0002) |

---

### 3. Denominators for Sensitivity and Specificity
- **Pneumothorax Specificity Error:** In preliminary text, Pneumothorax specificity at threshold 0.5825 was stated as `66.8%`.
- **Mathematical Audit:**
  - TN = 135, FP = 60 => True Negatives + False Positives = 195.
  - True Specificity formula: TN / (TN + FP) = 135 / 195 = 69.23%.
  - Root cause of `66.8%`: An erroneous calculation divided TN by the total cohort size (N=202): 135 / 202 = 66.83% ~ 66.8%. Dividing TN by total cohort size measures the Negative Classification Fraction of the population, NOT Specificity.
  - Correct Specificity at NIH threshold ($	au = 0.5825$): **69.23%** (135 / 195).
  - Correct Specificity at F1 threshold ($	au = 0.7700$): **87.69%** (171 / 195).
- **All Disease Denominators on CheXpert (Total N = 202):**
  - Cardiomegaly: Sens denom = 66 ($TP=6, FN=60$), Spec denom = 136 ($TN=132, FP=4$)
  - Edema: Sens denom = 42 ($TP=3, FN=39$), Spec denom = 160 ($TN=160, FP=0$)
  - Consolidation: Sens denom = 32 ($TP=14, FN=18$), Spec denom = 170 ($TN=153, FP=17$)
  - Pneumonia: Sens denom = 8 ($TP=1, FN=7$), Spec denom = 194 ($TN=188, FP=6$)
  - Atelectasis: Sens denom = 75 ($TP=15, FN=60$), Spec denom = 127 ($TN=117, FP=10$)
  - Pneumothorax: Sens denom = 7 ($TP=3, FN=4$), Spec denom = 195 ($TN=135, FP=60$)

---

### 4. CheXpert Cohort Sample and Patient Counts & Exclusions
- **Raw CheXpert Validation Cohort:** 234 total chest radiographs from 200 patients.
- **Exclusions:** Exactly **32 lateral radiographs** (`Path` ending in `_lateral.jpg` / `Frontal/Lateral == "Lateral"`) were excluded prior to evaluation. The Phase 7 `MultiScaleDenseNet121` model is trained and validated strictly on frontal projections (AP and PA).
- **Retained Frontal Images:** Exactly **202 frontal chest radiographs** (169 AP, 33 PA).
- **Total Unique Patients:** Exactly **200 unique patients**.
- **Multi-image Patients:** Exactly two patients have 2 frontal studies:
  1. `patient64541`: `study1/view1_frontal.jpg`, `study1/view2_frontal.jpg`
  2. `patient64740`: `study1/view1_frontal.jpg`, `study1/view2_frontal.jpg`
- **Exclusion Rate:** 32 / 234 = 13.68% (all due to non-frontal view orientation; zero cases excluded due to corrupted files or missing labels).

---

### 5. External Cohort Label Provenance
- The 202-case cohort is the official Stanford CheXpert validation dataset.
- Ground truth was established by **independent review by 3 board-certified radiologists** with consensus resolution.
- Unlike the CheXpert training sets which contain NLP-mined uncertain labels (`-1`), the official 202-case validation cohort contains **zero `-1` uncertain labels**; all ground truth labels are strictly binary (`0.0` or `1.0`).
