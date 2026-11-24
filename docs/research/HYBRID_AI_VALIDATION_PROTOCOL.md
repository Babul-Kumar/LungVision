# LungVision AI — Hybrid Clinical AI Research Validation Protocol

**Document Version:** 1.0  
**Module Implementation:** `backend/services/hybrid_evidence/validation_benchmark.py`  
**Runner Script:** `scripts/evaluation/run_hybrid_validation.py`

---

## 1. Central Research Question

> **Does pairing the existing 5-model LungVision ML screening pipeline with an approved secondary clinical imaging AI service reduce false-positive findings without producing an unacceptable increase in false negatives?**

Per scientific integrity rules, **no efficacy gain is claimed** prior to executing this protocol on an external, independent, held-out, radiologist-adjudicated dataset with an approved clinical AI provider.

---

## 2. Four Comparative Study Arms

1. **Arm 1 — ML-Only Baseline (`ml_only`):** Existing frozen 5-model LungVision AI pipeline using locked threshold profiles (`models/threshold_profiles.json`). Models remain unmodified and unfrozen-weights are never retrained.
2. **Arm 2 — Secondary Clinical AI-Only (`ai_only`):** Approved external medical imaging SaMD provider output (`SUPPORTS` treated as screen-positive for that supported pathology).
3. **Arm 3 — Strict Agreement Subset (`agreement_only`):** Positive only when ML exceeds configured threshold **AND** secondary AI returns `SUPPORTS`. Evaluates specificity/precision improvement vs missed-case (`FNR`) risk.
4. **Arm 4 — Full Hybrid Evidence Policy (`full_hybrid_policy`):** Flags positive consensus AND routes single-system disagreements (`DISAGREEMENT_ML_POSITIVE`, `DISAGREEMENT_AI_POSITIVE`) cleanly to clinician review queues without discarding either branch's evidence.

---

## 3. Dataset, Split & Adjudication Requirements

- **Patient-Level Isolation:** Enforced programmatically via `enforce_patient_level_separation(dev_patient_ids, evaluation_patient_ids)`. Any overlapping `patient_id` raises `ValueError` fail-closed.
- **External Cohort Requirement:** Validate on an external multi-site chest radiograph dataset (distinct from NIH ChestX-ray14 and IN-CXR training partitions, e.g., held-out VinDr-CXR or site-adjudicated Indian/hospital screening cohort).
- **Reference Standard:** Multi-radiologist consensus adjudication (rather than NLP-extracted radiology report labels alone) for all 6 evaluated pathologies (`Cardiomegaly`, `Edema`, `Consolidation`, `Pneumonia`, `Atelectasis`, `Pneumothorax`).
- **Pre-Specified Subgroups:** Projection (`PA` vs `AP` portable), care setting (outpatient screening vs ICU/ER), age group, and image quality/contrast deciles.

---

## 4. Metrics & Statistical Inference

Computed deterministically in `validation_benchmark.py`:
- **Discrimination & Contingency:** Sensitivity (`TPR`), Specificity (`TNR`), Precision (`PPV`), Negative Predictive Value (`NPV`), False Positive Rate (`FPR`), False Negative Rate (`FNR`), AUROC, and AUPRC (on continuous ML scores).
- **Calibration (ML Arms):** Brier Score and 10-bin Expected Calibration Error (`ECE`) strictly for continuous ML probabilities (secondary qualitative states are never converted into synthetic probabilities).
- **Concordance:** Inter-system agreement via Cohen's kappa (`compute_cohens_kappa`).
- **Confidence Intervals:** Non-parametric **patient-cluster bootstrap** (`patient_cluster_bootstrap_ci`, resampling whole `patient_id` clusters with replacement) reporting empirical 95% CI bounds.
- **Trade-Off Reporting (`research_question_tradeoff`):** Explicitly quantifies `agreement_vs_ml_fpr_delta` and `agreement_vs_ml_fnr_delta` per disease and overall.

---

## 5. Remaining Work Before Clinical Deployment Claim

1. Institutional B2B contracting and CDSCO/regulatory authorization of secondary CXR SaMD provider.
2. Prospective or retrospective multi-reader execution on external radiologist-adjudicated test images using `run_hybrid_validation.py`.
3. Clinical safety committee review confirming `agreement_vs_ml_fnr_delta` stays within pre-specified non-inferiority safety margin before altering hospital escalation workflows.
