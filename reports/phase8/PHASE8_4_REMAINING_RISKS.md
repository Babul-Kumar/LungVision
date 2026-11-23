# LungVision AI — Phase 8.4: Remaining Risks, Governance & Clinical Boundaries

**Document:** `PHASE8_4_REMAINING_RISKS.md`  
**Phase:** Phase 8.4 — Root-Cause Prediction Reliability Investigation  
**Date:** 2026-11-20  
**Repository:** https://github.com/Babul-Kumar/LungVision.git  
**Branch:** `phase8.4-prediction-reliability-investigation`  
**Status:** FORMAL RISK REGISTER & REGULATORY MITIGATION FRAMEWORK  

---

## 1. Executive Summary: The Three Tiers of AI Reliability

A central mandate of Phase 8.4 is to distinguish clearly between **software correctness**, **statistical performance**, and **clinical validity**:

```
┌────────────────────────────────────────────────────────────────────────┐
│ 1. SOFTWARE CORRECTNESS (VERIFIED & RESOLVED)                          │
│    - Singleton lifecycle, deterministic preprocessing, PyTorch forward │
│      pass verified, zero caching, zero mock stubs, 270/270 tests pass.  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Supported by
┌───────────────────────────────────▼────────────────────────────────────┐
│ 2. STATISTICAL PERFORMANCE (CHARACTERIZED & BOUNDED)                   │
│    - Macro AUROC 0.8197 (Val), 0.7824 (Test).                          │
│    - Uncalibrated raw sigmoid scores from weighted BCE (overconfidence)│
│    - Severe precision penalty from low prevalence (Pneumonia 4.54% PPV)│
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Constrained by
┌───────────────────────────────────▼────────────────────────────────────┐
│ 3. CLINICAL VALIDITY (STRICTLY RESEARCH-USE-ONLY)                      │
│    - High anatomical overlap in opacity cluster (Pneumonia/Consol/Edema)│
│    - Confounded by NLP label noise and acquisition projection (AP vs PA)│
│    - NOT AN AUTONOMOUS DIAGNOSTIC DEVICE. MANDATORY RADIOLOGIST REVIEW.│
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Active Technical Risk Register

| Risk ID | Category | Description | Severity | Likelihood | Mitigation Strategy |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **RSK-8.4-01** | Clinical Safety | Low Pneumonia Precision ($4.54\%$) causing clinician alarm fatigue | **High** | **High** | Introduce multi-tier Operating Points; avoid hard binary alerts; display decision margins. |
| **RSK-8.4-02** | Diagnostic | Direct $224 \times 224$ squashing distorts CTR on $14 \times 17$ films by $+21.9\%$ | **Medium** | **High** | Implement aspect-ratio preserving Letterbox padding in Phase 9. |
| **RSK-8.4-03** | Statistical | Raw output probabilities inflated by $+\ln(pos\_weight)$ logit shift | **High** | **Certain** | Implement post-hoc Platt scaling / temperature scaling; do not display raw percentage scores as probabilities. |
| **RSK-8.4-04** | Dataset | NIH "Infiltration" label causes hundreds of pseudo-false positives for Pneumonia | **Medium** | **High** | Implement probabilistic label smoothing for co-occurring opacity tags in Phase 9. |
| **RSK-8.4-05** | Explainability | Grad-CAM gradient spikes on ECG wires, lateral tags, and endotracheal tubes | **Medium** | **Moderate** | Display mandatory UI warning that heatmaps represent gradient flow, not verified biological lesions. |
| **RSK-8.4-06** | Ingestion | Direct processing of unwindowed 16-bit DICOMs causes dynamic range clipping | **Medium** | **Moderate** | Enforce DICOM VOI LUT windowing and `MONOCHROME1` inversion prior to tensor conversion. |

---

## 3. Deep-Dive on Specific Clinical Risks

### RSK-8.4-01: The Clinical Reality of Pneumonia Detection
- In our audit of $25,596$ test radiographs, true pneumonia prevalence is only $2.17\%$ ($555$ cases).
- At this low prevalence, even with $81.55\%$ specificity and $39.64\%$ sensitivity, the model generates **$4,621$ False Positives**!
- That means for every **1 true pneumonia detected, ~21 false alarms are generated**.
- **Clinical Danger:** If deployed in an emergency department with an automated alert sound or banner, physicians will quickly suffer alarm fatigue and disable or ignore the tool.
- **Remedy:** The UI must frame predictions as **Continuous Risk Indices** (e.g. "Low Parenchymal Risk", "Intermediate Suspicion", "Elevated Parenchymal Opacity") and encourage correlating with clinical findings (fever, leukocytosis, crackles on auscultation).

### RSK-8.4-02: Morphological Distortion in Non-Square Radiographs
- Standard computed radiography cassettes are $35 \times 43\text{ cm}$ ($14 \times 17\text{ inches}$), yielding an aspect ratio of $0.814$.
- Direct squashing to a square matrix artificially widens the heart by $>20\%$.
- A borderline patient with a true normal CTR of $0.46$ is visually stretched to a CTR of $0.46 \times 1.22 = 0.56$, crossing the diagnostic threshold for Cardiomegaly!
- **Remedy:** Moving to uniform aspect-ratio scaling with Letterbox padding will eliminate this geometric artifact.

---

## 4. Regulatory Boundaries & Operational Safeguards

1. **Research Use Only (RUO):** LungVision AI is an experimental decision-support research engine developed to evaluate computer vision methodologies on public chest imaging benchmarks.
2. **Exclusion of Autonomous Medical Decision-Making:**
   - Under no circumstances should LungVision AI outputs be used to initiate, alter, or withhold patient pharmacotherapy, invasive procedures, or hospital discharge without direct over-read by a licensed radiologist or attending physician.
3. **Traceability:**
   - Every inference response embeds the immutable checkpoint hash `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` and sub-stage microsecond telemetry, guaranteeing auditability for institutional review boards (IRBs) and scientific peers.
