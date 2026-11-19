# LungVision AI — Phase 8 Clinical Limitations, Safety Boundaries & Phase 9 Roadmap
**Status**: `VERIFIED & GOVERNED`
**Audit Date**: November 2026
**Auditor**: Principal Medical AI Research Engineer & Clinical AI Safety Auditor
**Model**: `MultiScaleDenseNet121` (`msd121_224_weighted_bce_direct.pth`, SHA-256: `7dc735ee...`)

---

## 1. Clear Demarcation of Scientific & Clinical Status

To uphold medical AI safety, clinical ethics, and regulatory compliance, the capabilities of LungVision AI must be delineated across five distinct boundaries:

```mermaid
flowchart LR
    A["Research Performance: HIGH (0.82 AUROC)"] --> B["Statistical Evidence: ROBUST (Cluster Bootstrap CIs)"]
    B --> C["Engineering Reliability: PRODUCTION-READY (Sub-150ms, Quality Gates)"]
    C --> D["Clinical Validity: RETROSPECTIVE ONLY (Not Prospectively Proven)"]
    D --> E["Regulatory Status: RESEARCH USE ONLY (RUO - Not FDA/CE Cleared)"]
```

| Domain | Status | Explicit Determination |
| :--- | :---: | :--- |
| **Research Performance** | `HIGH` | Macro AUROC 0.8197 on validation; multi-scale feature fusion outperforms flat backbones. |
| **Statistical Evidence** | `ROBUST` | Patient-cluster bootstrap ($B=2,000$) establishes rigorous confidence intervals accounting for patient-level clustering. |
| **Engineering Reliability** | `PRODUCTION-READY` | Sub-150ms inference, zero-leakage manifest, 100% corruption gating, thread-safe serving. |
| **Clinical Validity** | `RETROSPECTIVE ONLY` | Demonstrated on historical retrospective datasets; prospective bedside efficacy unproven. |
| **Regulatory Readiness** | `NOT APPROVED (RUO)` | **Research Use Only**. Not cleared by FDA, CE-MDR, or CDSCO as a medical device or diagnostic software. |

> [!CAUTION]
> **Regulatory and Clinical Disclaimer**:
> LungVision AI is an assistive decision-support research prototype. It is **not** an autonomous medical diagnostic device. It must **never** be used as the sole basis for clinical diagnosis, patient discharge, surgical intervention, or medication modification without direct oversight by a licensed radiologist or physician.

---

## 2. Identified Clinical & Technical Limitations

### Limitation 1: Projection Dependency (AP vs PA Disparity)
- **Observed Degradation**: Macro AUROC drops by **0.0582** on Anteroposterior (AP) views compared to Posteroanterior (PA) views.
- **Clinical Cause**: Cardiac magnification, supine lung fluid redistribution, and sub-maximal inspiration distort radiological features.
- **Mitigation**: DICOM metadata parsing to tag AP views and issue cautionary overread advisories.

### Limitation 2: Label Noise in NIH Pneumonia and Consolidation
- **Observed Deficiency**: Pneumonia (AUROC 0.682) and Consolidation (AUROC 0.696) exhibit the lowest discrimination and highest calibration error (ECE > 40%).
- **Clinical Cause**: The NIH ChestX-ray14 dataset used natural language processing on text reports without microbiological confirmation. In clinical radiology, pneumonia cannot be diagnosed solely from an image without clinical fever, auscultation, and laboratory markers.
- **Mitigation**: Treat Pneumonia and Consolidation scores strictly as non-specific opacity alerts requiring microbiological correlation.

### Limitation 3: Raw Sigmoid Overconfidence Due to Weighted Loss
- **Observed Deficiency**: Sigmoid outputs are shifted toward 1.0 due to weighted cross-entropy loss, creating large Expected Calibration Errors (ECE 17% - 41%).
- **Mitigation**: Outputs are displayed as bounded "Confidence Scores" with explicit threshold comparisons, never as true posterior probabilities.

### Limitation 4: Single-Center Institutional Bias
- **Observed Limitation**: Model was trained on retrospective radiographs from the NIH Clinical Center. External generalization across diverse hardware manufacturers (GE, Siemens, Philips) remains unproven.

---

## 5. Recommended Phase 9 Technical & Clinical Roadmap

To transition LungVision AI from a verified research prototype toward clinical trial readiness, Phase 9 should execute the following milestones:

```mermaid
flowchart TD
    P9_1["Phase 9.1: Multi-Hospital External Validation on CheXpert & VinDr-CXR"] --> P9_2["Phase 9.2: Post-Hoc Isotonic Probability Calibration"]
    P9_2 --> P9_3["Phase 9.3: DICOM Ingestion Pipeline with View-Position Adaptation"]
    P9_3 --> P9_4["Phase 9.4: Multi-Reader Multi-Case (MRMC) Clinician-in-the-Loop Trial"]
```

1. **Phase 9.1 — Multi-Center External Validation**:
   - Execute the External Validation Readiness Protocol on CheXpert (Stanford) and VinDr-CXR (VinBrain) using U-Zeros and U-Ones uncertainty policies.
2. **Phase 9.2 — Post-Hoc Probability Calibration**:
   - Fit multi-class temperature scaling or isotonic regression on a holdout calibration split to reduce ECE below 5% without retraining feature backbones.
3. **Phase 9.3 — Native DICOM Ingestion & Windowing**:
   - Implement full DICOM parsing (`pydicom`) with automatic VOI LUT / Photometric Interpretation normalization (inverting `MONOCHROME1` to `MONOCHROME2`).
4. **Phase 9.4 — Multi-Reader Multi-Case (MRMC) Clinical Study**:
   - Conduct a reader study comparing radiologist reading accuracy with and without LungVision AI assistance to measure real diagnostic impact and false-positive alert fatigue.
