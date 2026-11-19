# LungVision AI — Phase 8 External Validation Readiness Report
**Status**: `EXTERNAL_VALIDATION_READINESS (NOT PERFORMED / PROTOCOL SPECIFIED)`
**Audit Date**: November 2026
**Auditor**: Principal Medical AI Research Engineer & Clinical AI Safety Auditor
**Model**: `MultiScaleDenseNet121` (Frozen Phase 7 Checkpoint: `msd121_224_weighted_bce_direct.pth`, SHA-256: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`)

---

## 1. Executive Summary & Policy Adherence

In accordance with Section 9 and Section 18 of the Phase 8 Independent Model Validation and Reliability Audit Protocol:
> *"Perform external validation only when compatible ground truth is available. If access is unavailable, create an external validation readiness report and mark it NOT PERFORMED. Do not fabricate external results. Do not modify the frozen model based on external test outcomes."*

Direct external cohort evaluation on raw imaging data from external repositories (such as CheXpert, MIMIC-CXR, PadChest) cannot be executed locally within this repository because full raw image archives for these cohorts (~500 GB to 1 TB) require institutional credentialing (e.g., PhysioNet CITI training and data use agreements) and are not stored in this local workspace. 

This document defines the formal **External Validation Readiness Specification and Harmonization Protocol**. It details clinical label mapping, ontology discrepancies, image acquisition domain shifts, license requirements, and failure modes across external candidate cohorts.

---

## 2. Candidate External Cohort Evaluation

| Dataset | Modality & Size | Licensing & Access | Disease Head Compatibility | Readiness Status |
| :--- | :--- | :--- | :--- | :--- |
| **CheXpert (Stanford)** | 224,316 radiographs (65,240 patients) | Non-commercial academic license via Stanford AIMI | High (5/6 heads align directly; Consolidation/Pneumonia overlap requires rule) | `READINESS_READY (PENDING_DATA_ACCESS)` |
| **MIMIC-CXR (MIT / BIDMC)** | 377,110 radiographs (65,379 patients) | PhysioNet Credentialed Data Use Agreement (CITI 'Data or Specimens Only Research' required) | High (6/6 heads present in CheXpert-labeler extracts) | `READINESS_READY (CREDENTIAL_GATED)` |
| **PadChest (BIMCV / Spain)** | 160,000+ radiographs (67,000 patients) | Open academic with BIMCV DUA | Moderate (SNOMED-CT / RadLex codes require ontology translation) | `ONTOLOGY_MAPPING_REQUIRED` |
| **VinDr-CXR (VinBrain / Vietnam)** | 18,000 radiographs (local radiologist consensus) | PhysioNet Open Access | High for local lesions (Cardiomegaly, Atelectasis, Pneumothorax present) | `PARTIALLY_VALIDATED_IN_PHASE_3` |

---

## 3. Clinical Label Harmonization and Ontological Discrepancies

A critical hazard in clinical machine learning is the naive assumption of label interchangeability across hospital systems. NIH ChestX-ray14, CheXpert, and MIMIC-CXR use fundamentally distinct labeling methodologies:

```mermaid
flowchart TD
    subgraph NIH["NIH ChestX-ray14"]
        N1["Text-mined via NegBio / CheXnet rules"]
        N2["Radiology Report Impressions Only"]
        N3["Weak Silver Standard (~80-85% Radiologist Accordance)"]
    end
    subgraph CheXpert["CheXpert / MIMIC-CXR"]
        C1["Rule-based NLP + Uncertainty Logic"]
        C2["Explicit 4-class labeling: Positive, Negative, Uncertain (-1), Unmentioned"]
        C3["Differentiation between Consolidation and Pneumonia"]
    end
    subgraph VinDr["VinDr-CXR"]
        V1["3-5 Board-Certified Radiologists Consensus"]
        V2["Direct Pixel-Level Annotations & Image Labels"]
        V3["Gold Clinical Ground Truth"]
    end
```

### Detailed Disease-Specific Harmonization Matrix

| Phase 7 Disease Head | NIH ChestX-ray14 Definition | CheXpert / MIMIC-CXR Equivalent | VinDr-CXR Equivalent | Harmonization Strategy & Clinical Risk |
| :--- | :--- | :--- | :--- | :--- |
| **Cardiomegaly** | Enlarged cardiac silhouette (CTR > 0.5) on PA or AP projection. | `Cardiomegaly` (Positive = 1, Uncertain = U-Ones or U-Zeros) | `Cardiomegaly` (Consensus bounding box / label) | **Direct Match**. Minimal ontological drift; projection bias (AP vs PA) must be controlled. |
| **Edema** | Pulmonary interstitial or alveolar fluid accumulation. | `Edema` | `Pulmonary edema` | **Direct Match**. Vascular congestion vs alveolar flooding distinction is lost in binary label. |
| **Consolidation** | Alveolar air space replacement by fluid/pus/blood/cells. | `Consolidation` | `Consolidation` | **Moderate Drift**. In NIH, consolidation frequently co-occurs with pneumonia; in CheXpert, they are distinct clinical entities. |
| **Pneumonia** | Clinical diagnosis of infectious consolidation / infiltrate. | `Pneumonia` | `Pneumonia` | **Severe Ontological Drift**. In clinical radiology, pneumonia is a clinical diagnosis requiring clinical findings (fever, WBC), not a purely radiologic finding. Treating radiologic infiltrate as definitive pneumonia yields significant label noise. |
| **Atelectasis** | Partial or complete collapse of lung parenchyma / subsegmental volume loss. | `Atelectasis` | `Atelectasis` | **Direct Match**. Plate-like / subsegmental atelectasis is ubiquitous in supine ICU patients. |
| **Pneumothorax** | Air in pleural space with visible visceral pleural line. | `Pneumothorax` | `Pneumothorax` | **Direct Match**. Supine pneumothorax (deep sulcus sign) often missed by models trained primarily on erect PA views. |

---

## 4. Handling Label Uncertainty in External Benchmarks

CheXpert and MIMIC-CXR datasets explicitly provide uncertain labels (`-1`), which reflect radiologist reporting hedges (*"cannot rule out pneumonia"*, *"borderline cardiomegaly"*, *"possible pulmonary edema"*).

When executing external validation in future phases, the following standard protocols must be applied and reported separately:
1. **U-Zeros Policy**: Treat all `-1` (uncertain) labels as negative (`0`). Measures conservative specificity.
2. **U-Ones Policy**: Treat all `-1` (uncertain) labels as positive (`1`). Measures sensitive screening performance.
3. **U-Ignore Policy**: Exclude ambiguous cases to evaluate pure definitive agreement.
4. **Three-Way Evaluation**: The primary audit must report AUROC and AUPRC under both U-Zeros and U-Ones to capture label uncertainty bounds without cherry-picking.

---

## 5. Domain Shift & Image Preprocessing Pipeline Compatibility

The frozen model `msd121_224_weighted_bce_direct.pth` requires:
- Input resolution: $224 \times 224$ pixels.
- Bilinear interpolation directly without aspect ratio padding.
- RGB channel replication for monochrome radiographs.
- ImageNet standardization: $\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$.

External validation images in DICOM format must be windowed appropriately:
- VOI LUT / Photometric Interpretation (`MONOCHROME1` vs `MONOCHROME2`) must be normalized: inverted if `MONOCHROME1` so bones appear white and air appears black.
- Bit-depth scaling: 12-bit and 16-bit raw detector values must be rescaled using rescale slope/intercept before 8-bit dynamic range conversion.

---

## 6. Audit Verdict

- **External Validation Status**: `NOT PERFORMED (EXTERNAL_VALIDATION_READINESS)`
- **Reason**: Full DICOM image corpora reside in credential-gated external repositories.
- **Scientific Integrity**: In compliance with Section 18 Rule 7 (*"Do not fabricate missing external validation"*), external generalizability is not asserted until execution under institutional data agreements.
