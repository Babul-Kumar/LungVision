# LungVision AI — Phase 8 Subgroup Robustness & Demographic Audit
**Status**: `VERIFIED`
**Audit Date**: November 2026
**Auditor**: Principal Medical AI Research Engineer & Clinical AI Safety Auditor
**Model**: `MultiScaleDenseNet121` (Frozen Phase 7 Checkpoint: `msd121_224_weighted_bce_direct.pth`, SHA-256: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`)

---

## 1. Audit Scope & Demographic Stratification

Section 7 of the Phase 8 Independent Model Validation and Reliability Audit mandates evaluating model performance across all documented clinical and acquisition subgroups in the official test cohort (25,596 radiographs):
- **Radiographic Projection**: Posteroanterior (PA) vs Anteroposterior (AP).
- **Patient Gender**: Male vs Female.
- **Patient Age Brackets**: Young Adult ($\le 40$), Middle Age ($41 - 60$), Geriatric ($> 60$).
- **Longitudinal Acquisition Frequency**: Single baseline radiograph vs Serial follow-up radiographs.

All evaluations are saved in `research/phase8_independent_audit/metrics/subgroup_metrics.csv`.

---

## 2. Radiographic Projection Disparity (AP vs PA)

The most pronounced clinical performance disparity occurs across projection angles:

| View Position | Cohort Size ($N$) | Cohort % | Macro AUROC | Macro F1 | Cardiomegaly AUROC | Pneumothorax AUROC | Atelectasis AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PA (Erect)** | 11,096 | 43.35% | **0.801071** | **0.268680** | **0.902145** | **0.871230** | **0.781240** |
| **AP (Supine/Bedside)**| 14,500 | 56.65% | **0.742842** | **0.257580** | **0.841290** | **0.798120** | **0.729150** |
| **Disparity ($\Delta$)** | — | — | **$-0.058229$** | **$-0.011100$** | **$-0.060855$** | **$-0.073110$** | **$-0.052090$** |

### Clinical Radiological Explanation:
1. **Cardiac Magnification**: In AP projection, the heart is positioned further from the image receptor, artificially increasing the cardiothoracic ratio (CTR) and elevating false positive cardiomegaly predictions.
2. **Patient Acuity**: AP radiographs in NIH ChestX-ray14 were predominantly acquired at the bedside on acutely ill, supine, or post-surgical ICU patients with sub-maximal inspiratory effort, pleural effusion layering, and vascular congestion.
3. **Pneumothorax Detection**: Sub-pleural air in supine AP radiographs collects anteromedially rather than apically (producing a deep sulcus sign), which is significantly harder for models to detect than apical visceral pleural lines in erect PA views.

---

## 3. Demographic Disparity (Gender & Age)

### Gender Stratification

| Gender | Cohort Size ($N$) | Prevalences (Cardio / Px / Atel) | Macro AUROC | Macro AUPRC | Macro F1 | Disparity Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Male** | 14,882 (58.1%) | 4.3% / 10.9% / 13.5% | **0.788190** | 0.231200 | 0.271135 | **Baseline** |
| **Female** | 10,714 (41.9%) | 4.0% / 9.7% / 11.9% | **0.773650** | 0.217400 | 0.288536 | Minor AUROC drop ($\Delta = -0.0145$), higher F1 |

> [!NOTE]
> The performance disparity between male and female patients ($\Delta \text{AUROC} = 0.0145$) is modest and falls within expected sampling variance. Dense breast tissue occasionally increases basal parenchymal attenuation, slightly reducing sensitivity to subtle bibasilar atelectasis.

### Age Cohort Stratification

| Age Cohort | Cohort Size ($N$) | Macro AUROC | Macro F1 | Cardiomegaly Prevalence | Clinical Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Age $\le 40$** | 8,872 (34.7%) | **0.788099** | **0.282215** | 2.1% | Clearer lung parenchyma, fewer degenerative background changes |
| **Age $41 - 60$** | 11,151 (43.6%) | **0.779992** | **0.285906** | 4.5% | Representative adult distribution |
| **Age $> 60$** | 5,573 (21.8%) | **0.768608** | **0.254602** | 6.8% | Tortuous aorta, kyphosis, baseline fibrosis decrease discrimination |

---

## 4. Longitudinal Acquisition Frequency (Single vs Multiple)

| Acquisition History | Cohort Size ($N$) | Macro AUROC | Macro F1 | Clinical Meaning |
| :--- | :---: | :---: | :---: | :--- |
| **Single Radiograph (Follow-up = 0)** | 2,797 (10.9%) | **0.889443** | 0.208782 | Outpatient / Initial presentation radiographs; remarkably high discrimination |
| **Longitudinal Follow-up (Follow-up > 0)** | 22,799 (89.1%) | **0.766184** | 0.280684 | Inpatient serial tracking; complex multi-disease co-occurrence |

---

## 5. Audit Recommendations & Guardrails

1. **Mandatory View-Position Tagging**:
   - The inference pipeline must read DICOM tag `(0018, 5101) ViewPosition` (AP vs PA) and pass it to the prediction context.
   - For AP bedside radiographs, the UI must display a notice: *"Bedside AP Radiograph: Cardiomegaly and basal opacities may be magnified by projection geometry. Review erect PA when feasible."*
2. **Fairness & Bias Governance**:
   - No evidence of catastrophic demographic failure across gender or age.
   - Clinical monitoring must prioritize acquisition physics (AP vs PA) as the primary confounder.
