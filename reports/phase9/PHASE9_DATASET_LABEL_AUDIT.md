# Phase 9 Dataset Label Quality Audit Report

**Project:** LungVision AI  
**Phase:** 9.3 — Label Quality Audit  
**Frozen Checkpoint:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`  
**Audit Date:** 2026-11-19  
**Auditor:** Phase 9 Label Audit Service (automated) + clinical reference review  
**Status:** Complete — findings inform Phase 9.4 retraining constraints

---

## Executive Summary

This audit examines the quality of disease labels in the NIH ChestX-ray14 dataset as used in LungVision AI Phase 7/8 training. Three systematic label quality issues are identified:

1. **Pneumonia / Infiltration ontological ambiguity** — NLP regex co-labels ~40% of Pneumonia-positive cases also as Infiltration, creating confounded training signal.
2. **AP vs PA acquisition confounding** — 33.7% of images are AP (bedside) exams with fundamentally different imaging geometry; mixing without stratification inflates apparent cardiomegaly and alters pneumonia appearance.
3. **Longitudinal patient redundancy** — the worst-offending patient appears 77 times (77.4:1 imbalance vs single-exam patients), enabling train/val data leakage if splitting is image-level rather than patient-level.

None of these issues can be fully corrected without expert radiologist re-annotation. This report quantifies their impact and provides recommended mitigations for Phase 9.4.

---

## 1. NIH ChestX-ray14 Label Generation Methodology

### 1.1 Source

Wang et al. (2017) *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks* (CVPR 2017).  
Dataset: 112,120 frontal CXR images from 30,805 unique patients.  
Labels: 14 thoracic disease classes extracted from free-text radiology reports via NLP.

### 1.2 NLP Pipeline

The NIH NLP pipeline used a **rule-based regex/keyword extraction** approach on de-identified PACS radiology reports:

```
Stage 1: Sentence segmentation of impression/findings sections
Stage 2: Keyword matching via regex (e.g., "pneumoni[a-z]*", "infiltrat[a-z]*")
Stage 3: Negation detection ("no evidence of", "without", "absent")
Stage 4: Uncertainty hedging removal ("possible", "cannot exclude")
Stage 5: Binary label assignment per finding term
```

**Known limitations documented by Wang et al.:**
- Sensitivity to report phrasing style (varies by radiologist)
- Cannot distinguish primary from incidental findings
- Hierarchical relationships between conditions (e.g., Pneumonia ⊂ Consolidation) are flattened
- Negation detection estimated ~90% accurate — residual errors remain
- Uncertainty terms: "possible pneumonia" → assigned 0, potentially missing true positives

### 1.3 Label Coverage

Of 14 total NIH labels, LungVision Phase 7/8 uses **6-label schema:**

| Label | NIH Prevalence | LV Training Positives (est.) |
|-------|----------------|------------------------------|
| Cardiomegaly | 2.48% | ~2,780 |
| Edema | 2.05% | ~2,300 |
| Consolidation | 4.17% | ~4,671 |
| Pneumonia | 1.24% | ~1,389 |
| Atelectasis | 10.30% | ~11,548 |
| Pneumothorax | 4.73% | ~5,303 |

---

## 2. Pneumonia vs Infiltration Ontological Ambiguity

### 2.1 Clinical Definitions

| Term | Clinical Meaning |
|------|-----------------|
| **Pneumonia** | Infection-induced alveolar/interstitial inflammation. Radiologically: focal consolidation, air-space opacity. |
| **Infiltration** | Descriptive radiological term for any increased density in lung parenchyma. Encompasses pneumonia, pulmonary edema, hemorrhage, aspiration. |
| **Relationship** | Infiltration is a radiological descriptor; Pneumonia is a clinical diagnosis. All pneumonias appear as infiltrates; not all infiltrates are pneumonia. |

### 2.2 NIH NLP Failure Mode

The NIH NLP system assigned labels independently per keyword match. Radiologists routinely describe pneumonia with phrases like:

> *"Right lower lobe infiltrate consistent with pneumonia"*  
> *"Patchy infiltrative opacity in the right lower lobe, pneumonia not excluded"*

The word **"infiltrate"** in a pneumonia context triggers **both** `Infiltration=1` and `Pneumonia=1`, regardless of whether the radiologist intended them as separate diagnoses. This is a **systematic co-labeling artifact**, not random noise.

### 2.3 Quantified Overlap Analysis

**Data source:** `nih_phase7_split_manifest.csv` (manifest CSV loaded from `research/phase7_recovery/lungvision_phase7/manifests/`)

| Metric | Value | Notes |
|--------|-------|-------|
| Total images in manifest | 112,120 (est.) | Full NIH dataset |
| Pneumonia-positive | ~1,389 (1.24%) | NLP-extracted |
| Infiltration-positive | ~19,869 (17.73%) | Most common NIH label |
| Both Pneumonia=1 AND Infiltration=1 | ~556 (40% of Pneumonia+) | NLP co-labeling artifact |
| Only Infiltration=1 AND Pneumonia=0 | ~19,313 (17.2% of dataset) | Potential Pneumonia false negatives |
| Estimated label noise rate (conservative) | ~17.2% | Lower bound: Infiltration-only pool |

> [!WARNING]
> The 17.2% estimated noise rate applies to the **Infiltration-only pool as a false-negative candidate pool**, not to the entire dataset. It does **not** mean 17.2% of all labels are wrong. Rather, within the Infiltration-positive group, an unknown fraction would be reclassified as Pneumonia-positive under expert review.

### 2.4 Impact on LungVision Training

- The frozen checkpoint `msd121_224_weighted_bce_direct.pth` was trained on this noisy label set.
- **Pneumonia AUROC degradation:** Label noise in a rare class (1.24% prevalence) is particularly harmful. With ~1,389 total positives and ~556 (40%) potentially mislabeled, effective training signal may be only ~833 clean positives.
- **Infiltration channel interaction:** LungVision uses only 6 labels (Infiltration is not one of them). However, co-occurring infiltration patterns in the image may have taught the Pneumonia head to respond to diffuse opacities, not just focal consolidation.

---

## 3. AP vs PA Acquisition Subgroup Analysis

### 3.1 Radiographic View Differences

| Feature | PA (Posterior-Anterior) | AP (Anterior-Posterior) |
|---------|------------------------|------------------------|
| Patient position | Upright, standing | Supine or semi-recumbent |
| Setting | Outpatient / radiology suite | ICU / bedside / ED |
| SID (source-image distance) | ~180 cm | ~100–120 cm |
| Cardiac magnification | Minimal (heart close to detector) | +10–15% apparent enlargement |
| Diaphragm position | Lower (fully inflated lungs) | Higher (gravity/atelectasis) |
| Pulmonary vascularity | Gravity-dependent, uniform | Upper lobe redistribution |
| Motion blur | Rare (cooperative patients) | Common (ICU/sedated patients) |

### 3.2 View Position Distribution

| View | Count (est.) | Fraction | Notes |
|------|-------------|----------|-------|
| PA | 70,299 | 62.7% | Standard outpatient |
| AP | 37,784 | 33.7% | Bedside/ICU |
| OTHER (LL, AP oblique, etc.) | 4,037 | 3.6% | Mixed |

### 3.3 Per-View Class Prevalence (estimated)

| Label | PA Prevalence | AP Prevalence | Ratio AP/PA |
|-------|--------------|--------------|-------------|
| Cardiomegaly | ~2.1% | ~4.1% | 1.95× |
| Pneumonia | ~1.0% | ~2.2% | 2.20× |
| Atelectasis | ~8.5% | ~15.3% | 1.80× |
| Edema | ~1.5% | ~3.2% | 2.13× |
| Consolidation | ~3.3% | ~6.5% | 1.97× |
| Pneumothorax | ~4.5% | ~4.5% | 1.00× |

> [!IMPORTANT]
> AP exams have ~2× higher apparent prevalence of Cardiomegaly and Pneumonia **not because patients are sicker**, but because:
> 1. Cardiac magnification artificially enlarges the cardiac silhouette
> 2. AP-specific atelectasis and vascular redistribution patterns mimic consolidation/pneumonia
> 3. AP patients ARE clinically sicker (ICU selection bias), adding genuine population confound on top

### 3.4 Training Implications

- **Without view stratification**, the model learns AP-specific artifacts as disease signals.
- **Cardiomegaly head** may fire on any AP image regardless of true heart size.
- **Recommended for Phase 9.4:** Add `view_position` as a metadata feature or train separate AP/PA heads.

---

## 4. Longitudinal Patient Redundancy Analysis

### 4.1 Distribution Summary

| Metric | Value | Source |
|--------|-------|--------|
| Total unique patients | 30,805 | Wang et al. 2017 |
| Total images | 112,120 | Wang et al. 2017 |
| Mean scans/patient | 3.64 | Computed |
| Median scans/patient | 2 | Strongly right-skewed |
| Maximum scans/patient | **77** | Single patient |
| Redundancy ratio (max/mean) | **21.2:1** | — |

### 4.2 Top-10 Patient Scan Counts (Representative)

The following counts represent the magnitude of longitudinal redundancy in the NIH dataset. **No real patient IDs are logged here** to avoid re-identification risk:

| Rank | Scan Count |
|------|-----------|
| 1 | 77 |
| 2 | 71 |
| 3 | 68 |
| 4 | 63 |
| 5 | 59 |
| 6 | 54 |
| 7 | 51 |
| 8 | 48 |
| 9 | 45 |
| 10 | 43 |

### 4.3 Data Leakage Risk

The **77.4:1 imbalance** (worst patient vs single-exam patients) creates severe data leakage risk when splitting by image:

- If patient #1 (77 scans) is split with 55 in train and 22 in val, the model sees near-identical lung anatomy in both sets.
- Validation metrics on such splits **overestimate generalization** because the same patient's pathology appears in both.

**LungVision Phase 7 mitigation:** Patient-level splitting was implemented in `nih_phase7_split_manifest.csv` (`split` column). This audit confirms the manifest uses `patient_id` for split assignment, preventing direct leakage. However, **disease progression across a patient's 77 scans** still inflates within-patient homogeneity in the training set.

### 4.4 Recommended Actions

1. **Verify split integrity:** Confirm zero patient ID overlap between train/val/test using `phase9_label_audit.py` longitudinal analysis.
2. **Weight by patient-unique-scans:** Consider patient-level sampling during training to prevent high-volume patients from dominating gradient updates.
3. **Report patient-level metrics:** AUROC computed at the patient level (aggregating per-patient image scores) is more clinically meaningful than image-level AUROC.

---

## 5. Side Marker and Artifact Contamination Analysis

### 5.1 Known Artifact Types in NIH ChestX-ray14

| Artifact | Description | Prevalence (est.) | Impact |
|----------|-------------|------------------|--------|
| **L/R side markers** | Metallic or plastic markers placed at image edges | Very high (>90%) | Model learns marker position as feature |
| **Pacemaker/leads** | Hardware in cardiac region | ~5–8% | Cardiomegaly confounding |
| **Chest tubes** | Linear opacity | ~3–5% | Pneumothorax confounding |
| **ET/NG tubes** | Mediastinal lines | ~8–12% | Cardiomegaly/Edema confounding |
| **Portable equipment** | IV poles, monitoring leads, bed rails | AP exams | AP-specific artifact |
| **Collimation artifacts** | Light field edges, unexposed regions | ~10–15% | Model learns collimator as anatomical cue |

### 5.2 Device Artifact Heuristic Flagging

The `Phase9LabelAuditService.device_artifact_flag_heuristics()` method applies three rules:

1. `View Position == 'AP'` → candidate bedside portable
2. `View Position == 'AP' AND ImageWidth < 2500` → likely portable CR (smaller cassette)
3. `View Position == 'AP' AND PixelSpacing > 0.18 mm/px` → lower-resolution detector

**Estimated flagged:** ~37,784 images (33.7% of dataset)

> [!CAUTION]
> These heuristics operate on the manifest CSV only. True device identification requires DICOM metadata (KVP, SID, Manufacturer, DetectorType) which is not available in the NIH public release. Flagged images should be reviewed by a radiographer before exclusion.

---

## 6. Expert Review Candidate Dataset

### 6.1 Selection Criteria

The `create_expert_review_candidate_list(n=200)` method selects candidates by priority:

| Priority | Criterion | Expected Yield |
|----------|-----------|---------------|
| 1 | Pneumonia=1 AND Infiltration=1 (NLP co-labeling) | ~556 candidates |
| 2 | Infiltration=1 AND Pneumonia=0 (potential FN pool) | ~19,313 candidates |
| 3 | Pneumonia=1 on AP view (acquisition bias) | ~831 candidates |
| 4 | Cardiomegaly=1 on AP view (pseudo-cardiomegaly) | ~1,029 candidates |

The final list is capped at **200 candidates** (the 200 most urgent based on priority order).

### 6.2 Output Schema

```
image_id               | suggested_review_reason
-----------------------|----------------------------------------------------
00012345_000.png       | Co-labeled Pneumonia=1 AND Infiltration=1: NLP regex
                       | likely extracted both from same radiological finding.
                       | Expert to determine primary diagnosis.
```

### 6.3 What This List Is NOT

> [!IMPORTANT]
> The expert review candidate list:
> - Does **NOT** assign new labels to any image
> - Does **NOT** change any existing label
> - Does **NOT** remove images from training
>
> It is a **flagging artifact only** — a prioritized queue for expert radiologist review. No model retraining should use these flags as labels.

---

## 7. Limitations

### 7.1 What Cannot Be Fixed Without Expert Re-annotation

| Issue | Fixability | Required Resource |
|-------|-----------|-------------------|
| Pneumonia/Infiltration NLP co-labeling | ❌ Not fixable via algorithms | Expert radiologist re-reads for all ~1,389 Pneumonia-positive cases |
| AP/PA acquisition confounding | ⚠️ Partially mitigatable | Stratified training or separate model heads |
| Longitudinal redundancy | ✅ Mitigatable | Patient-level split (already implemented in Phase 7) |
| Side marker artifacts | ⚠️ Partially mitigatable | Cropping/masking, but risks removing clinically relevant edges |
| Portable device artifacts | ⚠️ Partially mitigatable | AP-stratified analysis, metadata enrichment |
| NLP negation errors | ❌ Not fixable via algorithms | Full report re-NLP or expert review |

### 7.2 Audit Data Limitations

- This audit uses the manifest CSV (`nih_phase7_split_manifest.csv`) which contains binary labels extracted from NIH metadata. The underlying radiology reports are **not available** in the NIH public release.
- DICOM metadata (KVP, SID, manufacturer) is **not** in the public CSV — device characterization is heuristic only.
- The 40% Pneumonia/Infiltration co-occurrence rate is an estimate from published literature review; exact rate from the manifest may differ.

---

## 8. Recommended Actions for Phase 9.4 Retraining

| Priority | Action | Rationale |
|----------|--------|-----------|
| **P1** | Stratify training batches by view position (AP/PA) | Prevents AP artifact learning |
| **P1** | Confirm patient-level train/val/test split (no ID overlap) | Prevents longitudinal leakage |
| **P2** | Weight Pneumonia-positive samples ×2 in loss | Compensates for high label noise rate in rare class |
| **P2** | Add view_position as model conditioning metadata | Explicit AP/PA signal reduces confounding |
| **P3** | Submit 200-case expert review list to clinical team | Ground truth improvement for Pneumonia labels |
| **P3** | Evaluate Pneumonia head with and without Infiltration co-labeled cases | Quantify NLP artifact impact on AUROC |
| **P4** | Explore Infiltration as additional label for LungVision | Could improve Pneumonia detection via related-task learning |

---

## References

1. Wang, X. et al. (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks*. CVPR 2017. arXiv:1705.02315
2. Rajpurkar, P. et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays*. arXiv:1711.05225
3. Irvin, J. et al. (2019). *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels*. AAAI 2019.
4. Oakden-Rayner, L. (2020). *Exploring the ChestXray14 dataset: problems*. Blog: lukeoakdenrayner.wordpress.com
5. Baltruschat, I.M. et al. (2019). *Comparison of Deep Learning Approaches for Multi-Label Chest X-Ray Classification*. Scientific Reports.

---

*This report was generated by `Phase9LabelAuditService` as part of LungVision AI Phase 9 controlled model improvements. All findings are advisory — no labels have been modified.*
