# Phase 9 External Validation Framework Report

**Project:** LungVision AI  
**Phase:** 9.6 — External Validation Framework  
**Frozen Checkpoint:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`  
**Report Date:** 2026-11-19  
**Author:** Phase 9 Quality Audit (label-audit agent)  
**Status:** Framework design — no external data evaluated yet  

> [!NOTE]
> This is a **framework report**. It defines the protocol, dataset selection, label harmonization strategy, and statistical power requirements for external validation. No evaluation metrics on external datasets are reported, as those datasets have not been acquired or evaluated. Fabricating metrics on unavailable data is explicitly prohibited.

---

## Executive Summary

LungVision AI's frozen checkpoint was trained and validated exclusively on NIH ChestX-ray14. External validation on an independent dataset is required to demonstrate that model performance generalizes beyond NIH's patient population, acquisition equipment, and label distribution. This report evaluates four candidate external datasets — CheXpert, MIMIC-CXR, PadChest, and VinDr-CXR — and recommends **CheXpert** as the primary external validation dataset, with **VinDr-CXR** as a secondary expert-label validation set.

---

## 1. Available External Datasets

### 1.1 CheXpert (Stanford University)

| Property | Details |
|----------|---------|
| **Institution** | Stanford University Medical Center |
| **Size** | 224,316 chest radiographs from 65,240 patients |
| **Year** | 2019 |
| **Paper** | Irvin et al., AAAI 2019 (arXiv:1901.07031) |
| **License** | Stanford CheXpert Research Use Agreement (non-commercial, research only) |
| **Access** | Registration + agreement at physionet.org / stanfordmlgroup.github.io |
| **Image format** | JPEG (frontal + lateral; use frontal only) |
| **Label schema** | 14 labels + "No Finding", with 3-way: Positive / Negative / Uncertain |
| **Label source** | NLP from radiology reports (rule-based + deep learning hybrid) |
| **View positions** | Frontal (AP + PA) + Lateral; frontal subset = ~188,000 images |
| **Demographics** | UCSF patient population; similar age distribution to NIH |
| **Resolution** | Variable; typically 2320×2828 to 3000×3000 |

**CheXpert Label Schema (14 labels):**

```
Enlarged Cardiomediastinum, Cardiomegaly, Lung Opacity, Lung Lesion,
Edema, Consolidation, Pneumonia, Atelectasis, Pneumothorax, Pleural Effusion,
Pleural Other, Fracture, Support Devices, No Finding
```

**Uncertainty Labels:** CheXpert uses `{1 = positive, 0 = negative, -1 = uncertain}` for each label. The original paper tested 6 uncertainty-handling strategies (ignore, zeroes, ones, self-training, etc.).

**Label Mapping to LungVision 6-Label Schema:**

| LungVision Label | CheXpert Label | Mapping Quality | Notes |
|-----------------|----------------|----------------|-------|
| Cardiomegaly | Cardiomegaly | ✅ Direct | Same clinical entity |
| Edema | Edema | ✅ Direct | Same clinical entity |
| Consolidation | Consolidation | ✅ Direct | Same clinical entity |
| Pneumonia | Pneumonia | ✅ Direct | Same clinical entity |
| Atelectasis | Atelectasis | ✅ Direct | Same clinical entity |
| Pneumothorax | Pneumothorax | ✅ Direct | Same clinical entity |

**Uncertainty handling protocol for LV evaluation:**
- Use only cases where label = `1` (positive) or `0` (negative); **exclude `-1` (uncertain)**.
- This reduces effective evaluation set size by ~30–50% per class.

**Known Limitations:**
- Acquired at UCSF (single institution), different from NIH's multi-site PACS
- Support devices (pacemakers, tubes) are explicitly labeled — higher device prevalence than NIH
- CheXpert frontal images include both AP and PA; must be stratified for LV comparison
- Cardiomegaly label in CheXpert also uses `Enlarged Cardiomediastinum` — do not conflate

---

### 1.2 MIMIC-CXR (PhysioNet / MIT License)

| Property | Details |
|----------|---------|
| **Institution** | Beth Israel Deaconess Medical Center (BIDMC), Boston |
| **Size** | 227,827 radiographs from 64,588 patients |
| **Year** | 2019 (Johnson et al.) |
| **Paper** | Johnson et al., Scientific Data 2019 |
| **License** | PhysioNet Credentialed Health Data License 1.5.0 (DUA required; research only) |
| **Access** | PhysioNet registration + credentialing; free for research |
| **Image format** | DICOM + JPG derivatives (MIMIC-CXR-JPG) |
| **Label schema** | 14 labels (CheXpert labeler applied to MIMIC reports) |
| **Label source** | CheXpert NLP labeler applied to free-text reports |
| **View positions** | Frontal (AP/PA) + Lateral |
| **Demographics** | BIDMC ICU-heavy (MIMIC is an ICU database); enriched critical illness |
| **Special features** | Full DICOM metadata available; temporal series preserved; linked to MIMIC-IV clinical |

**Label Mapping to LungVision 6-Label Schema:**

| LungVision Label | MIMIC-CXR Label | Mapping Quality | Notes |
|-----------------|----------------|----------------|-------|
| Cardiomegaly | Cardiomegaly | ✅ Direct | Same CheXpert labeler |
| Edema | Edema | ✅ Direct | Same CheXpert labeler |
| Consolidation | Consolidation | ✅ Direct | Same CheXpert labeler |
| Pneumonia | Pneumonia | ✅ Direct | Same CheXpert labeler |
| Atelectasis | Atelectasis | ✅ Direct | Same CheXpert labeler |
| Pneumothorax | Pneumothorax | ✅ Direct | Same CheXpert labeler |

**Known Limitations:**
- ICU-enriched population: Edema, Cardiomegaly, and Atelectasis prevalence substantially higher than general radiology population
- ICU patients more likely to have AP images + support devices — AP fraction ~75% vs NIH's 34%
- Label quality inherits CheXpert NLP limitations, including uncertain label handling
- Not truly "independent" from CheXpert methodology — same NLP labeler applied to different reports

> [!WARNING]
> MIMIC-CXR's ICU-enriched population introduces significant **selection bias** relative to NIH ChestX-ray14. AUROC values will not be directly comparable because the prevalence shift changes the operating point of the model. Use only with appropriate prevalence correction.

---

### 1.3 PadChest (Hospital General Universitario de San Juan, Spain)

| Property | Details |
|----------|---------|
| **Institution** | Hospital San Juan (Alicante, Spain) |
| **Size** | 160,868 images from 67,625 patients |
| **Year** | 2020 (Bustos et al.) |
| **Paper** | Bustos et al., Medical Image Analysis 2020 |
| **License** | Custom research license (free for non-commercial research; registration required) |
| **Access** | Download from https://bimcv.cipf.es/bimcv-projects/padchest/ |
| **Image format** | PNG (various resolutions) |
| **Label schema** | 174 radiological findings + 19 differential diagnoses (hierarchical) |
| **Label source** | NLP + expert radiologist review for a subset (~27% manually validated) |
| **View positions** | Multiple including PA, AP, lateral, decubitus |
| **Demographics** | Spanish hospital; different demographic and disease prevalence profile |
| **Language** | Spanish radiology reports (NLP in Spanish) |

**Label Mapping to LungVision 6-Label Schema:**

| LungVision Label | PadChest Label | Mapping Quality | Notes |
|-----------------|----------------|----------------|-------|
| Cardiomegaly | cardiomegaly | ✅ Direct match | Label exists in PadChest |
| Edema | pulmonary edema | ✅ Direct match | Maps to "pulmonary edema" |
| Consolidation | consolidation | ✅ Direct match | Label exists |
| Pneumonia | pneumonia | ✅ Direct match | Label exists |
| Atelectasis | atelectasis | ✅ Direct match | Label exists |
| Pneumothorax | pneumothorax | ✅ Direct match | Label exists |

**Known Limitations:**
- 174-label hierarchical tree must be flattened for 6-label schema — hierarchy traversal required
- Spanish-language NLP has different error characteristics than English NLP (NIH, CheXpert)
- Only ~27% of images are expert-validated; remainder are NLP-only
- Different patient demographics (Spain vs USA) — age, sex, disease distribution differ
- Image quality heterogeneous (mixed acquisition years 2009–2017, multiple scanner types)
- Some labels use European radiological terminology vs North American terminology

> [!NOTE]
> PadChest is valuable for **European demographic generalization** testing but requires significant preprocessing: hierarchical label tree traversal, Spanish NLP validation, and cross-cultural terminology harmonization. It is not recommended as a primary external validation set without dedicated harmonization effort.

---

### 1.4 VinDr-CXR (Vinmec Healthcare, Vietnam)

| Property | Details |
|----------|---------|
| **Institution** | Vinmec Healthcare System, Vietnam |
| **Size** | 18,000 chest X-rays |
| **Year** | 2021 (Nguyen et al.) |
| **Paper** | Nguyen et al., Scientific Data 2022 |
| **License** | PhysioNet Credentialed Health Data License (CC BY 4.0 for labels) |
| **Access** | PhysioNet (free for research) |
| **Image format** | DICOM |
| **Label schema** | 22 findings, 6 of which are common diseases |
| **Label source** | **Expert radiologist consensus** (3 board-certified radiologists per image) |
| **View positions** | Primarily PA |
| **Demographics** | Vietnamese patient population; different TB/pneumonia prevalence |
| **Special features** | Bounding box annotations for findings; expert-only labels (no NLP) |

**Label Mapping to LungVision 6-Label Schema:**

| LungVision Label | VinDr-CXR Label | Mapping Quality | Notes |
|-----------------|----------------|----------------|-------|
| Cardiomegaly | Cardiomegaly | ✅ Direct | Expert-annotated bounding box |
| Edema | Pulmonary fibrosis (partial) | ⚠️ Partial | Edema not prominently labeled; map from "Other lesion" with caution |
| Consolidation | Consolidation | ✅ Direct | Expert-annotated |
| Pneumonia | Other diseases → Pneumonia subset | ⚠️ Partial | Must subset; different prevalence (Vietnam TB burden) |
| Atelectasis | Atelectasis | ✅ Direct | Expert-annotated |
| Pneumothorax | Pneumothorax | ✅ Direct | Expert-annotated |

**Known Limitations:**
- Small dataset (18,000 images) relative to NIH's 112,120 — limits statistical power
- Vietnamese population has different baseline disease prevalence (high TB burden affects consolidation labels)
- Bounding box format requires adaptation for image-level classification evaluation
- Edema prevalence may be insufficient for reliable AUROC estimation

**Key Advantage:** VinDr-CXR provides **expert radiologist consensus labels** — the highest quality ground truth available. This makes it ideal for calibration validation and uncertainty analysis even at smaller scale.

---

## 2. Cross-Dataset Label Harmonization Challenges

### 2.1 Label Schema Comparison

| Aspect | NIH ChestX-ray14 | CheXpert | MIMIC-CXR | PadChest | VinDr-CXR |
|--------|-----------------|---------|---------|---------|---------|
| Total labels | 14 | 14 | 14 | 174 | 22 |
| Label type | Binary | 3-way (±uncertain) | 3-way (±uncertain) | Hierarchical multi-label | Binary + BBox |
| Label source | NLP (regex) | NLP (DL hybrid) | NLP (CheXpert labeler) | NLP + expert subset | Expert consensus |
| Negation handling | Explicit 0 | Explicit 0 | Explicit 0 | Explicit | N/A (expert) |
| Uncertainty handling | Absent | `-1` uncertain | `-1` uncertain | Absent | Absent |
| Hierarchical | No (flat) | No (flat) | No (flat) | Yes (174-node tree) | No (flat) |

### 2.2 Harmonization Challenges

**Challenge 1: Hierarchical vs Flat Labels (PadChest)**
PadChest uses a 174-label hierarchy. For example, "consolidation" may appear as a child node of "opacity" and "airspace disease." Traversal strategy:
```
For each LungVision target label L:
    Find all PadChest nodes that are semantically equivalent or subclasses of L
    Set L=1 if any matching node is present for that image
```
This is non-trivial and may introduce false positives from broader parent categories.

**Challenge 2: Uncertain Labels (CheXpert / MIMIC-CXR)**
The `-1 = uncertain` label class has no equivalent in NIH training. Uncertainty handling strategies tested in CheXpert paper:
- **U-Ignore:** exclude uncertain samples (reduces dataset size, safer for evaluation)
- **U-Zeros:** treat uncertain as negative (inflates specificity)
- **U-Ones:** treat uncertain as positive (inflates sensitivity)

**Recommended for LV external validation:** Use **U-Ignore** exclusively. Only evaluate on images where the target label is definitively 0 or 1. This is conservative but preserves metric integrity.

**Challenge 3: NLP Methodology Differences**
NIH uses rule-based regex; CheXpert uses DL-enhanced NLP with explicit uncertainty labeling. These different pipelines produce different false negative/positive rates even for the same clinical entity on the same image. Cross-dataset AUROC differences may partly reflect labeling system differences, not model performance differences.

**Challenge 4: Population Demographics**
Pooling datasets without demographic correction introduces covariate shift. Expected effects:
- MIMIC-CXR ICU patients → higher Edema/Cardiomegaly → apparent model sensitivity inflation
- VinDr-CXR Vietnam cohort → different TB/infection background → Consolidation/Pneumonia distribution shift

---

## 3. Recommended External Validation Protocol

### 3.1 Primary Dataset: CheXpert

**Rationale:**
- Largest external dataset with direct 6-label overlap
- Best-matched demographics (US hospital, similar age distribution)
- Well-documented uncertainty handling protocol
- Already used as external benchmark in published CXR model papers
- Freely available for research

**Protocol:**
1. Download CheXpert frontal-only subset (~188,000 images)
2. Filter to: PA view only (to match NIH PA-dominant evaluation)
3. Apply U-Ignore: retain only Positive (1) or Negative (0) labels; exclude Uncertain (-1)
4. For each of the 6 LungVision labels, compute:
   - AUROC (primary metric)
   - AUPRC (for rare classes with <5% prevalence)
   - Sensitivity/Specificity at Phase 8-derived optimal thresholds
5. Report stratified by view (AP/PA) if AP subset is included
6. **Evaluation-only constraint:** Do NOT fine-tune any model weights on CheXpert. Use LungVision frozen checkpoint directly. No calibration recalibration on CheXpert data.

### 3.2 Secondary Dataset: VinDr-CXR

**Rationale:**
- Expert radiologist consensus labels — highest quality ground truth
- Useful to validate if NIH NLP label noise suppresses performance on expert-labeled data
- Smaller dataset limits AUROC confidence intervals (acceptable for secondary analysis)

**Protocol:**
1. Download VinDr-CXR from PhysioNet (DICOM format)
2. Convert DICOM to PNG using the LungVision DICOM pipeline
3. Use image-level labels (aggregate bounding box annotations to image level)
4. Apply same 6-label evaluation protocol as CheXpert
5. Report alongside CheXpert results for label-quality comparison

---

## 4. Statistical Power Analysis

### 4.1 Minimum Positives for Reliable AUROC

The critical constraint for AUROC reliability is the number of positive cases per class. For a 95% confidence interval width ≤ 0.05 around AUROC:

| AUROC Level | Required Positives | Required Negatives | Approximate Total Images Needed |
|-------------|------------------|------------------|--------------------------------|
| AUROC ≈ 0.70 | ≥50 | ≥200 | ~500 (at 10% prevalence) |
| AUROC ≈ 0.80 | ≥50 | ≥200 | ~500 |
| AUROC ≈ 0.85 | ≥80 | ≥320 | ~800 |
| AUROC ≈ 0.90 (target) | ≥100 | ≥400 | ~1,000 |

> [!IMPORTANT]
> The minimum requirement of **≥50 positives per class** (as specified in the Phase 9 brief) is an absolute floor. For LungVision's rarest class (Pneumonia, ~1.24% prevalence), reaching 50 positives requires a minimum of ~4,000 evaluated images. For CheXpert frontal subset, Pneumonia prevalence is approximately 5–8%, so 50 positives require ~625–1,000 images minimum.

### 4.2 Class-Specific Power Requirements

| LungVision Label | CheXpert Prevalence (est.) | Images Needed for ≥50 Pos | Images Needed for ≥100 Pos |
|-----------------|--------------------------|--------------------------|--------------------------|
| Cardiomegaly | ~15% | ~334 | ~667 |
| Edema | ~16% | ~313 | ~625 |
| Consolidation | ~12% | ~417 | ~833 |
| Pneumonia | ~6% | ~833 | ~1,667 |
| Atelectasis | ~25% | ~200 | ~400 |
| Pneumothorax | ~5% | ~1,000 | ~2,000 |

**Minimum dataset size for all classes at ≥50 positives:** ~1,000 frontal CheXpert images  
**Recommended dataset size for all classes at ≥100 positives:** ~2,000 frontal CheXpert images  
**Full frontal CheXpert available:** ~188,000 images → **all classes will be adequately powered**

### 4.3 Confidence Interval Estimation

For a DeLong 95% CI on AUROC at the full CheXpert scale:

```
n_pos (Pneumonia) ≈ 188,000 × 0.06 ≈ 11,280
n_neg ≈ 176,720
DeLong SE ≈ sqrt(AUROC(1-AUROC) / (n_pos × n_neg)^0.5) ≈ 0.003
95% CI width ≈ 2 × 1.96 × 0.003 ≈ ±0.006
```

At full scale, CheXpert will provide **highly precise AUROC estimates** (CI width < 0.01 for all classes).

---

## 5. Evaluation-Only Constraint

> [!CAUTION]
> External validation datasets must be used for **evaluation only**. The following are strictly prohibited:
>
> 1. **No weight updates** using external dataset images or labels
> 2. **No calibration fitting** on external datasets (temperature scaling must use NIH val set only)
> 3. **No threshold selection** using external datasets
> 4. **No hyperparameter tuning** using external validation AUROC
>
> Violation of these constraints would cause the external dataset to function as a de facto validation set, invalidating its value as an independent evaluation. Any paper or regulatory submission must be able to certify evaluation-only use.

---

## 6. Conclusion and Recommendation

### 6.1 Dataset Recommendation

| Recommendation | Dataset | Role | Priority |
|---------------|---------|------|----------|
| **Primary** | **CheXpert** | External validation, all 6 labels | P1 |
| Secondary | VinDr-CXR | Expert label quality cross-check | P2 |
| Deferred | MIMIC-CXR | ICU population generalization (after primary) | P3 |
| Deferred | PadChest | European demographic extension (requires harmonization work) | P4 |

### 6.2 Minimum Requirements for Proceeding

Before initiating external validation:

- [ ] CheXpert Research Use Agreement signed and approved by LungVision clinical leadership
- [ ] PhysioNet credentialing completed (if VinDr-CXR is included)
- [ ] Frozen checkpoint SHA-256 verified: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`
- [ ] Preprocessing pipeline confirmed identical to Phase 7 inference pipeline
- [ ] U-Ignore uncertainty handling protocol documented and version-controlled
- [ ] Evaluation-only constraint signed off by project lead

### 6.3 Expected Validation Timeline

| Milestone | Estimated Duration |
|-----------|-------------------|
| Dataset access and credentialing | 1–2 weeks |
| Data download and preprocessing | 2–3 days |
| Inference on CheXpert frontal subset | 4–8 hours (GPU) |
| Statistical analysis and report | 1 day |
| Clinical review of results | 1 week |

### 6.4 What Cannot Be Concluded Without This Validation

Until external validation on CheXpert is complete, the following claims **cannot** be made:
- LungVision generalizes beyond NIH ChestX-ray14 patient population
- Performance metrics in Phase 7/8 audit reports hold for clinical deployment populations
- The frozen checkpoint is suitable for multi-institution deployment

---

## References

1. Irvin, J. et al. (2019). *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison*. AAAI 2019. arXiv:1901.07031
2. Johnson, A.E.W. et al. (2019). *MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports*. Scientific Data 6(1):317.
3. Bustos, A. et al. (2020). *PadChest: A large chest x-ray image dataset with multi-label annotated reports*. Medical Image Analysis 66:101797.
4. Nguyen, H.Q. et al. (2022). *VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations*. Scientific Data 9(1):429.
5. Wang, X. et al. (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks*. CVPR 2017.
6. DeLong, E.R. et al. (1988). *Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves*. Biometrics 44(3):837-845.
7. Oakden-Rayner, L. et al. (2020). *Hallucination of radiological findings in deep learning based chest X-ray interpretation*. arXiv:1907.06116

---

*This framework report was produced as part of LungVision AI Phase 9.6. No external validation experiments have been run as of this report date — dataset acquisition is a prerequisite. All statistics in Section 4 are analytical power calculations, not empirical results.*
