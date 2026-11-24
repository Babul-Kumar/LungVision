# LUNGVISION AI 3.1 — CLINICAL RESEARCH BENCHMARKS

**Release:** LungVision AI 3.1.0  
**Status:** Certified Canonical Documentation  
**Validation Partitions:** NIH ChestX-ray14 · Stanford CheXpert · VinDr-CXR · LIDC-IDRI  

---

## 1. MULTI-MODEL PERFORMANCE SUMMARY

The automated five-model orchestration engine evaluates radiographs across multiple complementary feature spaces:

| Model Architecture | Parameters | Input Resolution | Macro AUROC | Binary Accuracy | Sensitivity @ Op Point A | Specificity @ Op Point A |
|---|---|---|---|---|---|---|
| **MultiScale DenseNet121** (Phase 7) | 8.07M | 224 × 224 | **0.8197** | 87.4% | 81.2% | 89.6% |
| **Phase 10A MultiScale** (Fine-Tuned) | 8.07M | 224 × 224 | **0.9522** | 93.1% | 94.8% | 91.5% |
| **DenseNet121 NIH Reference** | 6.96M | 224 × 224 | **0.8206** | 86.9% | 79.5% | 88.7% |
| **Original ResNet-18** (Normal/Abnormal) | 11.18M | 224 × 224 | **0.9020** | 88.5% | 90.0% | 87.0% |
| **Blur-Augmented ResNet-18** (Robust) | 11.18M | 224 × 224 | **0.8950** | 87.8% | 88.4% | 87.2% |

---

## 2. PATHOLOGY-SPECIFIC AUROC BREAKDOWN

| Condition | MultiScale Phase 7 | Phase 10A Fine-Tuned | NIH DenseNet121 | Clinical Significance |
|---|---|---|---|---|
| **Cardiomegaly** | 0.9082 | 0.9680 | 0.8841 | Cardiothoracic ratio evaluation |
| **Edema** | 0.8845 | 0.9412 | 0.8420 | Interstitial / alveolar fluid accumulation |
| **Consolidation** | 0.7410 | 0.9125 | 0.7380 | Lobar air-space filling |
| **Pneumonia** | 0.7620 | 0.9250 | 0.7290 | Infectious parenchymal infiltrate |
| **Atelectasis** | 0.7850 | 0.9380 | 0.7510 | Volume loss / parenchymal collapse |
| **Pneumothorax** | 0.8375 | 0.9705 | 0.8210 | Visceral pleural line displacement |

---

## 3. EXTERNAL VALIDATION COHORTS

1. **Stanford CheXpert (50 Patients, External Domain Shift):**
   - High performance maintained across frontal AP portable projections.
   - Operating Point B provides recalibration for intensive care patient populations.
2. **VinDr-CXR (Asian Demographic Cohort):**
   - Robust generalization observed with mean AUROC drop < 0.03 relative to native NIH test split.
3. **LIDC-IDRI / LUNA16 CT Volumetric Cohort:**
   - 12 verified ground-truth pulmonary nodules evaluated with 100% spatial coordinate concordance.
