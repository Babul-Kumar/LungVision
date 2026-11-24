# LungVision AI 3.1.2 — Screening Decision Logic & Calibration Governance

**Release:** LungVision AI 3.1.2  
**Primary Modules:** `backend/app/services/consensus_engine.py`, `backend/app/services/model_orchestrator.py`, `backend/app/inference/threshold_manager.py`, `backend/app/inference/quality_checker.py`

---

## 1. End-to-End Decision Flow

```
Upload Bytes ─▶ Quality Gate (quality_checker.evaluate)
                    │
        [can_proceed == False] ──────────────────────────▶ screening_status = "inconclusive"
                    │
        [can_proceed == True]
                    ▼
        5-Model Automated Orchestration
        ├─ 3 Multi-Label Disease Classifiers (Cardiomegaly, Edema, Consolidation, Pneumonia, Atelectasis, Pneumothorax)
        └─ 2 Binary Normal/Abnormal Classifiers (ResNet-18 Original, ResNet-18 Blur-Augmented)
                    │
        [all models failed OR succeeded == 0 OR insufficient outputs] ──▶ screening_status = "inconclusive"
                    │
        [else: combine validated disease flags + binary abnormal flags]
          ├─ Positive disease finding >= threshold  OR  any binary abnormal flag  ──▶ screening_status = "abnormal"
          └─ 0 positive diseases across >=1 eligible multi-label model AND 0 binary abnormal flags ──▶ screening_status = "no_abnormal_pattern"
```

---

## 2. Quality Gate Repair

- **Baseline Bug Fixed:** `model_orchestrator.py` previously called `quality_checker.check_bytes(image_bytes)` (non-existent method), raising `AttributeError` that was swallowed, leaving `image_quality = None` and allowing uniform/corrupt images to receive confident `"NORMAL"` results.
- **Current Behavior:** Invokes `quality_checker.evaluate(image_bytes)`. When `can_proceed` is `False` (for example uniform contrast / insufficient radiographic signal), orchestration safely short-circuits to `screening_status = "inconclusive"`, `models_executed = 0`, and records the quality rejection reason in `image_quality` and `findings_notice`.

---

## 3. Strict 3-State Overall Determination (`ConsensusEngine`)

### State 1: `inconclusive`
- Headline: **`Screening result inconclusive`**
- Triggered when:
  - Image quality check rejects the input (`quality_passed == False`), OR
  - `succeeded_models_count == 0` (all models failed or empty model dictionary), OR
  - No eligible multi-label disease predictions AND no valid binary classification outputs succeeded.
- Safety Guarantee: Never defaults failed or empty runs to Normal/Negative.

### State 2: `abnormal`
- Headline: **`Abnormal pattern detected`**
- Triggered when **either**:
  1. At least one evaluated pathology $d$ in the 6-disease panel has `positive_models_count >= 1` (`p >= tau` under its resolved cohort threshold), **OR**
  2. At least one succeeded binary classifier (`original_resnet18` or `blur_augmented_resnet18`) classifies the radiograph as `Abnormal` (`p >= 0.1764627248048782` for Original ResNet-18; `p >= 0.187923327088356` for Blur-Augmented ResNet-18 — the locked IN-CXR 90%-sensitivity operating points).
- Sub-case Distinction:
  - When specific diseases cross thresholds: `EvaluatedFindingItem` cards render ONLY those positive diseases, ordered by agreement score and mean activation.
  - When **only** binary classifier(s) flag Abnormal (`len(positive_diseases) == 0` and `binary_abnormal_votes > 0`): `binary_abnormal_without_disease_match = True` and UI displays *"Abnormal screening signal detected, but no specific supported disease finding crossed its configured threshold."*

### State 3: `no_abnormal_pattern`
- Headline: **`No high-confidence abnormal pattern detected`**
- Triggered **strictly** when:
  - Quality check passed, AND
  - At least 1 eligible multi-label disease classifier succeeded and evaluated pathologies with `0` positive findings (`>= 1` disease evaluated cleanly), AND
  - `binary_abnormal_votes == 0` across all succeeded binary models.
- Never states "Normal" as a diagnosis or synthesizes a fake normal probability (`normal_study_probability = None`).

---

## 4. Capability Isolation & Mathematical Rules

- **Strict Inequality:** Disease positivity requires `p >= threshold` under `ThresholdManager`. Missing/NaN probabilities or `FAILED` models are excluded from both numerator (`positive_models_count`) and denominator (`eligible_models_count`).
- **Binary vs Multi-Label Separation:** `original_resnet18` and `blur_augmented_resnet18` carry `model_type = "BINARY_NORMAL_ABNORMAL_CLASSIFIER"` and `is_consensus_eligible = False`; they never dilute per-disease `eligible_models_count` (`3` eligible multi-label models).
- **8 Excluded Categories Governance:** `Infiltration`, `Effusion`, `Nodule`, `Mass`, `Emphysema`, `Fibrosis`, `Pleural_Thickening`, `Hernia` have 0 heads in all 5 loaded checkpoints and remain excluded from screening results while documented in `excluded_capabilities`.

---

## 5. Threshold & Calibration Provenance

- **`lungvision_phase7_msd121_224_direct`:** Evaluates temperature-scaled probabilities (`calibration.py` per-class temperatures fitted on NIH val) against `threshold_profiles.json` (`nih_chestxray14` F1-optimal `[0.87, 0.94, 0.79, 0.55, 0.67, 0.77]`, `stanford_chexpert` Youden transfer, or unvalidated `0.50` when `image_source == "unknown"`).
- **`lungvision_phase10a_msd121_224_direct`:** Uses multi-dataset fine-tuned weights; when `image_source == "unknown"`, applies unvalidated `0.50` reference cutoff.
- **`densenet121_nih_6disease`:** Evaluates raw sigmoid scores against NIH-calibrated thresholds (`[0.9502, 0.8770, 0.7329, 0.7529, 0.7495, 0.5825]` on NIH source; `0.50` unvalidated reference on `unknown`).
- **ResNet-18 Pair:** Always applies locked IN-CXR 90%-sensitivity binary operating points (`0.1765` Original, `0.1879` Blur-Augmented).
- **Model Short Label Fix:** `ConsensusEngine._short_model_label()` maps model IDs cleanly (`Phase 7 MSD121`, `Phase 10A MSD121`, `DenseNet121 NIH`, `ResNet-18 Orig`, `ResNet-18 Aug`) instead of splitting on whitespace and colliding `"Phase"`.
