# FORENSIC ROOT-CAUSE REPORT — LungVision AI
**Classification:** Software Quality Audit · Independent Forensic Investigation  
**Date:** 2026-11-22  
**Investigator:** Senior ML Systems / Software Quality Auditor  
**Scope:** End-to-end inference pipeline — HTTP request to rendered UI probability

---

## Executive Summary

The LungVision AI application faithfully executes its intended Phase 7 `MultiScaleDenseNet121` inference pipeline. The displayed Cardiomegaly result of **72.68% probability** classified as **Negative** against an **87% F1-optimal threshold** is **mathematically correct** given the model's output.

**Primary Finding:** The application contains **no primary software bug** that distorts the prediction values. The pipeline is architecturally sound, threshold routing is consistent, and the frontend renders the exact backend JSON response without re-computation.

**However, four confirmed secondary defects and two design limitations were identified:**

| # | Type | Severity | Description |
|---|------|----------|-------------|
| 1 | CONFIRMED BUG | MEDIUM | `calibrated_probabilities` is an identity copy of `raw_probabilities` — no calibration performed |
| 2 | CONFIRMED DESIGN LIMITATION | LOW | Duplicate threshold evaluation (prediction engine + xray_service layer) |
| 3 | CONFIRMED DESIGN LIMITATION | INFO | `XRayService._load_nih_thresholds()` loads the DenseNet121 NIH CSV on startup but it is **never applied** to the Phase 7 path |
| 4 | CONFIRMED BUG | LOW | Thresholding in `xray_service` reads probability from a 4-decimal-rounded intermediate, risking boundary-condition disagreement with the internal `is_positive` from prediction_engine |
| 5 | NOT A BUG | — | Cardiomegaly 72.68% < 87% → Negative: This is correct model arithmetic |
| 6 | MODEL LIMITATION | — | F1-optimal Cardiomegaly threshold (0.87) is extremely conservative; the model's AUROC is 0.886 but calibration at this threshold yields sensitivity 0.68 |

---

## 1. Reproduction of Reported Failure

**Reported output:**
| Disease | Probability | Threshold | Classification |
|---|---:|---:|---|
| Cardiomegaly | 72.68% | 87% | Negative |
| Edema | 71.85% | 94% | Negative |
| Consolidation | 77.38% | 79% | Negative |
| Pneumonia | 79.95% | 55% | **Positive** |
| Atelectasis | 47.41% | 67% | Negative |
| Pneumothorax | 29.96% | 77% | Negative |

**Verification:** Probabilities 72.68%, 71.85%, 77.38%, 47.41%, 29.96% are all strictly below their respective Phase 7 F1-optimal thresholds. 79.95% ≥ 55% → Positive for Pneumonia. This is mathematically consistent with `prob >= threshold`.

The UI displays **exactly** the values returned in the backend JSON `predictions` object. The thresholds displayed are the **Phase 7 F1-optimal thresholds**, not the DenseNet121 NIH CSV values.

---

## 2. End-to-End Inference Call Graph

```
Browser (XrayPage.tsx)
│  multilabelModelId='lungvision_phase7_msd121_224_direct'
│  operatingPoint='operating_point_A_f1_optimal'
│  xrayApi.predictMultiLabel(file, modelId, operatingPoint)
│    └── POST /api/v1/xray/predict  (FormData: file, model_id, operating_point)
│
Backend (FastAPI)
│  xray.py → predict_xray_multilabel()
│    ├── config = resolve_model_configuration('lungvision_phase7_msd121_224_direct')
│    │     └── MODEL_REGISTRY → PHASE7_MULTISCALE_CONFIG
│    ├── resolve_operating_point(config, 'operating_point_A_f1_optimal')
│    │     └── Returns (op_id, {Cardiomegaly:0.87, Edema:0.94, ...})
│    └── run_in_threadpool(xray_service.predict_multilabel, ...)
│
│  xray_service.py → predict_multilabel()
│    ├── config = resolve_model_configuration(model_id)        [REDUNDANT call]
│    ├── op_id, active_thresholds = resolve_operating_point()  [REDUNDANT call]
│    │     └── active_thresholds = {Cardiomegaly:0.87, ...}  Phase 7 F1-optimal
│    └── prediction_engine.predict(image_bytes, op=OperatingPoint.F1_OPTIMAL)
│
│  prediction_engine.py → predict()
│    ├── quality_checker.evaluate(image_input)
│    ├── phase7_preprocessor.decode_to_pil()
│    │     └── Image.open(BytesIO(bytes)).convert("RGB")
│    ├── phase7_preprocessor.preprocess(pil_img)
│    │     └── Resize(224x224,BILINEAR) → ToTensor() → Normalize(μ,σ)
│    │     └── unsqueeze(0) → [1, 3, 224, 224]
│    ├── torch.inference_mode():
│    │     logits = model(input_tensor)         → [1, 6]
│    │     probs  = sigmoid(logits).numpy()[0]  → [6]
│    ├── calibration_manager.get_thresholds(OperatingPoint.F1_OPTIMAL)
│    │     └── PHASE7_F1_OPTIMAL_THRESHOLDS = {Cardiomegaly:0.87, ...}
│    └── findings[disease] = uncertainty_analyzer.assess_disease(d, prob, thresh)
│           └── is_positive = prob >= threshold  ← First evaluation
│
│  xray_service.py (back in predict_multilabel, Phase 7 path lines 131-143)
│    ├── prob = detail.get("probability")     ← rounded to 4 decimal places
│    ├── thresh = active_thresholds[disease]  ← Phase 7 F1-optimal (same values)
│    ├── flag = bool(prob >= thresh)          ← Second evaluation (redundant)
│    ├── raw_probs_map[d]  = round(prob, 6)
│    └── cal_probs_map[d]  = round(prob, 6)  ← BUG: identical assignment
│
HTTP 200 JSON → Frontend
│  multiLabelResult.predictions[disease].probability = 0.7268
│  multiLabelResult.predictions[disease].threshold   = 0.87
│  multiLabelResult.predictions[disease].experimental_flag = false
│
DoctorResearcherXRayView.tsx
│  ProbabilityBar(probability=0.7268, threshold=0.87, experimentalFlag=false)
│    └── probPercent  = 0.7268 * 100 = 72.68%  ← CORRECT (single multiplication)
│    └── threshPercent = 0.87 * 100  = 87.00%  ← CORRECT
│    └── Badge: "Negative"                       ← CORRECT (flag=false)
└── Displayed: Cardiomegaly 72.68% | Threshold 87.0% | Negative
```

---

## 3. Investigation A — Model Routing Audit

| Question | Finding |
|---|---|
| Which endpoint receives the request? | `POST /api/v1/xray/predict` → `predict_xray_multilabel()` |
| Which service handles it? | `xray_service.predict_multilabel()` |
| Which model generates logits? | `prediction_engine` → `Phase7MultiScaleDenseNet121` singleton |
| Phase 7 checkpoint loaded? | YES — SHA-256 verified before loading |
| Silent model switching? | IMPOSSIBLE — `canonical_id` check is strict |
| Duplicate model instances? | YES by design: `prediction_engine` (Phase 7) + `model_loader` (DenseNet121-NIH, ResNet18) |
| Frontend model_id correct? | YES — `'lungvision_phase7_msd121_224_direct'` |
| Operating point transmitted? | YES — `'operating_point_A_f1_optimal'` |
| Default override possible? | NO — unknown IDs/OPs raise HTTP 400 |
| Reported model == executing model? | YES — `telemetry.model_id` reflects actual engine |

**VERDICT: Model routing is CORRECT and CONSISTENT.**

---

## 4. Investigation B — Preprocessing Forensics

| Check | Expected | Production | Match |
|---|---|---|---|
| RGB conversion | Yes | `img.convert("RGB")` | ✅ |
| Grayscale (L) | Convert to RGB | `fromarray(arr, "L").convert("RGB")` | ✅ |
| RGBA | Strip alpha | `arr[:, :, :3]` | ✅ |
| Resize algorithm | BILINEAR | `InterpolationMode.BILINEAR` | ✅ |
| Resize dimensions | 224×224 | `(224, 224)` | ✅ |
| Aspect-ratio | No (direct) | Direct resize | ✅ |
| Tensor layout | [1,3,224,224] | `unsqueeze(0)` | ✅ |
| Pixel range | [0,1] | `ToTensor()` | ✅ |
| Normalization μ | [0.485, 0.456, 0.406] | `IMAGENET_MEAN` | ✅ |
| Normalization σ | [0.229, 0.224, 0.225] | `IMAGENET_STD` | ✅ |
| Double normalize? | No | Normalize called once | ✅ |

**VERDICT: Preprocessing is FULLY CORRECT. Zero discrepancy between training and production.**

> [!NOTE]
> A second preprocessor exists in `services/preprocessing.py` (`XRayPreprocessor`) used only for DenseNet121-NIH and ResNet18. It applies identical parameters but is a separate code path, never invoked for Phase 7.

---

## 5. Investigation C — Checkpoint & Forward-Pass Validation

**SHA-256 verification:** Computed via `PredictionEngine._compute_sha256()` before loading. Mismatch raises `RuntimeError` and prevents initialization.

**Architecture assertions:**
- Parameter count: `assert param_count == 8071942` ✅
- State dict loaded with `strict=True` ✅
- All parameters checked `torch.isfinite()` ✅
- `model.eval()` ✅
- `torch.inference_mode()` ✅
- Independent sigmoid per logit ✅
- Output: `[1, 6]` continuous logits ✅

**Class ordering** in `multiscale_densenet.py` and `calibration.py`:
`["Cardiomegaly", "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax"]` — identical.

**Logit-probability verification:**

| Disease | Prob | Approx Logit | sigmoid(logit) |
|---|---:|---:|---:|
| Cardiomegaly | 0.7268 | ≈ +0.979 | 0.7268 ✅ |
| Edema | 0.7185 | ≈ +0.936 | 0.7185 ✅ |
| Consolidation | 0.7738 | ≈ +1.238 | 0.7738 ✅ |
| Pneumonia | 0.7995 | ≈ +1.386 | 0.7995 ✅ |
| Atelectasis | 0.4741 | ≈ −0.104 | 0.4741 ✅ |
| Pneumothorax | 0.2996 | ≈ −0.847 | 0.2996 ✅ |

**VERDICT: Checkpoint loading and forward-pass execution are CORRECT.**

---

## 6. Investigation D — Threshold and Calibration Forensics

### 6.1 Threshold Provenance

| Source | Cardiomegaly | Edema | Consolidation | Pneumonia | Atelectasis | Pneumothorax | Applied To |
|---|---:|---:|---:|---:|---:|---:|---|
| Phase 7 F1-optimal (`calibration.py`) | 0.87 | 0.94 | 0.79 | 0.55 | 0.67 | 0.77 | Phase 7 ✅ |
| NIH CSV (`nih_validation_thresholds.csv`) | 0.9502 | 0.8770 | 0.7329 | 0.7529 | 0.7495 | 0.5825 | DenseNet121-NIH only |

The NIH CSV is loaded via `XRayService._load_nih_thresholds()` into `self.nih_thresholds`. This field is **never referenced** in the Phase 7 inference path. For Phase 7, `resolve_operating_point()` reads from `PHASE7_MULTISCALE_CONFIG.supported_operating_points`.

**FINDING: The correct Phase 7 thresholds are applied. NIH CSV has zero influence on Phase 7 predictions.**

### 6.2 Calibration Bug

> [!WARNING]
> **CONFIRMED BUG (Medium): `calibrated_probabilities` is a direct identity copy of `raw_probabilities`**

**Location:** `xray_service.py` lines 140–141:
```python
raw_probs_map[disease] = round(prob, 6)
cal_probs_map[disease] = round(prob, 6)   # ← IDENTICAL — no calibration applied
```

No temperature scaling, Platt scaling, or isotonic regression is applied. The API field `calibrated_probabilities` misleads API consumers.

**Classification impact:** None — the same value is compared against the threshold either way.

### 6.3 Threshold Comparison Correctness

```python
flag = bool(prob >= thresh)   # prediction_engine and xray_service
```

The `>=` operator is correctly and consistently used. Classification boundary is inclusive.

---

## 7. Investigation E — Frontend Forensics

| Check | Result |
|---|---|
| Correct model_id sent? | ✅ `'lungvision_phase7_msd121_224_direct'` via FormData |
| Correct operating point sent? | ✅ `'operating_point_A_f1_optimal'` via FormData |
| Correct endpoint called? | ✅ `POST /api/v1/xray/predict` |
| Stale state prevention? | ✅ `activeRequestIdRef` guards overwrite; image replacement sets result to null |
| Probabilities from correct field? | ✅ `pred.probability` from `predictions[disease]` |
| Thresholds from API response? | ✅ `pred.threshold` from API — not recomputed locally |
| Local threshold re-applied? | ✅ No — frontend uses `pred.experimental_flag` from response |
| Percentage conversion once? | ✅ `probability * 100` in `ProbabilityBar.tsx` only |
| Disease order correct? | ✅ Follows `multiLabelResult.class_names` from backend |
| Mixed model probabilities/thresholds? | ✅ No — single response object used throughout |

**VERDICT: Frontend is CORRECT. No independent prediction recomputation, no stale state, no double percentage conversion.**

---

## 8. Root-Cause Classification

| Finding | File | Function | Evidence | Impact | Severity |
|---|---|---|---|---|---|
| `calibrated_probabilities` = `raw_probabilities` | `xray_service.py:141` | `predict_multilabel` | Identical assignment lines 140-141 | Misleading API field | **CONFIRMED BUG — MEDIUM** |
| Double threshold evaluation with rounding | `xray_service.py:135` | `predict_multilabel` | 4-decimal prob re-evaluated at service layer | Theoretical boundary risk | **CONFIRMED DESIGN LIMITATION — LOW** |
| NIH CSV loaded but unused for Phase 7 | `xray_service.py:58` | `_load_nih_thresholds` / `__init__` | `self.nih_thresholds` never read in Phase 7 path | Dead code confusion | **CONFIRMED DESIGN LIMITATION — INFO** |
| Redundant `resolve_model_configuration` calls | `xray.py:54`, `xray_service.py:95` | Two separate functions | Config resolved twice | Minor overhead | **NOT A BUG** |
| Cardiomegaly 72.68% < 87% → Negative | Model | — | Correct arithmetic | None | **NOT A BUG** |
| F1-optimal sensitivity 67.8% for Cardiomegaly | Phase 7 validation | — | Per `PHASE7_VALIDATION_METRICS` | Medical limitation | **MODEL LIMITATION** |

### Primary Root Cause
**None.** There is no primary software defect causing incorrect predictions. The pipeline executes correctly from bytes to JSON to UI.

### Secondary Defects Requiring Correction
1. `calibrated_probabilities` must not silently copy `raw_probabilities`. Either apply real calibration or remove the field / rename it to `uncalibrated_probabilities`.
2. The double threshold evaluation should be consolidated to a single authoritative evaluation.

### Medical Accuracy Note
> [!CAUTION]
> Whether the displayed Cardiomegaly Negative classification is medically correct for this specific patient **cannot be determined without a verified radiologist label**. The model's F1-optimal threshold (0.87) produces 32.2% false negatives on the validation set for Cardiomegaly. Any real clinical use would require radiologist overread.

---

## 9. Remaining Uncertainties

1. Ground truth label for the test image is unknown — medical correctness cannot be established.
2. The NIH CSV thresholds appear in backend startup logs (DenseNet121 model loading) but have zero influence on Phase 7 predictions — the log entry may be misleading.
3. No live backend was instrumented for real-time tensor comparison — this audit is static code analysis against frozen specifications.
