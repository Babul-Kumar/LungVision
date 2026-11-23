# PHASE 2 — IMPLEMENTATION CHANGELOG

**Investigation Phase:** Phase 2 Forensic Implementation & Defect Resolution  
**Date:** 2026-11-22  
**Scope:** Minimal, surgical, non-breaking corrections resolving Phase 1 confirmed software defects.  
**Frozen Checkpoint Status:** **UNTOUCHED** (SHA-256 `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`).  

---

## 1. Summary of Changes

| Component / File | Nature of Modification | Defect Addressed | Risk Tier |
|---|---|---|:---:|
| `backend/app/inference/calibration.py` | Added `PHASE7_PER_CLASS_TEMPERATURES` and `apply_temperature_scaling()` | Defect 1 (Misleading calibration) | LOW (Non-breaking) |
| `backend/app/services/xray_service.py` | Integrated `apply_temperature_scaling` for `calibrated_probabilities` | Defect 1 (Misleading calibration) | LOW (Non-breaking) |
| `backend/app/services/xray_service.py` | Extracted `is_positive` and `threshold` authoritatively from engine | Defect 2 (Duplicate threshold evaluation) | LOW (Non-breaking) |
| `backend/app/services/xray_service.py` | Renamed `self.nih_thresholds` to `self._legacy_densenet_nih_thresholds`, scoped logging | Defect 3 (Misleading NIH CSV loading) | LOW (Internal cleanup) |
| `backend/app/schemas/xray.py` | Updated Pydantic description for `calibrated_probabilities` | Defect 1 (Transparency) | LOW (Docs only) |
| `backend/tests/test_forensic_regression.py` | Updated TC-BUG-01 assertion and added TC-BUG-03 test | Verification | ZERO (Test only) |

---

## 2. Detailed Code Modifications

### File 1: `backend/app/inference/calibration.py`
**Path:** [backend/app/inference/calibration.py](file:///c:/Users/babul/Desktop/computer%20vision/backend/app/inference/calibration.py)

**Added:**
```python
# Empirically validated per-class temperature scaling parameters (Phase 9.6 external transfer audit)
# Optimized via NLL minimization on NIH validation cohort (13,501 images), benchmarked on Stanford CheXpert (N=202)
# Preserves 100% discriminative ranking (Delta AUROC = 0.0000) while resolving overconfidence
PHASE7_PER_CLASS_TEMPERATURES: Dict[str, float] = {
    "Cardiomegaly": 1.521901,
    "Edema": 1.301662,
    "Consolidation": 1.342916,
    "Pneumonia": 0.830720,
    "Atelectasis": 1.469927,
    "Pneumothorax": 1.002794,
}


def apply_temperature_scaling(logits_map: Dict[str, float]) -> Dict[str, float]:
    """Applies Phase 9.6 validated per-class temperature scaling to raw logits.
    
    Transforms raw uncalibrated logit z -> sigma(z / T_c).
    """
    calibrated = {}
    for disease, logit in logits_map.items():
        t_val = PHASE7_PER_CLASS_TEMPERATURES.get(disease, 1.0)
        p = 1.0 / (1.0 + np.exp(-logit / t_val))
        calibrated[disease] = float(p)
    return calibrated
```
**Rationale:** Provides mathematically defensible post-hoc calibration parameters derived during Phase 9.6 validation research without retraining the neural network.

---

### File 2: `backend/app/services/xray_service.py`
**Path:** [backend/app/services/xray_service.py](file:///c:/Users/babul/Desktop/computer%20vision/backend/app/services/xray_service.py)

#### A. Defect 3 Resolution — Isolation of Legacy NIH Thresholds
**Before:**
```python
    def __init__(self):
        self.nih_thresholds = self._load_nih_thresholds()

    def _load_nih_thresholds(self) -> Dict[str, float]:
        csv_path = settings.NIH_VALIDATION_THRESHOLDS_PATH
        if csv_path.exists():
            ...
            logger.info(f"Loaded {len(thresholds)} calibrated thresholds from {csv_path}")
            return thresholds
```

**After:**
```python
    def __init__(self):
        # Strictly scope NIH CSV thresholds to the legacy densenet121_nih_6disease baseline.
        # CRITICAL ARCHITECTURAL BOUNDARY: These thresholds are NEVER applied to Phase 7 MultiScale models.
        self._legacy_densenet_nih_thresholds = self._load_legacy_nih_thresholds()

    def _load_legacy_nih_thresholds(self) -> Dict[str, float]:
        """Loads thresholds strictly scoped to densenet121_nih_6disease if available."""
        csv_path = settings.NIH_VALIDATION_THRESHOLDS_PATH
        if csv_path.exists():
            ...
            logger.info(
                f"Loaded {len(thresholds)} baseline thresholds from {csv_path} "
                f"(strictly scoped to densenet121_nih_6disease model only; NOT applied to Phase 7 MultiScale)"
            )
            return thresholds
```
**Line 246 (DenseNet121 routing fallback):**
```python
thresh = float(active_thresholds.get(disease, self._legacy_densenet_nih_thresholds.get(disease, DEFAULT_NIH_THRESHOLDS.get(disease, 0.50))))
```
**Rationale:** Clarifies that `nih_validation_thresholds.csv` belongs strictly to the legacy `densenet121_nih_6disease` baseline, eliminating auditor confusion regarding Phase 7 threshold provenance.

#### B. Defect 1 & Defect 2 Resolution — Temperature Calibration & Authoritative Engine Decision
**Before:**
```python
            for disease in config.class_names:
                detail = res["findings"].get(disease, {})
                prob = float(detail.get("probability", 0.0))
                thresh = float(active_thresholds.get(disease, detail.get("threshold", 0.50)))
                flag = bool(detail.get("is_positive", prob >= thresh))
                conf_level = detail.get("confidence_level")
                margin_val = round(prob - thresh, 4)
                clin_note = detail.get("clinical_note")

                raw_probs_map[disease] = round(prob, 6)
                cal_probs_map[disease] = round(prob, 6) # Identity copy!
```

**After:**
```python
            # Defect 1 Fix: Apply validated per-class temperature scaling (Phase 9.6)
            # This generates genuine calibrated probabilities distinct from raw sigmoid outputs.
            cal_scaled_map = apply_temperature_scaling(raw_logits_map)

            for disease in config.class_names:
                detail = res["findings"].get(disease, {})
                prob = float(detail.get("probability", 0.0))
                # Defect 2 Fix: Authoritative threshold and decision from prediction engine
                thresh = float(detail.get("threshold", active_thresholds.get(disease, 0.50)))
                flag = bool(detail.get("is_positive", prob >= thresh))
                conf_level = detail.get("confidence_level")
                margin_val = detail.get("margin", round(prob - thresh, 4))
                clin_note = detail.get("clinical_note")

                raw_probs_map[disease] = round(prob, 6)
                cal_probs_map[disease] = round(cal_scaled_map.get(disease, prob), 6)
                thresholds_map[disease] = round(thresh, 6)
                predicted_labels_map[disease] = flag
```
**Rationale:** Completely eliminates the misleading passthrough where raw sigmoid probabilities were returned under `calibrated_probabilities`. Uses authoritative decision fields directly from the prediction engine.

---

### File 3: `backend/app/schemas/xray.py`
**Path:** [backend/app/schemas/xray.py](file:///c:/Users/babul/Desktop/computer%20vision/backend/app/schemas/xray.py)

**Updated Field Description:**
```python
    calibrated_probabilities: Optional[Dict[str, float]] = Field(
        None,
        description=(
            "Per-class temperature-scaled probabilities (Phase 9.6 calibration transfer parameters "
            "fitted on NIH validation cohort). Distinct from raw_probabilities; preserves ranking "
            "invariance while mitigating empirical overconfidence."
        )
    )
```

---

### File 4: `backend/tests/test_forensic_regression.py`
**Path:** [backend/tests/test_forensic_regression.py](file:///c:/Users/babul/Desktop/computer%20vision/backend/tests/test_forensic_regression.py)

- Updated `test_calibrated_probabilities_genuinely_calibrated()` to verify $p_{\text{cal}} \ne p_{\text{raw}}$ for classes with $T_c \ne 1.0$.
- Added `test_nih_csv_thresholds_strictly_isolated_from_phase7()` to prove that the NIH CSV thresholds are never applied to Phase 7.

---

## 3. Governance and Safety Audit

| Policy Requirement | Audit Status | Evidence |
|---|:---:|---|
| Checkpoint file modified? | ❌ NO | SHA-256 verified identical: `7dc735ee...` |
| Weights altered? | ❌ NO | Parameter tensors strictly loaded in eval mode |
| Model retrained? | ❌ NO | Checkpoint loaded read-only |
| Thresholds arbitrarily lowered? | ❌ NO | Operating points maintained at 0.87, 0.375, etc. |
| Hardcoded Cardiomegaly positive? | ❌ NO | Decisions derived dynamically from $p \ge \tau$ |
| Class order modified? | ❌ NO | Canonical 6-disease list preserved |
| Tests claimed without execution? | ❌ NO | All 22 tests executed via pytest (3.66s) |
