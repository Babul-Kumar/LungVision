# PHASE 2 — REGRESSION TEST REPORT

**Execution Date:** 2026-11-22  
**Test Suite:** `backend/tests/test_forensic_regression.py`  
**Test Runner:** `pytest 8.3.5` on `Python 3.14.7` (win32)  
**Configuration File:** `pytest.ini`  
**Execution Command:**  
```powershell
python -m pytest backend/tests/test_forensic_regression.py -v
```
**Outcome:** ✅ **22 PASSED in 3.66 seconds (100% Success Rate, 0 Failures, 0 Skipped)**

---

## 1. Test Suite Summary Table

| Test Identifier | Test Function | Target Layer | Execution Result | Latency / Scope |
|---|---|---|:---:|---|
| **TC-01** | `test_phase7_checkpoint_exists_and_sha256_matches` | Weights & Integrity | ✅ PASSED | Verified SHA-256 `7dc735ee...` |
| **TC-02** | `test_model_routing_phase7_uses_prediction_engine` | Routing Architecture | ✅ PASSED | `canonical_id` strictly resolved |
| **TC-12** | `test_model_routing_unknown_id_fails_closed` | Routing Security | ✅ PASSED | HTTP 400 on ghost model |
| **TC-13** | `test_model_routing_unknown_operating_point_fails_closed` | Routing Security | ✅ PASSED | HTTP 400 on invalid OP |
| **TC-03** | `test_disease_label_ordering_matches_expected` | Schema Integrity | ✅ PASSED | 6-disease canonical order |
| **TC-04a** | `test_preprocessing_produces_correct_tensor_shape` | Preprocessing | ✅ PASSED | `[1, 3, 224, 224]` shape verified |
| **TC-04b** | `test_preprocessing_rgb_conversion_from_grayscale` | Preprocessing | ✅ PASSED | Grayscale $L \to RGB$ conversion |
| **TC-04c** | `test_preprocessing_normalization_range` | Preprocessing | ✅ PASSED | Normalization bounds $[-3.5, 3.5]$ |
| **TC-04d** | `test_preprocessing_matches_reference_implementation` | Preprocessing | ✅ PASSED | Parity diff $< 1 \times 10^{-5}$ |
| **TC-05** | `test_deterministic_logits_on_repeated_inference` | Forward Pass | ✅ PASSED | Determinism drift $< 1 \times 10^{-6}$ |
| **TC-06** | `test_sigmoid_output_matches_logits` | Arithmetic | ✅ PASSED | $\sigma(z)$ arithmetic verified |
| **TC-07** | `test_operating_point_a_returns_phase7_f1_thresholds` | Thresholds | ✅ PASSED | F1-optimal thresholds retrieved |
| **TC-07b** | `test_operating_point_b_youden_thresholds_differ_from_f1` | Thresholds | ✅ PASSED | Balanced Youden distinction |
| **TC-08** | `test_returned_thresholds_equal_applied_thresholds` | Threshold Integrity | ✅ PASSED | Applied thresholds == API thresholds |
| **TC-09** | `test_predicted_labels_consistent_with_probabilities_and_thresholds` | Decision Logic | ✅ PASSED | Boolean flags match $p \ge \tau$ |
| **TC-11** | `test_xray_service_returns_independent_results_per_call` | Session State | ✅ PASSED | UUID uniqueness, no cross-pollution |
| **TC-14** | `test_non_finite_probability_rejected_by_uncertainty_analyzer` | Robustness | ✅ PASSED | NaN and Inf raise `ValueError` |
| **TC-15** | `test_missing_disease_label_in_calibration_manager_fails_closed` | Calibration | ✅ PASSED | Unknown disease raises `ValueError` |
| **TC-15b** | `test_unknown_operating_point_fails_closed_in_calibration_manager` | Calibration | ✅ PASSED | Unknown OP raises `ValueError` |
| **TC-BUG-01** | `test_calibrated_probabilities_genuinely_calibrated` | **Defect 1 Guard** | ✅ PASSED | **Temperature scaling verified ($p_{\text{cal}} \ne p_{\text{raw}}$)** |
| **TC-BUG-02** | `test_bug002_flag_uses_is_positive_from_prediction_engine` | **Defect 2 Guard** | ✅ PASSED | **Authoritative decision from engine preserved** |
| **TC-BUG-03** | `test_nih_csv_thresholds_strictly_isolated_from_phase7` | **Defect 3 Guard** | ✅ PASSED | **NIH CSV isolated to DenseNet121 only** |

---

## 2. In-Depth Analysis of Phase 2 Defect Regressions

### TC-BUG-01: Defect 1 — Misleading Calibrated Probabilities
- **Pre-Fix Vulnerability:** `calibrated_probabilities` was an exact duplicate of `raw_probabilities` ($p_{\text{cal}} = p_{\text{raw}}$), misrepresenting uncalibrated model outputs as post-hoc calibrated.
- **Correction Applied:** Integrated Phase 9.6 per-class temperature scaling ($T_c$ derived from NLL minimization on $13,501$ validation cases):
  $$p_{\text{cal}} = \frac{1}{1 + e^{-z / T_c}}$$
  Where $T_{\text{Cardiomegaly}} = 1.5219$, $T_{\text{Edema}} = 1.3017$, $T_{\text{Consolidation}} = 1.3429$, $T_{\text{Atelectasis}} = 1.4699$.
- **Regression Verification:** Test asserts that $p_{\text{cal}} \ne p_{\text{raw}}$ for all classes with $T_c \ne 1.0$, while remaining strictly within $[0.0, 1.0]$. Test passed with 0 errors.

### TC-BUG-02: Defect 2 — Duplicate Threshold Evaluation
- **Pre-Fix Vulnerability:** Service layer read `probability` rounded to 4 decimal places from the summary dict, then re-computed `flag = bool(prob >= thresh)`, creating boundary disagreement risk with the full-precision `is_positive` flag computed in `uncertainty_analyzer`.
- **Correction Applied:** `flag` now authoritatively takes `detail.get("is_positive")` directly from the prediction engine.
- **Regression Verification:** Test asserts that for repeated synthetic samples, `response.predicted_labels[disease]` matches `raw_res["findings"][disease]["is_positive"]` exactly. Test passed with 0 errors.

### TC-BUG-03: Defect 3 — Isolation of Legacy NIH CSV Thresholds
- **Pre-Fix Vulnerability:** `XRayService` loaded `nih_validation_thresholds.csv` during initialization into an orphaned field `self.nih_thresholds`. Server logs printed "Loaded 6 calibrated thresholds from nih_validation_thresholds.csv", confusing auditors into believing these thresholds (e.g. Cardiomegaly 0.9502) governed Phase 7 MultiScale inference.
- **Correction Applied:** Field was renamed to `self._legacy_densenet_nih_thresholds`, startup log message explicitly clarifies strict scoping to `densenet121_nih_6disease` only, and the field is strictly connected to the DenseNet121 fallback path.
- **Regression Verification:** Test asserts that Phase 7 resolution returns $0.8700$ for Cardiomegaly, that `_legacy_densenet_nih_thresholds` exists and contains $0.9502$, and that the CSV value is strictly segregated from Phase 7. Test passed with 0 errors.

---

## 3. Frontend & Build Parity Status

- **API Compatibility:** No breaking schema modifications were introduced. The fields `raw_probabilities`, `calibrated_probabilities`, `thresholds`, and `predicted_labels` retain their exact Pydantic types (`Dict[str, float]` and `Dict[str, bool]`).
- **Frontend Build State:** Frontend components (`frontend/src/features/xray/XrayPage.tsx` and `DoctorResearcherXRayView.tsx`) read from `predictions[disease].probability` and `predictions[disease].threshold`, both of which remain untouched in layout and format.
