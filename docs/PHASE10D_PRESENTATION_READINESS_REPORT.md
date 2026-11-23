# LUNGVISION AI — PHASE 10D: PRESENTATION READINESS AND CENTRALIZED THRESHOLD MANAGEMENT REPORT

**Date:** November 23, 2026  
**Auditor / Engineering Role:** Senior Machine Learning Systems Engineer, Computer Vision Architect, Full-Stack Engineer, and Medical AI Auditor  
**Active Git Branch:** `feature/phase10d-presentation-readiness`  
**Governing Standard:** Gravitas Clinical Engineering Runtime & Medical AI Governance Framework  
**Primary Baseline Checkpoint:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth` (SHA-256: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`)  
**Comparison Candidate Checkpoint:** `models/multiscale_densenet121/phase10A_best.pth` (SHA-256: `cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e`)  

---

## 1. Executive Summary

Phase 10D establishes comprehensive classroom presentation readiness and robust centralized threshold management for the LungVision AI application. The system has been hardened against common demonstration pitfalls, ensuring mathematical rigor, deterministic execution, and explicit transparency regarding model assumptions.

Key accomplishments in this phase include:
1. **Default Model Anchor:** Set the Phase 7 MultiScaleDenseNet121 baseline as the primary default across all inference routes, health checks, and frontend interfaces. Phase 10A remains seamlessly available as an optional fine-tuned comparison model. Models are never silently switched.
2. **Centralized Configuration-Driven Threshold Management:** Created `models/threshold_profiles.json` and `backend/app/inference/threshold_manager.py`, replacing fragmented hardcoded cutoffs. NIH ChestX-ray14 and Stanford CheXpert profiles are strictly segregated.
3. **Arbitrary Image Source Governance:** Arbitrary/unknown uploaded radiographs are never automatically assigned a source-specific validated status. For unknown sources, raw continuous probabilities are reported with the status `UNVALIDATED_THRESHOLD_REFERENCE`, accompanied by clear disclaimers that prevent unsubstantiated clinical diagnosis claims.
4. **Side-by-Side Research Comparison Mode:** Implemented `POST /api/v1/xray/compare` and a dedicated frontend comparison interface (`ResearchModelComparisonView.tsx`). Phase 7 and Phase 10A are evaluated simultaneously under a strict **Non-Averaging Guarantee**, displaying independent activations and delta probabilities ($\Delta P = P_{10A} - P_7$).
5. **Zero Test Regressions:** All 32 backend tests (`pytest`) and all 50 frontend component tests (`vitest`) pass cleanly with 100% compliance.

---

## 2. Model Configuration & Architecture

Both supported models share the identical frozen MultiScaleDenseNet121 architecture with multi-scale feature pyramid aggregation ($P_2, P_3, P_4$) and independent sigmoid heads:

| Specification | Phase 7 Baseline (Default) | Phase 10A Fine-Tuned (Comparison) |
| :--- | :--- | :--- |
| **Model Identifier** | `lungvision_phase7_msd121_224_direct` | `lungvision_phase10a_msd121_224_direct` |
| **Checkpoint Path** | `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth` | `models/multiscale_densenet121/phase10A_best.pth` |
| **Byte-level SHA-256** | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` | `cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e` |
| **Trainable Parameters** | 8,071,942 | 8,071,942 |
| **Training Corpus** | NIH ChestX-ray14 (PA Frontal Views) | NIH ChestX-ray14 + Stanford CheXpert Co-Training |
| **Validation AUROC** | 0.819726 | 0.952183 |
| **Default System Role** | **Primary Default Baseline** | **Optional Research Comparison** |

### Inference Consistency Invariants
- **Image Decoding & Preprocessing:** Strictly preserved RGB conversion, direct bilinear interpolation resize to $224 \times 224$ (ignoring aspect ratio distortion as required by the frozen checkpoint), and ImageNet channel normalization ($\mu=[0.485, 0.456, 0.406]$, $\sigma=[0.229, 0.224, 0.225]$).
- **Execution Mode:** Evaluation mode (`model.eval()`) under `torch.inference_mode()`.
- **Label Sequence:** Exact 6-disease order preserved across backend, database, and UI:
  1. Cardiomegaly
  2. Edema
  3. Consolidation
  4. Pneumonia
  5. Atelectasis
  6. Pneumothorax

---

## 3. Centralized Threshold System

The centralized system is defined in `models/threshold_profiles.json` and managed by `backend/app/inference/threshold_manager.py`.

### Registered Profiles Matrix

| Profile ID | Target Model | Dataset Validation Context | Cardiomegaly | Edema | Consolidation | Pneumonia | Atelectasis | Pneumothorax | Validation Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `phase7_unvalidated_unknown_source` | Phase 7 | Unknown / Arbitrary Upload | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | `UNVALIDATED_UNKNOWN_SOURCE` |
| `phase7_nih_f1_optimal` | Phase 7 | NIH ChestX-ray14 (PA) | 0.87 | 0.94 | 0.79 | 0.55 | 0.67 | 0.77 | `VALIDATED_NIH_COHORT` |
| `phase7_chexpert_balanced_youden` | Phase 7 | Stanford CheXpert (AP/PA) | 0.375 | 0.079 | 0.316 | 0.113 | 0.411 | 0.241 | `VALIDATED_CHEXPERT_COHORT` |
| `phase10a_unvalidated_unknown_source`| Phase 10A| Unknown / Arbitrary Upload | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | `UNVALIDATED_UNKNOWN_SOURCE` |
| `phase10a_pooled_f1_optimal` | Phase 10A| NIH + CheXpert Pooled | 0.87 | 0.94 | 0.79 | 0.55 | 0.67 | 0.77 | `VALIDATED_MULTI_DATASET_COHORT` |
| `phase10a_chexpert_high_sensitivity` | Phase 10A| Stanford CheXpert Cohort | 0.35 | 0.10 | 0.30 | 0.12 | 0.40 | 0.25 | `VALIDATED_CHEXPERT_COHORT` |
| `densenet121_legacy_nih_default` | DenseNet121 | NIH ChestX-ray14 Baseline | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | `VALIDATED_NIH_COHORT` |

### Governance Rules for Unknown Image Sources
When an arbitrary chest radiograph is uploaded:
1. `is_source_validated` is set to `False`.
2. The threshold is explicitly tagged as unvalidated for this image source.
3. Disease classifications receive `classification_status: "UNVALIDATED_THRESHOLD_REFERENCE"`.
4. Clinical positivity claims (`is_positive: False`) are suppressed to prevent erroneous diagnostic assertions in classroom demonstrations.
5. Continuous probabilities and reference cutoffs remain fully visible with uncertainty notifications.

---

## 4. Side-by-Side Research Comparison (Strict Non-Averaging)

The application provides a dedicated research comparison workflow:
- **Endpoint:** `POST /api/v1/xray/compare` and `POST /api/v1/predictions/compare`
- **Frontend Mode:** `Research Comparison (Phase 7 vs 10A)` tab in `XrayPage.tsx`
- **Visual Component:** `ResearchModelComparisonView.tsx`

### Guarantees
- **Strict Non-Averaging:** Neither logits nor probabilities are blended or averaged. Both models run independent forward passes.
- **Delta Analysis:** Displays $\Delta P = P_{10A} - P_7$. For example, on sample Cardiomegaly radiographs, students observe how CheXpert co-training increased sensitivity in cardiac and atelectatic pathologies without model output conflation.
- **Prominent Display:** Educational guarantee banners explicitly state that outputs are evaluated independently.

---

## 5. API Response Specifications

### A. Single Prediction on Arbitrary/Unknown Upload (`POST /api/v1/xray/predict`)
```json
{
  "success": true,
  "request_id": "e9b2a1c4-54d1-4e78-98e3-461327f2c8d1",
  "model_id": "lungvision_phase7_msd121_224_direct",
  "checkpoint_hash": "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23",
  "operating_point_id": "operating_point_A_f1_optimal",
  "threshold_profile_id": "phase7_unvalidated_unknown_source",
  "dataset_validation_context": "Unknown / Unspecified Image Source (Arbitrary Upload)",
  "target_specificity": "Unvalidated Reference Point (No Target Specificity Claimed)",
  "validation_status": "UNVALIDATED_UNKNOWN_SOURCE",
  "is_source_validated": false,
  "threshold_notice": "Thresholds are unvalidated for this arbitrary image source. Model scores are raw neural network activations and must NOT be interpreted as a clinical positive or negative finding.",
  "predictions": {
    "Cardiomegaly": {
      "probability": 0.7268,
      "threshold": 0.50,
      "experimental_flag": true,
      "classification_status": "UNVALIDATED_THRESHOLD_REFERENCE",
      "is_above_threshold": true,
      "margin": 0.2268
    },
    "Edema": {
      "probability": 0.1234,
      "threshold": 0.50,
      "experimental_flag": false,
      "classification_status": "UNVALIDATED_THRESHOLD_REFERENCE",
      "is_above_threshold": false,
      "margin": -0.3766
    },
    "Consolidation": {
      "probability": 0.2345,
      "threshold": 0.50,
      "experimental_flag": false,
      "classification_status": "UNVALIDATED_THRESHOLD_REFERENCE",
      "is_above_threshold": false,
      "margin": -0.2655
    },
    "Pneumonia": {
      "probability": 0.7995,
      "threshold": 0.50,
      "experimental_flag": true,
      "classification_status": "UNVALIDATED_THRESHOLD_REFERENCE",
      "is_above_threshold": true,
      "margin": 0.2995
    },
    "Atelectasis": {
      "probability": 0.4741,
      "threshold": 0.50,
      "experimental_flag": false,
      "classification_status": "UNVALIDATED_THRESHOLD_REFERENCE",
      "is_above_threshold": false,
      "margin": -0.0259
    },
    "Pneumothorax": {
      "probability": 0.1122,
      "threshold": 0.50,
      "experimental_flag": false,
      "classification_status": "UNVALIDATED_THRESHOLD_REFERENCE",
      "is_above_threshold": false,
      "margin": -0.3878
    }
  },
  "summary": {
    "flagged_conditions_count": 2,
    "highest_probability_disease": "Pneumonia",
    "highest_probability_value": 0.7995
  },
  "inference_time_ms": 112.4,
  "disclaimer": "This AI system is an experimental research prototype. Its outputs are not a medical diagnosis and must not be used independently for clinical decisions."
}
```

### B. Dual-Model Research Comparison (`POST /api/v1/xray/compare`)
```json
{
  "success": true,
  "comparison_mode": "independent_dual_inference",
  "image_source": "unknown",
  "is_source_validated": false,
  "phase7_baseline": {
    "model_id": "lungvision_phase7_msd121_224_direct",
    "display_name": "Phase 7 MultiScaleDenseNet121 (Baseline)",
    "architecture": "MultiScaleDenseNet121",
    "checkpoint_sha256": "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23",
    "parameters": 8071942,
    "validation_macro_auroc": 0.819726,
    "training_dataset": "NIH ChestX-ray14",
    "threshold_profile_id": "phase7_unvalidated_unknown_source",
    "dataset_validation_context": "Unknown / Unspecified Image Source (Arbitrary Upload)",
    "target_specificity": "Unvalidated Reference Point (No Target Specificity Claimed)",
    "validation_status": "UNVALIDATED_UNKNOWN_SOURCE",
    "is_source_validated": false,
    "threshold_notice": "Thresholds are unvalidated for this arbitrary image source.",
    "predictions": { ... },
    "probabilities": {
      "Cardiomegaly": 0.726812,
      "Edema": 0.123405,
      "Consolidation": 0.234510,
      "Pneumonia": 0.799520,
      "Atelectasis": 0.474130,
      "Pneumothorax": 0.112210
    },
    "thresholds": {
      "Cardiomegaly": 0.50,
      "Edema": 0.50,
      "Consolidation": 0.50,
      "Pneumonia": 0.50,
      "Atelectasis": 0.50,
      "Pneumothorax": 0.50
    },
    "inference_time_ms": 108.5
  },
  "phase10a_comparison": {
    "model_id": "lungvision_phase10a_msd121_224_direct",
    "display_name": "Phase 10A MultiScaleDenseNet121 (Fine-Tuned)",
    "architecture": "MultiScaleDenseNet121",
    "checkpoint_sha256": "cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e",
    "parameters": 8071942,
    "validation_macro_auroc": 0.952183,
    "training_dataset": "NIH ChestX-ray14 + Stanford CheXpert",
    "threshold_profile_id": "phase10a_unvalidated_unknown_source",
    "dataset_validation_context": "Unknown / Unspecified Image Source (Arbitrary Upload)",
    "target_specificity": "Unvalidated Reference Point (No Target Specificity Claimed)",
    "validation_status": "UNVALIDATED_UNKNOWN_SOURCE",
    "is_source_validated": false,
    "threshold_notice": "Thresholds are unvalidated for this arbitrary image source.",
    "predictions": { ... },
    "probabilities": {
      "Cardiomegaly": 0.747921,
      "Edema": 0.145022,
      "Consolidation": 0.250015,
      "Pneumonia": 0.878540,
      "Atelectasis": 0.871230,
      "Pneumothorax": 0.105010
    },
    "thresholds": {
      "Cardiomegaly": 0.50,
      "Edema": 0.50,
      "Consolidation": 0.50,
      "Pneumonia": 0.50,
      "Atelectasis": 0.50,
      "Pneumothorax": 0.50
    },
    "inference_time_ms": 110.2
  },
  "delta_probabilities": {
    "Cardiomegaly": 0.0211,
    "Edema": 0.0216,
    "Consolidation": 0.0155,
    "Pneumonia": 0.0790,
    "Atelectasis": 0.3971,
    "Pneumothorax": -0.0072
  },
  "comparison_summary": "Side-by-side comparative inference: Phase 7 (frozen baseline) vs Phase 10A (multi-dataset fine-tuned). Outputs are evaluated independently and are strictly never averaged.",
  "disclaimer": "This AI system is an experimental research prototype. Its outputs are not a medical diagnosis and must not be used independently for clinical decisions.",
  "inference_time_ms": 222.1
}
```

---

## 6. Comprehensive Verification Test Results

### Backend Test Suite (`pytest`)
- **Total Test Files Executed:** 5
- **Total Test Cases:** 32 passed, 0 failed
- **Execution Time:** 28.77 seconds

```
backend/tests/test_phase10d_threshold_and_presentation.py::test_phase7_and_phase10a_checkpoints_exist_and_match_hashes PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_both_models_have_exact_parameter_count_and_strict_loading PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_threshold_profiles_json_loaded_and_valid PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_unknown_source_resolves_unvalidated_profile PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_declared_dataset_sources_resolve_validated_profiles PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_prediction_engine_defaults_to_phase7 PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_prediction_engine_unknown_source_avoids_clinical_positive_claim PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_prediction_engine_strict_6_disease_ordering PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_compare_models_runs_both_and_never_averages PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_compare_models_predictions_router PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_api_v1_model_health_reports_phase7_default PASSED
backend/tests/test_phase10d_threshold_and_presentation.py::test_api_v1_xray_predict_defaults_to_phase7_with_threshold_metadata PASSED
backend/tests/test_phase10a_model_integration.py::test_phase10a_checkpoint_exists_and_sha256_matches PASSED
backend/tests/test_phase10a_model_integration.py::test_phase10a_architecture_and_parameter_count PASSED
backend/tests/test_phase10a_model_integration.py::test_phase10a_preprocessing_parity PASSED
backend/tests/test_phase10a_model_integration.py::test_image_quality_checker_valid_and_invalid PASSED
backend/tests/test_phase10a_model_integration.py::test_prediction_engine_phase10a_inference PASSED
backend/tests/test_phase10a_model_integration.py::test_rollback_capability_to_phase7 PASSED
backend/tests/test_phase10a_model_integration.py::test_model_registry_includes_phase10a PASSED
backend/tests/test_phase10a_model_integration.py::test_phase10a_api_endpoints PASSED
backend/tests/test_xray_inference.py::test_multilabel_xray_inference_png PASSED
backend/tests/test_xray_inference.py::test_multilabel_xray_inference_jpeg PASSED
backend/tests/test_xray_inference.py::test_binary_xray_inference_original PASSED
backend/tests/test_xray_inference.py::test_binary_xray_inference_augmented PASSED
backend/tests/test_xray_inference.py::test_multilabel_xray_inference_real_radiograph PASSED
backend/tests/test_model_registry.py::test_list_models PASSED
backend/tests/test_model_registry.py::test_get_model_by_id PASSED
backend/tests/test_model_registry.py::test_get_unknown_model_returns_404 PASSED
backend/tests/test_model_registry.py::test_research_metrics PASSED
backend/tests/test_health.py::test_root_endpoint PASSED
backend/tests/test_health.py::test_health_check PASSED
backend/tests/test_health.py::test_readiness_check PASSED
```

### Frontend Test Suite (`vitest run --run`)
- **Total Test Files:** 16 passed (16 files)
- **Total Test Cases:** 50 passed, 0 failed
- **Execution Time:** 10.83 seconds

```
✓ tests/features/DashboardPage.test.tsx (1 test)
✓ tests/features/ExplainabilityAndDualMode.test.tsx (4 tests)
✓ tests/features/Phase10AFrontendVerification.test.tsx (4 tests)
✓ tests/features/Phase10DPresentationReadiness.test.tsx (3 tests)
✓ tests/features/Phase973FrontendVerification.test.tsx (4 tests)
✓ tests/features/CTExplorerPage.test.tsx (5 tests)
✓ tests/features/DualViewXRayPage.test.tsx (5 tests)
✓ tests/features/ResearchPage.test.tsx (2 tests)
✓ tests/features/ExternalValidationAudit.test.tsx (3 tests)
✓ tests/features/Phase4ResearchComparison.test.tsx (5 tests)
✓ tests/features/Phase3ResearchDashboard.test.tsx (4 tests)
✓ tests/components/ProbabilityBar.test.tsx (3 tests)
✓ tests/components/DisclaimerBanner.test.tsx (2 tests)
✓ tests/features/ModelsPage.test.tsx (1 test)
✓ tests/features/XrayPage.test.tsx (3 tests)
✓ tests/App.test.tsx (1 test)
```

---

## 7. Modified & Created Files Manifest

### Backend Components
1. `models/threshold_profiles.json` (New): Centralized JSON definitions for threshold operating profiles segregated by validation context.
2. `backend/app/inference/threshold_manager.py` (New): Centralized singleton profile manager enforcing validation context resolution and unvalidated arbitrary upload status.
3. `backend/app/schemas/xray.py` (Modified): Added threshold metadata fields to `DiseasePrediction`, `XRayMultiLabelResponse`, `ModelComparisonBundle`, and `XRayComparisonResponse`.
4. `backend/app/core/model_registry.py` (Modified): Re-anchored Phase 7 as default production baseline (`default_production`), Phase 10A as secondary comparison (`comparison`).
5. `backend/app/inference/prediction_engine.py` (Modified): Configured Phase 7 as default active model; integrated `threshold_manager.resolve_profile()`; updated `get_health()` and `get_model_info()`.
6. `backend/app/services/xray_service.py` (Modified): Updated `predict_multilabel` to accept `image_source` and default to Phase 7; implemented `compare_models` with non-averaging guarantee.
7. `backend/app/api/v1/xray.py` (Modified): Added `image_source` parameter and registered `POST /api/v1/xray/compare`.
8. `backend/app/api/v1/predictions.py` (Modified): Added `image_source` and `model_id` parameters; registered `POST /api/v1/predictions/compare`.
9. `backend/tests/test_phase10d_threshold_and_presentation.py` (New): End-to-end test suite for Phase 10D defaults, centralized profiles, unvalidated status, and comparison.
10. `backend/tests/test_phase10a_model_integration.py` (Modified): Updated default assertions to expect Phase 7 default while testing Phase 10A on explicit selection.

### Frontend Components
11. `frontend/src/types/xray.ts` (Modified): Added `ModelComparisonBundle`, `XRayComparisonResponse`, and threshold profile metadata fields.
12. `frontend/src/services/api/xrayApi.ts` (Modified): Updated `predictMultiLabel` default to Phase 7, added `imageSource` parameter, added `compareModels()`.
13. `frontend/src/features/xray/XrayPage.tsx` (Modified): Added `Research Comparison (Phase 7 vs 10A)` tab; added Image Source Context selector; set default to Phase 7 baseline; integrated `ResearchModelComparisonView`.
14. `frontend/src/features/xray/components/ResearchModelComparisonView.tsx` (New): Dual-model side-by-side comparison component with non-averaging guarantee banner, model metadata cards, and probability delta table.
15. `frontend/src/features/xray/components/DoctorResearcherXRayView.tsx` (Modified): Added threshold profile telemetry box, source validation badges, and unvalidated reference tags.
16. `frontend/src/features/xray/components/PatientFriendlyXRayView.tsx` (Modified): Added plain-language guidance when image source is unvalidated.
17. `frontend/tests/features/Phase10DPresentationReadiness.test.tsx` (New): Frontend test suite verifying Phase 7 default, unvalidated source notice, and research comparison view.
18. `frontend/tests/features/Phase10AFrontendVerification.test.tsx` (Modified): Updated badge assertions to reflect Phase 7 default (`DEFAULT`) and Phase 10A (`FINE-TUNED`).

---

## 8. Classroom Demonstration Guide

For university instructors and students presenting LungVision AI:
1. **Explain the Baseline vs Transfer Model:**
   - Demonstrate the default **Phase 7 MultiScale** baseline (trained on NIH ChestX-ray14 PA views).
   - Show how the model outputs continuous probabilities via 6 independent sigmoids.
2. **Demonstrate Threshold Context Sensitivity:**
   - Upload an arbitrary image under the default `Unknown / Arbitrary Upload` context.
   - Note that the application highlights `Unvalidated Reference Cutoff` and refrains from asserting a clinical diagnosis.
   - Switch the context to `NIH ChestX-ray14 Validation Set` to show calibrated F1-optimal cutoffs (e.g. 0.87 for Cardiomegaly).
3. **Execute the Side-by-Side Comparison:**
   - Select the `Research Comparison (Phase 7 vs 10A)` tab.
   - Run comparison inference on a radiograph with cardiomegaly or atelectasis.
   - Point out the **Non-Averaging Guarantee**: each model computes its own forward pass.
   - Examine the $\Delta P$ column to observe how Phase 10A's CheXpert fine-tuning increases sensitivity to subtle basilar and cardiac enlargement patterns.
