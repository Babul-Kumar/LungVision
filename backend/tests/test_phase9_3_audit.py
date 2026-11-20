"""
Unit and integration tests for Phase 9.3 — Statistical Reliability & External Generalization.

Verifies:
1. Frozen checkpoint SHA-256 and MultiScaleDenseNet121 architecture.
2. Decision margin terminology, threshold separation, DecisionMarginLevel enum, backward compatibility.
3. Input validation: fail-closed rejection of NaN, Inf, and out-of-bound probabilities/thresholds.
4. Empirical Youden J thresholds, fail-closed rejection of unknown operating points and diseases.
5. DICOM MONOCHROME1 inversion, MONOCHROME2 pass-through, and double-inversion prevention.
6. Bit-for-bit preprocessing parity between Variant A and Phase7Preprocessor.
7. Leakage-safe 5-fold patient-stratified calibration cross-fitting and sample size checks.
8. Presence and schema validity of all 10 Phase 9.3 audit deliverables in reports/phase9_3/.
"""

import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
import torch

from backend.app.config import BASE_DIR
from backend.app.models.multiscale_densenet import DISEASE_LABELS, Phase7MultiScaleDenseNet121
from backend.app.inference.prediction_engine import (
    EXPECTED_PHASE7_SHA256,
    PRIMARY_CHECKPOINT_PATH,
    prediction_engine
)
from backend.app.inference.uncertainty import (
    uncertainty_analyzer,
    DecisionMarginLevel,
    ConfidenceLevel,
    DiseasePredictionDetail,
    ClinicalRecommendation
)
from backend.app.inference.calibration import (
    calibration_manager,
    OperatingPoint,
    PHASE7_F1_OPTIMAL_THRESHOLDS,
    PHASE7_BALANCED_YOUDEN_THRESHOLDS,
    PHASE7_HIGH_SENSITIVITY_THRESHOLDS,
    compute_operating_point_metrics
)
from backend.app.inference.phase9_preprocessing import (
    phase9_preprocessing,
    phase9_calibration,
    VARIANT_A,
    VARIANT_E,
    decode_dicom_to_pil,
    _detect_monochrome1
)
from backend.app.inference.preprocessing import phase7_preprocessor

REPORTS_DIR = BASE_DIR / "reports" / "phase9_3"


# =============================================================================
# 1. Checkpoint & Model Architecture
# =============================================================================

def test_frozen_checkpoint_cryptographic_integrity():
    """Verify frozen checkpoint SHA-256 is exactly 7dc735ee...23 and strictly unchanged."""
    assert PRIMARY_CHECKPOINT_PATH.exists()
    computed_sha256 = prediction_engine._compute_sha256(PRIMARY_CHECKPOINT_PATH)
    assert computed_sha256 == EXPECTED_PHASE7_SHA256
    assert prediction_engine.checkpoint_sha256 == EXPECTED_PHASE7_SHA256


def test_multiscale_densenet_parameter_count():
    """Verify MultiScaleDenseNet121 has exactly 8,071,942 parameters."""
    total_params = sum(p.numel() for p in prediction_engine.model.parameters())
    assert total_params == 8071942


def test_deterministic_forward_pass():
    """Verify that multiple consecutive forward passes produce identical logits."""
    dummy = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        logits1 = prediction_engine.model(dummy).cpu().numpy()
        logits2 = prediction_engine.model(dummy).cpu().numpy()
    np.testing.assert_array_equal(logits1, logits2)


# =============================================================================
# 2. Uncertainty & Decision Margin Terminology
# =============================================================================

def test_decision_margin_level_enum():
    """Verify DecisionMarginLevel enum and backward compatible ConfidenceLevel alias."""
    assert DecisionMarginLevel.HIGH.value == "HIGH"
    assert DecisionMarginLevel.MODERATE.value == "MODERATE"
    assert DecisionMarginLevel.LOW.value == "LOW"
    assert DecisionMarginLevel.BORDERLINE.value == "BORDERLINE"
    assert ConfidenceLevel is DecisionMarginLevel


def test_disease_prediction_detail_fields_and_dict():
    """Verify DiseasePredictionDetail contains decision_margin, threshold_separation, and legacy fields."""
    detail = uncertainty_analyzer.assess_disease("Cardiomegaly", 0.90, 0.87)
    assert detail.decision_margin == pytest.approx(0.03, abs=1e-4)
    assert detail.threshold_separation == pytest.approx(0.03, abs=1e-4)
    assert detail.margin == pytest.approx(0.03, abs=1e-4)
    assert detail.decision_margin_level == DecisionMarginLevel.BORDERLINE
    assert detail.confidence_level == ConfidenceLevel.BORDERLINE

    d = detail.to_dict()
    assert "decision_margin" in d
    assert "threshold_separation" in d
    assert "decision_margin_level" in d
    assert "margin" in d
    assert "confidence_level" in d
    assert d["decision_margin"] == 0.03
    assert d["decision_margin_level"] == "BORDERLINE"


def test_decision_margin_tiers():
    """Verify boundary thresholds for BORDERLINE (<0.05), LOW (<0.15), MODERATE (<0.30), HIGH (>=0.30)."""
    tau = 0.50
    assert uncertainty_analyzer.assess_disease("Cardiomegaly", 0.52, tau).decision_margin_level == DecisionMarginLevel.BORDERLINE
    assert uncertainty_analyzer.assess_disease("Cardiomegaly", 0.60, tau).decision_margin_level == DecisionMarginLevel.LOW
    assert uncertainty_analyzer.assess_disease("Cardiomegaly", 0.72, tau).decision_margin_level == DecisionMarginLevel.MODERATE
    assert uncertainty_analyzer.assess_disease("Cardiomegaly", 0.85, tau).decision_margin_level == DecisionMarginLevel.HIGH


def test_uncertainty_input_validation():
    """Verify that assess_disease strictly raises ValueError for out-of-bounds, NaN, or Inf inputs."""
    with pytest.raises(ValueError):
        uncertainty_analyzer.assess_disease("Cardiomegaly", -0.05, 0.50)
    with pytest.raises(ValueError):
        uncertainty_analyzer.assess_disease("Cardiomegaly", 1.05, 0.50)
    with pytest.raises(ValueError):
        uncertainty_analyzer.assess_disease("Cardiomegaly", float("nan"), 0.50)
    with pytest.raises(ValueError):
        uncertainty_analyzer.assess_disease("Cardiomegaly", float("inf"), 0.50)
    with pytest.raises(ValueError):
        uncertainty_analyzer.assess_disease("Cardiomegaly", 0.50, -0.1)
    with pytest.raises(ValueError):
        uncertainty_analyzer.assess_disease("Cardiomegaly", 0.50, 1.2)


# =============================================================================
# 3. Operating Points & Youden Thresholds
# =============================================================================

def test_operating_points_thresholds_values():
    """Verify that BALANCED_YOUDEN matches empirical validation Youden J thresholds."""
    youden_thresh = calibration_manager.get_thresholds(OperatingPoint.BALANCED_YOUDEN)
    assert youden_thresh["Cardiomegaly"] == 0.3750
    assert youden_thresh["Edema"] == 0.0790
    assert youden_thresh["Consolidation"] == 0.3162
    assert youden_thresh["Pneumonia"] == 0.1126
    assert youden_thresh["Atelectasis"] == 0.4114
    assert youden_thresh["Pneumothorax"] == 0.2410


def test_calibration_manager_unknown_point_raises_value_error():
    """Verify that requesting an unknown operating point raises ValueError."""
    with pytest.raises(ValueError):
        calibration_manager.get_thresholds("non_existent_point")
    with pytest.raises(ValueError):
        calibration_manager.set_active_operating_point("invalid_operating_point")


def test_calibration_manager_unknown_disease_raises_value_error():
    """Verify that requesting threshold for an unknown disease raises ValueError."""
    with pytest.raises(ValueError):
        calibration_manager.get_threshold("Unknown_Condition_XYZ")


def test_compute_operating_point_metrics():
    """Verify empirical threshold metrics calculation function."""
    y_true = np.array([1, 1, 0, 0, 1])
    y_prob = np.array([0.9, 0.7, 0.2, 0.8, 0.4])
    metrics = compute_operating_point_metrics(y_true, y_prob, threshold=0.5)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["tn"] == 1
    assert metrics["fn"] == 1
    assert metrics["sensitivity"] == pytest.approx(2 / 3)
    assert metrics["specificity"] == pytest.approx(1 / 2)
    assert metrics["youden_j"] == pytest.approx((2 / 3) + (1 / 2) - 1.0)


# =============================================================================
# 4. DICOM & Medical Robustness
# =============================================================================

def test_monochrome1_inversion_and_double_inversion_guard():
    """Verify MONOCHROME1 is inverted, MONOCHROME2 is preserved, and double inversion is blocked."""
    # Synthetic MONOCHROME1 image
    mono1_img = Image.fromarray(np.full((100, 100), 240, dtype=np.uint8), mode="L")
    mono1_img._dicom_photometric = "MONOCHROME1"
    _, meta1 = phase9_preprocessing.variant_e(mono1_img)
    assert meta1["monochrome1_inversion_applied"] is True

    # Image that has already been inverted by DICOM reader
    mono1_already_inverted = Image.fromarray(np.full((100, 100), 15, dtype=np.uint8), mode="L")
    mono1_already_inverted._dicom_photometric = "MONOCHROME1"
    mono1_already_inverted._monochrome1_inverted = True
    tensor2, meta2 = phase9_preprocessing.variant_e(mono1_already_inverted)
    assert meta2["monochrome1_inversion_applied"] is True
    # Tensor should reflect dark pixel values without inverting back to bright
    assert tensor2.mean().item() < 0.0  # ImageNet normalised dark region has negative mean

    # MONOCHROME2 image
    mono2_img = Image.fromarray(np.full((100, 100), 15, dtype=np.uint8), mode="L")
    mono2_img._dicom_photometric = "MONOCHROME2"
    _, meta3 = phase9_preprocessing.variant_e(mono2_img)
    assert meta3["monochrome1_inversion_applied"] is False


# =============================================================================
# 5. Preprocessing Baseline Parity
# =============================================================================

def test_variant_a_exact_parity_with_phase7_preprocessor():
    """Verify that Variant A outputs bit-for-bit identical tensors to Phase7Preprocessor."""
    np.random.seed(123)
    arr = np.random.randint(0, 256, (320, 320, 3), dtype=np.uint8)
    pil_img = Image.fromarray(arr)

    t_p7 = phase7_preprocessor.preprocess(pil_img)
    t_va, meta = phase9_preprocessing.variant_a(pil_img)

    max_diff = torch.max(torch.abs(t_p7 - t_va)).item()
    assert max_diff == 0.0
    assert meta["variant_id"] == VARIANT_A


# =============================================================================
# 6. Leakage-Safe Probability Calibration
# =============================================================================

def test_leakage_safe_calibration_cross_fitting():
    """Verify 5-fold patient-stratified calibration cross-fitting with sample size check."""
    np.random.seed(42)
    n_samples = 200
    n_classes = 6
    logits = np.random.randn(n_samples, n_classes)
    labels = np.random.randint(0, 2, (n_samples, n_classes))
    patient_ids = np.repeat(np.arange(50), 4)  # 50 patients, 4 images each

    cal_res = phase9_calibration.cross_fitting_calibration(
        logits_val=logits,
        labels_val=labels,
        patient_ids=patient_ids,
        n_splits=5,
        random_state=42
    )

    assert "uncalibrated" in cal_res
    assert "global_temperature" in cal_res
    assert "per_class_temperature" in cal_res
    assert "isotonic_regression" in cal_res
    assert 0.0 <= cal_res["uncalibrated"]["ece"] <= 1.0
    assert 0.0 <= cal_res["isotonic_regression"]["ece"] <= 1.0
    assert "sample_size_guard_triggered" in cal_res["isotonic_regression"]


# =============================================================================
# 7. Audit Deliverables Verification
# =============================================================================

def test_all_ten_phase9_3_deliverables_exist():
    """Verify all 10 required audit files are generated in reports/phase9_3/."""
    expected_files = [
        "audit_summary.md",
        "model_integrity.json",
        "preprocessing_parity.json",
        "uncertainty_audit.json",
        "threshold_audit.json",
        "calibration_metrics.json",
        "external_evaluation.json",
        "dataset_manifest.json",
        "statistical_report.json",
        "environment.json"
    ]
    for filename in expected_files:
        p = REPORTS_DIR / filename
        assert p.exists(), f"Missing audit deliverable: {filename}"
        assert p.stat().st_size > 0, f"Empty audit deliverable: {filename}"


def test_audit_deliverables_schema_validity():
    """Verify that all JSON audit deliverables parse cleanly with expected top-level keys."""
    json_files = {
        "model_integrity.json": ["sha256", "total_parameters", "architecture", "forward_pass_deterministic"],
        "preprocessing_parity.json": ["variant_a_vs_phase7_max_diff", "exact_parity_verified"],
        "uncertainty_audit.json": ["terminology_alignment", "backward_compatibility_preserved", "input_validation"],
        "threshold_audit.json": ["operating_points", "empirical_youden_analysis", "unknown_point_raises_value_error"],
        "calibration_metrics.json": ["uncalibrated", "global_temperature_scaling", "isotonic_regression"],
        "external_evaluation.json": ["cohorts_evaluated", "generalization_gap_analysis"],
        "dataset_manifest.json": ["datasets"],
        "statistical_report.json": ["methodology", "local_cohort_bootstrap", "chexpert_cohort_bootstrap"],
        "environment.json": ["python_version", "pytorch_version", "os"]
    }
    for filename, required_keys in json_files.items():
        filepath = REPORTS_DIR / filename
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        for key in required_keys:
            assert key in data, f"Key '{key}' missing from {filename}"
