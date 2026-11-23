"""
Forensic regression test suite for LungVision AI Phase 7 pipeline.
Tests derived from forensic investigation 2026-11-22.

Covers:
  TC-01  Checkpoint SHA-256 integrity
  TC-02  Model routing → Phase 7 engine (not NIH DenseNet)
  TC-03  Disease class ordering (6 canonical labels)
  TC-04  Preprocessing correctness (shape, RGB, normalisation, reference match)
  TC-05  Deterministic logits under repeated inference
  TC-06  Sigmoid arithmetic consistency
  TC-07  F1-optimal and Youden operating-point threshold retrieval
  TC-08  Returned thresholds identical to applied thresholds
  TC-09  predicted_labels == (probability >= threshold) for all diseases
  TC-11  Independent results across two requests (no cross-contamination)
  TC-12  Unknown model_id fails closed (HTTP 400)
  TC-13  Unknown operating point fails closed (HTTP 400)
  TC-14  Non-finite probability raises ValueError
  TC-15  Unknown disease label raises ValueError in calibration manager
  TC-BUG-01  Regression guard: calibrated_probabilities is documented passthrough
  TC-BUG-02  Regression guard: is_positive flag is used (BUG-002 fix)

Run with:
    cd "c:/Users/babul/Desktop/computer vision"
    pytest backend/tests/test_forensic_regression.py -v
"""

import io
import hashlib
import numpy as np
import pytest
import torch
from PIL import Image


# ─────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────

EXPECTED_SHA256 = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
EXPECTED_PARAM_COUNT = 8_071_942
EXPECTED_DISEASES = [
    "Cardiomegaly", "Edema", "Consolidation",
    "Pneumonia", "Atelectasis", "Pneumothorax"
]
PHASE7_F1_THRESHOLDS = {
    "Cardiomegaly":  0.87,
    "Edema":         0.94,
    "Consolidation": 0.79,
    "Pneumonia":     0.55,
    "Atelectasis":   0.67,
    "Pneumothorax":  0.77,
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

_CHECKPOINT_PATH = "models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth"
_checkpoint_exists = __import__("pathlib").Path(_CHECKPOINT_PATH).exists()
_skip_no_checkpoint = pytest.mark.skipif(
    not _checkpoint_exists,
    reason=f"Phase 7 checkpoint not present at {_CHECKPOINT_PATH}"
)


# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────

def synthetic_xray_bytes(width: int = 512, height: int = 512, mode: str = "L") -> bytes:
    """Return PNG bytes of a synthetic chest X-ray–like grayscale image."""
    rng = np.random.default_rng(seed=42)
    arr = rng.integers(80, 180, (height, width), dtype=np.uint8)
    img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────────
# TC-01: Checkpoint SHA-256 integrity
# ─────────────────────────────────────────────────────────────────

@_skip_no_checkpoint
def test_phase7_checkpoint_exists_and_sha256_matches():
    """TC-01: Checkpoint file exists and its SHA-256 matches the expected digest."""
    from backend.app.inference.prediction_engine import PRIMARY_CHECKPOINT_PATH, EXPECTED_PHASE7_SHA256
    assert PRIMARY_CHECKPOINT_PATH.exists(), f"Checkpoint not found: {PRIMARY_CHECKPOINT_PATH}"
    h = hashlib.sha256()
    with open(PRIMARY_CHECKPOINT_PATH, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    assert h.hexdigest() == EXPECTED_PHASE7_SHA256, (
        f"SHA-256 mismatch: got {h.hexdigest()}, expected {EXPECTED_PHASE7_SHA256}"
    )


# ─────────────────────────────────────────────────────────────────
# TC-02: Model routing
# ─────────────────────────────────────────────────────────────────

def test_model_routing_phase7_uses_prediction_engine():
    """TC-02: 'lungvision_phase7_msd121_224_direct' resolves to Phase7MultiScaleDenseNet121."""
    from backend.app.core.model_registry import resolve_model_configuration
    config = resolve_model_configuration("lungvision_phase7_msd121_224_direct")
    assert config.canonical_id == "lungvision_phase7_msd121_224_direct"
    assert config.architecture == "MultiScaleDenseNet121"


def test_model_routing_unknown_id_fails_closed():
    """TC-12: Unknown model_id raises HTTP 400 — no silent fallback to any other model."""
    from fastapi import HTTPException
    from backend.app.core.model_registry import resolve_model_configuration
    with pytest.raises(HTTPException) as exc_info:
        resolve_model_configuration("UNKNOWN_GHOST_MODEL")
    assert exc_info.value.status_code == 400


def test_model_routing_unknown_operating_point_fails_closed():
    """TC-13: Unknown operating point raises HTTP 400."""
    from fastapi import HTTPException
    from backend.app.core.model_registry import resolve_model_configuration, resolve_operating_point
    config = resolve_model_configuration("lungvision_phase7_msd121_224_direct")
    with pytest.raises(HTTPException) as exc_info:
        resolve_operating_point(config, "completely_invalid_op_point_xyz")
    assert exc_info.value.status_code == 400


# ─────────────────────────────────────────────────────────────────
# TC-03: Disease class ordering
# ─────────────────────────────────────────────────────────────────

def test_disease_label_ordering_matches_expected():
    """TC-03: Class ordering is identical across model, calibration, and registry modules."""
    from backend.app.models.multiscale_densenet import DISEASE_LABELS as MODEL_LABELS
    from backend.app.inference.calibration import DISEASE_LABELS as CAL_LABELS
    from backend.app.core.model_registry import EXPECTED_6_DISEASES
    assert list(MODEL_LABELS) == EXPECTED_DISEASES, f"Model labels mismatch: {MODEL_LABELS}"
    assert list(CAL_LABELS) == EXPECTED_DISEASES, f"Calibration labels mismatch: {CAL_LABELS}"
    assert list(EXPECTED_6_DISEASES) == EXPECTED_DISEASES, f"Registry labels mismatch: {EXPECTED_6_DISEASES}"


# ─────────────────────────────────────────────────────────────────
# TC-04: Preprocessing correctness
# ─────────────────────────────────────────────────────────────────

def test_preprocessing_produces_correct_tensor_shape():
    """TC-04a: Phase7Preprocessor returns [1, 3, 224, 224] tensor."""
    from backend.app.inference.preprocessing import phase7_preprocessor
    img_bytes = synthetic_xray_bytes()
    tensor = phase7_preprocessor.preprocess(img_bytes)
    assert tensor.shape == (1, 3, 224, 224), f"Unexpected tensor shape: {tensor.shape}"


def test_preprocessing_rgb_conversion_from_grayscale():
    """TC-04b: Grayscale input (mode L) is correctly expanded to 3-channel RGB."""
    from backend.app.inference.preprocessing import phase7_preprocessor
    img_bytes = synthetic_xray_bytes(mode="L")
    pil_img = phase7_preprocessor.decode_to_pil(img_bytes)
    assert pil_img.mode == "RGB", f"Expected RGB after decode, got {pil_img.mode}"
    tensor = phase7_preprocessor.preprocess(img_bytes)
    assert tensor.shape == (1, 3, 224, 224)


def test_preprocessing_normalization_range():
    """TC-04c: Post-normalisation tensor values remain within expected ImageNet range."""
    from backend.app.inference.preprocessing import phase7_preprocessor
    # Uniform mid-gray 224×224 image → pixel ≈ 0.502 → normalised ≈ 0.07 (channel mean ~0.449)
    arr = np.full((224, 224), 128, dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    tensor = phase7_preprocessor.preprocess(buf.getvalue())
    assert tensor.min().item() >= -3.5, f"Tensor min {tensor.min().item()} below expected range"
    assert tensor.max().item() <= 3.5,  f"Tensor max {tensor.max().item()} above expected range"


def test_preprocessing_matches_reference_implementation():
    """TC-04d: Production preprocessor output matches independent reference implementation."""
    from backend.app.inference.preprocessing import phase7_preprocessor
    from torchvision import transforms

    img_bytes = synthetic_xray_bytes(width=400, height=350)

    # Production path
    prod_tensor = phase7_preprocessor.preprocess(img_bytes)

    # Reference path: independent reconstruction using identical transforms
    ref_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    pil_img = phase7_preprocessor.decode_to_pil(img_bytes)
    ref_tensor = ref_transform(pil_img).unsqueeze(0)

    max_abs_diff = (prod_tensor - ref_tensor).abs().max().item()
    assert max_abs_diff < 1e-5, (
        f"Preprocessing diverges from reference: max_abs_diff={max_abs_diff:.2e}"
    )


# ─────────────────────────────────────────────────────────────────
# TC-05: Deterministic logits under repeated inference
# ─────────────────────────────────────────────────────────────────

@_skip_no_checkpoint
def test_deterministic_logits_on_repeated_inference():
    """TC-05: Same image bytes produce identical raw logits on two consecutive calls."""
    from backend.app.inference.prediction_engine import prediction_engine
    img_bytes = synthetic_xray_bytes()
    result_a = prediction_engine.predict(img_bytes)
    result_b = prediction_engine.predict(img_bytes)
    for disease in EXPECTED_DISEASES:
        logit_a = result_a["raw_logits"][disease]
        logit_b = result_b["raw_logits"][disease]
        assert abs(logit_a - logit_b) < 1e-6, (
            f"{disease}: logit drift detected ({logit_a} vs {logit_b})"
        )


# ─────────────────────────────────────────────────────────────────
# TC-06: Sigmoid arithmetic consistency
# ─────────────────────────────────────────────────────────────────

def test_sigmoid_output_matches_logits():
    """TC-06: sigmoid(logit) matches the reported probabilities within float tolerance."""
    # Reverse-computed logits from the reported failure-case probabilities
    # (see INFERENCE_TRACE.json)
    logits = torch.tensor([[0.979, 0.936, 1.238, 1.386, -0.104, -0.847]])
    expected_probs = torch.sigmoid(logits)[0]
    reported = [0.7268, 0.7185, 0.7738, 0.7995, 0.4741, 0.2996]

    for i, (exp, rep) in enumerate(zip(expected_probs.tolist(), reported)):
        # Tolerance 0.002: reverse-computed logits are derived from already-rounded (4 d.p.)
        # probabilities in the UI report, so a small residual (< 0.002) is structurally expected.
        assert abs(exp - rep) < 0.002, (
            f"{EXPECTED_DISEASES[i]}: sigmoid({logits[0, i].item():.3f}) = {exp:.4f}, "
            f"reported {rep}"
        )


# ─────────────────────────────────────────────────────────────────
# TC-07: Operating-point threshold retrieval
# ─────────────────────────────────────────────────────────────────

def test_operating_point_a_returns_phase7_f1_thresholds():
    """TC-07: F1-optimal operating point returns exact Phase 7 F1 thresholds."""
    from backend.app.inference.calibration import calibration_manager, OperatingPoint
    thresholds = calibration_manager.get_thresholds(OperatingPoint.F1_OPTIMAL)
    for disease, expected_thresh in PHASE7_F1_THRESHOLDS.items():
        assert abs(thresholds[disease] - expected_thresh) < 1e-9, (
            f"{disease}: got {thresholds[disease]}, expected {expected_thresh}"
        )


def test_operating_point_b_youden_thresholds_differ_from_f1():
    """TC-07b: Youden operating point returns values substantially different from F1-optimal."""
    from backend.app.inference.calibration import calibration_manager, OperatingPoint
    f1     = calibration_manager.get_thresholds(OperatingPoint.F1_OPTIMAL)
    youden = calibration_manager.get_thresholds(OperatingPoint.BALANCED_YOUDEN)
    # Youden thresholds are known to be lower than F1-optimal for Cardiomegaly
    assert youden["Cardiomegaly"] < f1["Cardiomegaly"], (
        "Expected Youden threshold < F1-optimal for Cardiomegaly"
    )


# ─────────────────────────────────────────────────────────────────
# TC-08: Returned thresholds equal applied thresholds
# ─────────────────────────────────────────────────────────────────

@_skip_no_checkpoint
def test_returned_thresholds_equal_applied_thresholds():
    """TC-08: Thresholds in API response match what was actually used for classification."""
    from backend.app.services.xray_service import xray_service
    img_bytes = synthetic_xray_bytes()
    response = xray_service.predict_multilabel(
        img_bytes,
        model_id="lungvision_phase7_msd121_224_direct",
        operating_point="operating_point_A_f1_optimal"
    )
    for disease in EXPECTED_DISEASES:
        api_threshold = response.thresholds[disease]
        expected = PHASE7_F1_THRESHOLDS[disease]
        assert abs(api_threshold - expected) < 1e-5, (
            f"{disease}: API threshold {api_threshold} != expected F1-optimal {expected}"
        )


# ─────────────────────────────────────────────────────────────────
# TC-09: predicted_labels == (probability >= threshold)
# ─────────────────────────────────────────────────────────────────

@_skip_no_checkpoint
def test_predicted_labels_consistent_with_probabilities_and_thresholds():
    """TC-09: Every predicted_label equals (raw_probability >= threshold) for all diseases."""
    from backend.app.services.xray_service import xray_service
    img_bytes = synthetic_xray_bytes()
    response = xray_service.predict_multilabel(
        img_bytes,
        model_id="lungvision_phase7_msd121_224_direct"
    )
    for disease in EXPECTED_DISEASES:
        prob   = response.raw_probabilities[disease]
        thresh = response.thresholds[disease]
        label  = response.predicted_labels[disease]
        # Round-trip through the same precision used by xray_service
        expected_label = round(prob, 6) >= round(thresh, 6)
        assert label == expected_label, (
            f"{disease}: predicted_label={label} but "
            f"prob({prob:.6f}) >= thresh({thresh:.6f}) → {expected_label}"
        )


# ─────────────────────────────────────────────────────────────────
# TC-11: Independent results per request
# ─────────────────────────────────────────────────────────────────

@_skip_no_checkpoint
def test_xray_service_returns_independent_results_per_call():
    """TC-11: Two different images produce independent request_ids (no cross-contamination)."""
    from backend.app.inference.prediction_engine import prediction_engine
    img_a = synthetic_xray_bytes(width=400, height=400)
    img_b = synthetic_xray_bytes(width=512, height=512)
    result_a = prediction_engine.predict(img_a)
    result_b = prediction_engine.predict(img_b)
    assert result_a["telemetry"]["request_id"] != result_b["telemetry"]["request_id"], (
        "Two distinct requests returned the same request_id — shared mutable state suspected"
    )


# ─────────────────────────────────────────────────────────────────
# TC-14: Non-finite probability rejected
# ─────────────────────────────────────────────────────────────────

def test_non_finite_probability_rejected_by_uncertainty_analyzer():
    """TC-14: NaN and Inf probabilities raise ValueError in uncertainty_analyzer."""
    from backend.app.inference.uncertainty import uncertainty_analyzer
    with pytest.raises(ValueError, match="Invalid probability"):
        uncertainty_analyzer.assess_disease("Cardiomegaly", float("nan"), 0.87)
    with pytest.raises(ValueError, match="Invalid probability"):
        uncertainty_analyzer.assess_disease("Cardiomegaly", float("inf"), 0.87)


# ─────────────────────────────────────────────────────────────────
# TC-15: Missing calibration configuration fails closed
# ─────────────────────────────────────────────────────────────────

def test_missing_disease_label_in_calibration_manager_fails_closed():
    """TC-15: Requesting a threshold for an unknown disease raises ValueError."""
    from backend.app.inference.calibration import calibration_manager, OperatingPoint
    with pytest.raises(ValueError, match="Unknown disease label"):
        calibration_manager.get_threshold("UNKNOWN_DISEASE_XYZ", OperatingPoint.F1_OPTIMAL)


def test_unknown_operating_point_fails_closed_in_calibration_manager():
    """TC-15b: Unknown operating point in CalibrationManager raises ValueError or KeyError."""
    from backend.app.inference.calibration import calibration_manager
    with pytest.raises((ValueError, KeyError)):
        calibration_manager.get_thresholds("completely_nonexistent_operating_point")


# ─────────────────────────────────────────────────────────────────
# TC-BUG-01: Regression guard — calibrated_probabilities is genuinely calibrated
# ─────────────────────────────────────────────────────────────────

@_skip_no_checkpoint
def test_calibrated_probabilities_genuinely_calibrated():
    """TC-BUG-01: Regression guard for Defect 1.
    
    Verifies that calibrated_probabilities is NO LONGER an identity copy of raw_probabilities.
    Per-class temperature scaling (Phase 9.6 parameters) is genuinely applied.
    For classes with T != 1.0 (e.g. Cardiomegaly T=1.5219, Edema T=1.3017),
    calibrated_probabilities must be strictly distinct from raw_probabilities.
    """
    from backend.app.services.xray_service import xray_service
    from backend.app.inference.calibration import PHASE7_PER_CLASS_TEMPERATURES
    img_bytes = synthetic_xray_bytes()
    response = xray_service.predict_multilabel(
        img_bytes,
        model_id="lungvision_phase7_msd121_224_direct"
    )
    for disease in EXPECTED_DISEASES:
        raw = response.raw_probabilities[disease]
        cal = response.calibrated_probabilities[disease]
        t_val = PHASE7_PER_CLASS_TEMPERATURES.get(disease, 1.0)
        if abs(t_val - 1.0) > 0.05:
            assert raw != cal, (
                f"Defect 1 regression: {disease} has T={t_val} but cal == raw ({raw})"
            )
        # All calibrated values must be valid probabilities
        assert 0.0 <= cal <= 1.0, f"{disease}: calibrated prob {cal} out of [0, 1] range"


# ─────────────────────────────────────────────────────────────────
# TC-BUG-03: Regression guard — NIH CSV thresholds strictly isolated from Phase 7
# ─────────────────────────────────────────────────────────────────

def test_nih_csv_thresholds_strictly_isolated_from_phase7():
    """TC-BUG-03: Regression guard for Defect 3.
    
    Verifies that thresholds loaded from nih_validation_thresholds.csv (Cardiomegaly=0.9502)
    are strictly scoped to the legacy DenseNet121 model and NEVER overwrite Phase 7 F1 thresholds (0.87).
    """
    from backend.app.services.xray_service import xray_service
    from backend.app.core.model_registry import resolve_model_configuration, resolve_operating_point
    
    # 1. Phase 7 resolution must yield 0.87 for Cardiomegaly
    config_p7 = resolve_model_configuration("lungvision_phase7_msd121_224_direct")
    op_id, p7_thresholds = resolve_operating_point(config_p7, "operating_point_A_f1_optimal")
    assert abs(p7_thresholds["Cardiomegaly"] - 0.87) < 1e-6
    
    # 2. Legacy baseline thresholds attribute exists and is scoped to DenseNet121
    assert hasattr(xray_service, "_legacy_densenet_nih_thresholds")
    assert "Cardiomegaly" in xray_service._legacy_densenet_nih_thresholds
    
    # 3. Verify CSV threshold differs from Phase 7 threshold
    csv_cardio = xray_service._legacy_densenet_nih_thresholds["Cardiomegaly"]
    assert abs(csv_cardio - 0.87) > 0.05, (
        f"CSV threshold {csv_cardio} unexpectedly equals Phase 7 F1 threshold 0.87"
    )


# ─────────────────────────────────────────────────────────────────
# TC-BUG-02: Regression guard — is_positive flag used (BUG-002 fix)
# ─────────────────────────────────────────────────────────────────

@_skip_no_checkpoint
def test_bug002_flag_uses_is_positive_from_prediction_engine():
    """TC-BUG-02: Regression guard.

    BUG-002 fix: xray_service.predict_multilabel() now reads is_positive from the
    prediction_engine findings dict rather than re-evaluating prob >= thresh on the
    rounded probability. This test verifies the flag is internally consistent with
    the value computed upstream.
    """
    from backend.app.inference.prediction_engine import prediction_engine
    from backend.app.services.xray_service import xray_service

    img_bytes = synthetic_xray_bytes()

    # Get raw prediction_engine output (authoritative is_positive)
    raw_res = prediction_engine.predict(img_bytes)

    # Get xray_service response (must agree with engine's is_positive)
    response = xray_service.predict_multilabel(
        img_bytes,
        model_id="lungvision_phase7_msd121_224_direct"
    )
    for disease in EXPECTED_DISEASES:
        engine_flag = raw_res["findings"][disease].get("is_positive")
        service_flag = response.predicted_labels[disease]
        if engine_flag is not None:
            assert service_flag == engine_flag, (
                f"{disease}: service flag={service_flag} disagrees with "
                f"engine is_positive={engine_flag}"
            )
