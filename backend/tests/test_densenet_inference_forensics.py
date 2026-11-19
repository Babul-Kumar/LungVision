"""
DenseNet121 Inference Execution Forensic Verification Test Suite.

Proves through runtime instrumentation, PyTorch forward hooks, and adversarial testing:
1. Real neural network inference is executed on every single request.
2. Checkpoint weights, parameter count, and SHA-256 integrity match frozen Phase 7 specs.
3. No static caching, mock stubbing, or hardcoded fallbacks bypass model execution.
4. Input tensors and output logits are finite, non-trivial, and dynamically responsive.
5. Quality gate rejections do not execute inference or return synthetic predictions.
6. Sub-stage microsecond telemetry accurately records real computational latency.
"""

import io
import time
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch

from backend.app.config import BASE_DIR
from backend.app.inference.prediction_engine import (
    EXPECTED_PHASE7_SHA256,
    prediction_engine
)
from backend.app.models.multiscale_densenet import DISEASE_LABELS
from backend.app.services.xray_service import xray_service


# Reference test assets
TEST_IMAGE_CARDIOMEGALY = BASE_DIR / "test" / "Cardiomegaly.jpg"
TEST_IMAGE_EDEMA = BASE_DIR / "test" / "Edema.jpg"
TEST_IMAGE_PNEUMONIA = BASE_DIR / "test" / "pneumonia.png"
TEST_IMAGE_FRONT = BASE_DIR / "test" / "3d testing" / "front.jpg"


@pytest.fixture(scope="module")
def verified_test_images():
    """Provides loaded bytes for two distinct authentic clinical radiographs."""
    assert TEST_IMAGE_CARDIOMEGALY.exists(), f"Missing {TEST_IMAGE_CARDIOMEGALY}"
    assert TEST_IMAGE_EDEMA.exists(), f"Missing {TEST_IMAGE_EDEMA}"
    
    with open(TEST_IMAGE_CARDIOMEGALY, "rb") as f:
        bytes_cardio = f.read()
    with open(TEST_IMAGE_EDEMA, "rb") as f:
        bytes_edema = f.read()
        
    return bytes_cardio, bytes_edema


def test_checkpoint_hash_and_parameter_integrity():
    """Verify the loaded Phase 7 checkpoint strictly matches expected SHA-256 and parameter count."""
    assert prediction_engine.checkpoint_sha256 == EXPECTED_PHASE7_SHA256, (
        f"Checkpoint SHA-256 mismatch! Got {prediction_engine.checkpoint_sha256}, "
        f"expected {EXPECTED_PHASE7_SHA256}"
    )
    assert prediction_engine.model is not None
    assert prediction_engine.is_healthy is True

    # Parameter count verification
    total_params = sum(p.numel() for p in prediction_engine.model.parameters())
    assert total_params == 8071942, f"Expected exactly 8,071,942 parameters, got {total_params}"

    # Verify all parameters are finite (no NaN or Inf)
    for name, param in prediction_engine.model.named_parameters():
        assert torch.isfinite(param).all(), f"Non-finite weights found in {name}"


def test_real_pytorch_forward_pass_executed_via_hook(verified_test_images):
    """
    Attach a PyTorch forward hook directly into the neural network backbone to
    prove that every predict() call executes the actual forward graph.
    """
    bytes_cardio, _ = verified_test_images
    hook_calls = []

    def forward_spy_hook(module, input, output):
        hook_calls.append({
            "input_shape": list(input[0].shape),
            "input_min": float(input[0].min()),
            "input_max": float(input[0].max()),
            "output_shape": list(output.shape),
            "output_values": output.detach().cpu().numpy().tolist()[0]
        })

    # Register hook on the root MultiScaleDenseNet121 model
    hook_handle = prediction_engine.model.register_forward_hook(forward_spy_hook)

    try:
        initial_hook_count = len(hook_calls)
        res = prediction_engine.predict(bytes_cardio)

        # Assert exactly one forward pass was triggered
        assert len(hook_calls) == initial_hook_count + 1, "Forward hook was not called during predict()!"

        spy_data = hook_calls[-1]
        # Verify input tensor shape is exactly [1, 3, 224, 224]
        assert spy_data["input_shape"] == [1, 3, 224, 224], f"Unexpected input shape: {spy_data['input_shape']}"
        # Verify finite normalized tensor
        assert np.isfinite(spy_data["input_min"]) and np.isfinite(spy_data["input_max"])
        # Verify output logit shape is exactly [1, 6]
        assert spy_data["output_shape"] == [1, 6], f"Unexpected output shape: {spy_data['output_shape']}"

        # Verify logits match output probabilities via sigmoid
        expected_probs = 1.0 / (1.0 + np.exp(-np.array(spy_data["output_values"])))
        for idx, disease in enumerate(DISEASE_LABELS):
            pred_prob = res["findings"][disease]["probability"]
            assert abs(pred_prob - expected_probs[idx]) < 1e-3, (
                f"Probability mismatch for {disease}: {pred_prob} vs {expected_probs[idx]}"
            )

    finally:
        hook_handle.remove()


def test_distinct_images_produce_distinct_predictions_no_cache(verified_test_images):
    """
    Verify that two distinct clinical radiographs yield completely different
    predictions, confirming zero static caching or hardcoded outputs.
    """
    bytes_cardio, bytes_edema = verified_test_images

    res1 = prediction_engine.predict(bytes_cardio)
    res2 = prediction_engine.predict(bytes_edema)

    probs1 = [res1["findings"][d]["probability"] for d in DISEASE_LABELS]
    probs2 = [res2["findings"][d]["probability"] for d in DISEASE_LABELS]

    # Probabilities must differ significantly
    max_diff = max(abs(p1 - p2) for p1, p2 in zip(probs1, probs2))
    assert max_diff > 0.05, f"Predictions are identical or nearly identical between two distinct images! max_diff={max_diff}"

    # Telemetry request IDs must be distinct
    assert res1["telemetry"]["request_id"] != res2["telemetry"]["request_id"]
    # Inference counter must increment
    assert res2["telemetry"]["inference_counter"] > res1["telemetry"]["inference_counter"]


def test_consecutive_identical_requests_reexecute_fresh_inference(verified_test_images):
    """
    Verify that sending the identical image twice still triggers fresh execution
    and produces distinct request_ids and fresh timestamps.
    """
    bytes_cardio, _ = verified_test_images

    hook_calls = []
    def spy(module, input, output):
        hook_calls.append(time.perf_counter())

    hook_handle = prediction_engine.model.register_forward_hook(spy)

    try:
        res1 = prediction_engine.predict(bytes_cardio)
        res2 = prediction_engine.predict(bytes_cardio)

        assert len(hook_calls) == 2, "Second identical request was cached instead of executing forward pass!"
        assert res1["telemetry"]["request_id"] != res2["telemetry"]["request_id"]
        assert res1["telemetry"]["cache_status"] == "NONE (FRESH_EXECUTION)"
        assert res2["telemetry"]["cache_status"] == "NONE (FRESH_EXECUTION)"
    finally:
        hook_handle.remove()


def test_sub_stage_telemetry_populated_and_positive(verified_test_images):
    """
    Verify that the sub-stage microsecond telemetry contains non-zero,
    physically plausible durations for decoding, validation, preprocessing,
    forward pass, and calibration.
    """
    bytes_cardio, _ = verified_test_images
    res = prediction_engine.predict(bytes_cardio)

    telem = res["telemetry"]
    assert telem["decoding_ms"] >= 0.0
    assert telem["validation_ms"] > 0.0
    assert telem["preprocessing_ms"] > 0.0
    assert telem["forward_pass_ms"] > 0.0
    assert telem["calibration_ms"] > 0.0
    assert telem["total_inference_ms"] > 0.0

    # Ensure forward pass is within realistic physical bounds (e.g. 5ms to 500ms on CPU)
    assert 2.0 <= telem["forward_pass_ms"] <= 1000.0, f"Unrealistic forward pass latency: {telem['forward_pass_ms']} ms"
    assert telem["prediction_source"] == "REAL_PYTORCH_FORWARD_PASS"
    assert telem["checkpoint_sha256"] == EXPECTED_PHASE7_SHA256


def test_rejection_safety_gate_does_not_execute_model_or_fake_predictions():
    """
    Verify that non-image or invalid inputs are rejected by safety gates
    and do NOT execute model forward pass or return fake positive predictions.
    """
    hook_calls = []
    def spy(module, input, output):
        hook_calls.append(True)

    hook_handle = prediction_engine.model.register_forward_hook(spy)

    try:
        # 1. Blank uniform image (rejected by quality checker)
        blank_img = Image.new("RGB", (256, 256), color=(0, 0, 0))
        buf = io.BytesIO()
        blank_img.save(buf, format="PNG")
        res_blank = prediction_engine.predict(buf.getvalue())

        assert res_blank["status"] == "REJECTED"
        assert "Contrast" in res_blank["error"] or "uniform" in res_blank["error"].lower()
        assert len(hook_calls) == 0, "Forward pass executed on rejected blank image!"
        assert res_blank["telemetry"]["prediction_source"] == "QUALITY_GATE_REJECTION"

        # 2. Corrupted bytes
        corrupted_bytes = b"NOT_A_VALID_IMAGE_BITSTREAM"
        res_corrupt = prediction_engine.predict(corrupted_bytes)
        assert res_corrupt["status"] == "REJECTED"
        assert len(hook_calls) == 0, "Forward pass executed on corrupted bitstream!"

    finally:
        hook_handle.remove()


def test_xray_service_predict_multilabel_integration(verified_test_images):
    """
    Verify that xray_service.predict_multilabel routes correctly to prediction_engine
    and returns a complete XRayMultiLabelResponse with telemetry and provenance.
    """
    bytes_cardio, _ = verified_test_images

    response = xray_service.predict_multilabel(
        image_bytes=bytes_cardio,
        model_id="lungvision_phase7_msd121_224_direct"
    )

    assert response.model.id == "lungvision_phase7_msd121_224_direct"
    assert response.model.checkpoint_sha256 == EXPECTED_PHASE7_SHA256
    assert response.telemetry is not None
    assert response.telemetry["prediction_source"] == "REAL_PYTORCH_FORWARD_PASS"
    assert response.telemetry["forward_pass_ms"] > 0.0
    assert response.inference_time_ms > 0.0

    # Ensure all 6 pathologies have probabilities and valid thresholds
    for disease in DISEASE_LABELS:
        assert disease in response.predictions
        pred = response.predictions[disease]
        assert 0.0 <= pred.probability <= 1.0
        assert pred.threshold > 0.0
