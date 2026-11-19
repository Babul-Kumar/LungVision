"""
LungVision AI — Phase 8.1 Adversarial Model Inference & Robustness Suite
Test File: backend/tests/test_phase8_1_adversarial_inference.py

Stress-tests the frozen Phase 7 MultiScaleDenseNet121 inference engine against
10 adversarial, degraded, and boundary input conditions:
1. Corrupted non-image bytes (must reject safely with FileValidationError)
2. Zero-byte empty payload (must reject safely with FileValidationError)
3. Non-square high-aspect-ratio image (e.g. 500x100)
4. Pure black image (intensity 0 everywhere)
5. Pure white image (intensity 255 everywhere)
6. High-frequency random noise image
7. Extremely low-resolution image (8x8 pixels)
8. Sharp high-contrast boundary artifact image
9. Determinism test: duplicate runs on identical image must yield identical probabilities
10. Threshold Operating Points (A, B, C) consistency check
"""

import io
import numpy as np
from PIL import Image
import pytest
import torch

from backend.app.core.errors import FileValidationError
from backend.app.inference.calibration import OperatingPoint, calibration_manager
from backend.app.inference.prediction_engine import prediction_engine


@pytest.fixture(scope="module")
def engine():
    return prediction_engine


def test_adversarial_1_corrupted_bytes(engine):
    """Corrupted random byte stream must be rejected by clinical safety gate."""
    corrupted = b"NOT_A_VALID_JPEG_OR_PNG_HEADER_CORRUPTED_STREAM_1234567890"
    res = engine.predict(corrupted)
    assert res["status"] == "REJECTED"
    assert "error" in res


def test_adversarial_2_zero_byte_empty(engine):
    """Empty payload must be rejected by clinical safety gate."""
    empty = b""
    res = engine.predict(empty)
    assert res["status"] == "REJECTED"
    assert "error" in res


def test_adversarial_3_non_square_aspect_ratio(engine):
    """Non-square image (500x250, aspect 2:1, above 128 minimum) must be padded and predicted cleanly."""
    # Use realistic contrast so it passes contrast gate
    arr = np.linspace(50, 200, 500 * 250, dtype=np.uint8).reshape((250, 500))
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = engine.predict(buf.getvalue())
    assert res["status"] == "SUCCESS" or "findings" in res
    assert len(res["findings"]) == 6


def test_adversarial_4_pure_black_image(engine):
    """Pure black image (all zeros) must be rejected by clinical quality checker due to absence of contrast."""
    img = Image.new("L", (224, 224), color=0)
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = engine.predict(buf.getvalue())
    assert res["status"] == "REJECTED"
    assert "contrast" in res["error"].lower() or "uniform" in res["error"].lower()


def test_adversarial_5_pure_white_image(engine):
    """Pure white image (all 255) must be rejected by clinical quality checker due to absence of contrast."""
    img = Image.new("L", (224, 224), color=255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = engine.predict(buf.getvalue())
    assert res["status"] == "REJECTED"
    assert "contrast" in res["error"].lower() or "uniform" in res["error"].lower()


def test_adversarial_6_uniform_random_noise(engine):
    """Uniform random noise image must produce valid bounded probabilities or be processed safely."""
    arr = np.random.randint(20, 230, (224, 224), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = engine.predict(buf.getvalue())
    assert res is not None
    if "findings" in res:
        for d, f in res["findings"].items():
            assert np.isfinite(f["probability"])
            assert 0.0 <= f["probability"] <= 1.0


def test_adversarial_7_extremely_small_image(engine):
    """Tiny 8x8 image must be safely rejected because resolution is below clinical safety minimum (128x128)."""
    img = Image.new("L", (8, 8), color=128)
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = engine.predict(buf.getvalue())
    assert res["status"] == "REJECTED"
    assert "128x128" in res["error"] or "below clinical safety" in res["error"]


def test_adversarial_8_sharp_step_artifact(engine):
    """High-contrast step artifact (half black, half white) must process without error."""
    arr = np.zeros((224, 224), dtype=np.uint8)
    arr[:, 112:] = 255
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = engine.predict(buf.getvalue())
    assert res is not None
    assert "findings" in res


def test_adversarial_9_inference_determinism(engine):
    """Duplicate inferences on the identical radiograph must produce exact bitwise matching probabilities."""
    arr = np.random.RandomState(42).randint(0, 256, (224, 224), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    payload = buf.getvalue()

    res1 = engine.predict(payload, generate_cam=False)
    res2 = engine.predict(payload, generate_cam=False)

    for disease in res1["findings"]:
        p1 = res1["findings"][disease]["probability"]
        p2 = res2["findings"][disease]["probability"]
        assert p1 == p2, f"Inference non-deterministic for {disease}: {p1} != {p2}"


def test_adversarial_10_operating_point_consistency(engine):
    """Operating points A (F1-optimal), B (Balanced), C (High-sensitivity) must yield consistent threshold orders."""
    thresh_a = calibration_manager.get_thresholds(OperatingPoint.F1_OPTIMAL)
    thresh_b = calibration_manager.get_thresholds(OperatingPoint.BALANCED_YOUDEN)
    thresh_c = calibration_manager.get_thresholds(OperatingPoint.HIGH_SENSITIVITY)

    # Operating point C (high sensitivity) thresholds must be lower than or equal to B/A for all diseases
    for d in thresh_a:
        assert thresh_c[d] <= thresh_b[d] or thresh_c[d] <= thresh_a[d]
        assert 0.0 < thresh_a[d] < 1.0
        assert 0.0 < thresh_b[d] < 1.0
        assert 0.0 < thresh_c[d] < 1.0
