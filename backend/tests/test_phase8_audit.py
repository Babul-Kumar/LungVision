"""
LungVision AI — Phase 8 Independent Validation and Reliability Audit Test Suite.

Automated verification tests covering:
1. Frozen checkpoint cryptographic integrity & parameter count.
2. Split manifest integrity & zero-patient-leakage invariant.
3. Locked threshold preservation (Operating Point A).
4. MultiScaleDenseNet121 architecture & forward shape invariant.
5. Multi-Scale Grad-CAM activation and normalization integrity.
6. Uncertainty engine margin categorization & selective abstention.
7. Clinical image quality gate rejection and false-rejection behavior.
8. Model metadata and provenance tracing across prediction engine.
"""

import hashlib
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from backend.app.inference.calibration import CalibrationManager
from backend.app.inference.gradcam import GradCAMGenerator
from backend.app.inference.prediction_engine import PredictionEngine
from backend.app.inference.preprocessing import Phase7Preprocessor, build_phase7_transform
from backend.app.inference.quality_checker import ImageQualityChecker
from backend.app.inference.uncertainty import UncertaintyAnalyzer, ConfidenceLevel
from backend.app.models.multiscale_densenet import Phase7MultiScaleDenseNet121

EXPECTED_CHECKPOINT_SHA256 = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
EXPECTED_MANIFEST_SHA256 = "e2e47b5f022f1b3f1bc6839b856728b62e8d7239e447b8f2e93201edc143f1e9"
CHECKPOINT_PATH = Path("models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth")
MANIFEST_PATH = Path("research/phase7_recovery/lungvision_phase7/manifests/nih_phase7_split_manifest.csv")

EXPECTED_LABELS = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax"
]

LOCKED_THRESHOLDS = {
    "Cardiomegaly": 0.87,
    "Edema": 0.94,
    "Consolidation": 0.79,
    "Pneumonia": 0.55,
    "Atelectasis": 0.67,
    "Pneumothorax": 0.77
}


def test_frozen_checkpoint_integrity():
    """Verify that the primary Phase 8 model checkpoint exists and matches SHA-256."""
    assert CHECKPOINT_PATH.exists(), f"Checkpoint missing at {CHECKPOINT_PATH}"
    h = hashlib.sha256()
    with open(CHECKPOINT_PATH, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    actual_hash = h.hexdigest()
    assert actual_hash == EXPECTED_CHECKPOINT_SHA256, f"Checkpoint SHA-256 mismatch: {actual_hash}"


def test_model_architecture_and_tensors():
    """Verify model architecture parameter count (8,071,942) and all 749 tensors are finite."""
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    assert len(state_dict) == 749, f"Expected 749 tensors, got {len(state_dict)}"

    for k, v in state_dict.items():
        assert torch.isfinite(v).all(), f"Non-finite weight detected in {k}"

    model = Phase7MultiScaleDenseNet121()
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    assert len(missing) == 0, f"Missing keys: {missing}"
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert param_count == 8071942, f"Expected 8071942 parameters, got {param_count}"


def test_manifest_integrity_and_patient_separation():
    """Verify split counts (73023 train, 13501 val, 25596 test) and zero patient leakage."""
    assert MANIFEST_PATH.exists(), f"Manifest missing at {MANIFEST_PATH}"
    h = hashlib.sha256()
    with open(MANIFEST_PATH, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    assert h.hexdigest() == EXPECTED_MANIFEST_SHA256

    df = pd.read_csv(MANIFEST_PATH)
    assert len(df) == 112120
    assert df["patient_id"].nunique() == 30805

    train_pts = set(df[df["split"] == "train"]["patient_id"])
    val_pts = set(df[df["split"] == "validation"]["patient_id"])
    test_pts = set(df[df["split"] == "test"]["patient_id"])

    assert len(df[df["split"] == "train"]) == 73023
    assert len(df[df["split"] == "validation"]) == 13501
    assert len(df[df["split"] == "test"]) == 25596

    assert len(train_pts.intersection(val_pts)) == 0, "Patient leakage: Train & Val"
    assert len(train_pts.intersection(test_pts)) == 0, "Patient leakage: Train & Test"
    assert len(val_pts.intersection(test_pts)) == 0, "Patient leakage: Val & Test"


def test_locked_threshold_preservation():
    """Verify that calibration engine preserves exact locked thresholds."""
    cal = CalibrationManager()
    for disease, expected_th in LOCKED_THRESHOLDS.items():
        assert cal.get_threshold(disease) == expected_th


def test_multiscale_gradcam_execution():
    """Verify GradCAMGenerator generates valid 56x56 upsampled non-empty heatmaps."""
    model = Phase7MultiScaleDenseNet121()
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    cam = GradCAMGenerator(target_layer_name="fuse")
    
    # Use real sample image if available or realistic normalized tensor
    sample_path = Path("test/Cardiomegaly.jpg")
    if sample_path.exists():
        pil_img = Image.open(sample_path).convert("RGB")
    else:
        pil_img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    
    t = build_phase7_transform(224, "direct")
    tensor_x = t(pil_img).unsqueeze(0)

    for target_class in range(6):
        res = cam.generate(model=model, input_tensor=tensor_x, target_idx=target_class, original_image=pil_img)
        heatmap = res["heatmap_normalized"]
        assert heatmap.shape == (pil_img.height, pil_img.width)
        assert np.min(heatmap) >= 0.0
        assert np.max(heatmap) <= 1.0001
        assert np.std(heatmap) > 1e-4
        assert res["overlay_base64"] is not None


def test_uncertainty_abstention_engine():
    """Verify uncertainty level computation and margin calculation."""
    analyzer = UncertaintyAnalyzer()
    res = analyzer.assess_disease(disease="Cardiomegaly", prob=0.88, threshold=0.87)
    assert res.margin == pytest.approx(0.01, abs=1e-4)
    assert res.confidence_level == ConfidenceLevel.BORDERLINE

    res_confident = analyzer.assess_disease(disease="Cardiomegaly", prob=0.20, threshold=0.87)
    assert res_confident.margin == pytest.approx(0.67, abs=1e-4)
    assert res_confident.confidence_level == ConfidenceLevel.HIGH


def test_quality_gate_behavior():
    """Verify quality checker rejects corrupted inputs and accepts valid images."""
    checker = ImageQualityChecker()
    corrupt = checker.evaluate(b"corrupted_invalid_header_bytes")
    assert corrupt.can_proceed is False

    valid_buf = io.BytesIO()
    arr = np.random.randint(50, 200, size=(300, 300, 3), dtype=np.uint8)
    Image.fromarray(arr).save(valid_buf, format="PNG")
    valid_res = checker.evaluate(valid_buf.getvalue())
    assert valid_res.can_proceed is True


def test_prediction_engine_end_to_end():
    """Verify PredictionEngine runs forward inference and returns complete metadata."""
    engine = PredictionEngine()
    valid_buf = io.BytesIO()
    arr = np.random.randint(50, 200, size=(256, 256, 3), dtype=np.uint8)
    Image.fromarray(arr).save(valid_buf, format="PNG")
    raw_bytes = valid_buf.getvalue()

    result = engine.predict(raw_bytes)
    assert result["status"] == "COMPLETED"
    assert result["model_metadata"]["checkpoint_sha256"] == EXPECTED_CHECKPOINT_SHA256
    assert result["model_metadata"]["architecture"] == "MultiScaleDenseNet121"
    assert len(result["findings"]) == 6
    assert result["quality_report"]["can_proceed"] is True
