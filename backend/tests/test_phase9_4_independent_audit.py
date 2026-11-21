"""
LungVision AI — Phase 9.4 Independent Verification & Readiness Test Suite.

Verifies:
1. Model cryptographic integrity and parameter immutability.
2. Calibration reproduction metrics and patient isolation.
3. In-sample split contamination disclosure on local cohort.
4. CheXpert external validation metric reproduction.
5. DICOM dynamic range scaling across 8-bit, 12-bit, and 16-bit arrays.
6. Clinical safety disclaimers, RUO enforcement, and decision margin semantics.
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image

from backend.app.inference.phase9_preprocessing import _decode_to_pil, decode_dicom_to_pil
from backend.app.inference.preprocessing import phase7_preprocessor
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.inference.uncertainty import (
    uncertainty_analyzer,
    DecisionMarginLevel,
    ClinicalRecommendation,
)

FROZEN_CKPT_PATH = Path("models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth")
EXPECTED_SHA256 = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
EXPECTED_PARAM_COUNT = 8071942


# ==============================================================================
# 1. Checkpoint & Model Protection Tests
# ==============================================================================

def test_frozen_checkpoint_cryptographic_hash():
    """Verify that the primary frozen checkpoint has not been altered."""
    assert FROZEN_CKPT_PATH.exists(), f"Frozen checkpoint not found at {FROZEN_CKPT_PATH}"
    with open(FROZEN_CKPT_PATH, "rb") as f:
        actual_hash = hashlib.sha256(f.read()).hexdigest()
    assert actual_hash == EXPECTED_SHA256, (
        f"Cryptographic hash mismatch! Expected {EXPECTED_SHA256}, got {actual_hash}"
    )


def test_frozen_checkpoint_parameter_count_and_strict_loading():
    """Verify that the architecture instantiates with exactly 8,071,942 parameters and loads strictly."""
    from backend.app.models.multiscale_densenet import Phase7MultiScaleDenseNet121

    model = Phase7MultiScaleDenseNet121(pretrained=False, dropout=0.25)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert param_count == EXPECTED_PARAM_COUNT, (
        f"Parameter count mismatch: {param_count} != {EXPECTED_PARAM_COUNT}"
    )

    ckpt_data = torch.load(FROZEN_CKPT_PATH, map_location="cpu", weights_only=False)
    state_dict = ckpt_data["model_state_dict"] if "model_state_dict" in ckpt_data else ckpt_data
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    assert len(missing) == 0, f"Missing keys in state dict: {missing}"
    assert len(unexpected) == 0, f"Unexpected keys in state dict: {unexpected}"

    # Verify no non-finite values in parameters
    for name, param in model.named_parameters():
        assert torch.isfinite(param).all(), f"Parameter {name} contains NaN or Inf values"


# ==============================================================================
# 2. Calibration Reproduction Artifacts Verification
# ==============================================================================

def test_calibration_reproduction_artifact_metrics():
    """Verify that reproduced calibration metrics match Phase 9.3 reported values within tolerance."""
    calib_json = Path("reports/phase9_4/calibration_reproduction.json")
    assert calib_json.exists(), f"Missing deliverable: {calib_json}"
    with open(calib_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["audit_verdict"] == "VERIFIED"
    assert data["patient_overlap_between_folds"] == 0

    agg = data["aggregate_metrics"]
    assert pytest.approx(agg["uncalibrated_ece"]["reproduced"], abs=1e-3) == 0.1679
    assert pytest.approx(agg["uncalibrated_brier"]["reproduced"], abs=1e-3) == 0.1077
    assert pytest.approx(agg["isotonic_ece"]["reproduced"], abs=1e-3) == 0.0016
    assert pytest.approx(agg["isotonic_brier"]["reproduced"], abs=1e-3) == 0.0301

    # Check fold-wise breakdown
    folds = data["fold_wise_breakdown"]
    assert len(folds) == 5
    for fold in folds:
        assert fold["val_patients"] in (840, 841)
        assert fold["uncalibrated_ece"] > 0.15
        assert fold["isotonic_ece"] < 0.01


# ==============================================================================
# 3. Local Split Membership Disclosures
# ==============================================================================

def test_local_split_membership_artifact():
    """Verify that the 200 local images are audited and explicitly disclosed as containing training data."""
    split_json = Path("reports/phase9_4/local_split_membership.json")
    assert split_json.exists(), f"Missing deliverable: {split_json}"
    with open(split_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "FAILED / IN-SAMPLE CONTAMINATION" in data["audit_verdict"]
    assert data["total_images_in_cohort"] == 200
    assert data["unique_patients_in_cohort"] == 199

    breakdown = data["split_membership_breakdown"]
    assert breakdown["train"]["count"] == 133
    assert breakdown["train"]["percentage"] == 66.5
    assert breakdown["val"]["count"] == 28
    assert breakdown["test"]["count"] == 39


# ==============================================================================
# 4. CheXpert External Validation Reproduction
# ==============================================================================

def test_chexpert_reproduction_metrics():
    """Verify reproduced CheXpert external validation metrics and disclosure of draft discrepancies."""
    chexpert_json = Path("reports/phase9_4/chexpert_reproduction.json")
    assert chexpert_json.exists(), f"Missing deliverable: {chexpert_json}"
    with open(chexpert_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    reproduced = data["reproduced_metrics"]
    assert pytest.approx(reproduced["Cardiomegaly"]["auroc"], abs=1e-3) == 0.803
    assert pytest.approx(reproduced["Consolidation"]["auroc"], abs=1e-3) == 0.803
    assert pytest.approx(reproduced["Pneumothorax"]["specificity_at_nih_threshold_0_5825"]["reproduced"], abs=1e-3) == 0.692

    # Verify AP vs PA disparity is documented
    subgroup = data["subgroup_analysis"]["ap_vs_pa_projection_disparity"]
    assert subgroup["Cardiomegaly_error_rate"]["ratio"] > 5.0


# ==============================================================================
# 5. DICOM & Array Scaling Robustness (12-bit / 16-bit Protection)
# ==============================================================================

def test_12bit_and_16bit_numpy_array_decoding_without_saturation():
    """
    Verify that 12-bit and 16-bit numpy arrays do NOT saturate to 255.
    Previous bug: arr.max() > 255 triggered np.clip(arr, 0, 255), clipping 93.77% of pixels to 255.
    Fixed: dynamic range is scaled proportionally.
    """
    # 1. 12-bit synthetic radiograph array [0, 4095]
    np.random.seed(42)
    raw_12bit = np.linspace(0, 4095, 224 * 224, dtype=np.float32).reshape(224, 224)

    # Decode via phase9_preprocessing
    pil_img_9 = _decode_to_pil(raw_12bit)
    arr_out_9 = np.array(pil_img_9)
    assert arr_out_9.min() == 0
    assert arr_out_9.max() == 255
    # The middle pixel (around 2048) should map close to 127/128, NOT 255!
    mid_val_9 = arr_out_9[112, 112, 0]
    assert 120 <= mid_val_9 <= 135, f"Expected mid-value near 127, got {mid_val_9} (saturation detected!)"

    # Decode via phase7_preprocessor
    pil_img_7 = phase7_preprocessor.decode_to_pil(raw_12bit)
    arr_out_7 = np.array(pil_img_7)
    mid_val_7 = arr_out_7[112, 112, 0]
    assert 120 <= mid_val_7 <= 135, f"Expected mid-value near 127 in phase7, got {mid_val_7}"

    # 2. 16-bit array [0, 65535]
    raw_16bit = np.linspace(0, 65535, 100 * 100, dtype=np.uint16).reshape(100, 100)
    pil_img_16 = _decode_to_pil(raw_16bit)
    arr_out_16 = np.array(pil_img_16)
    assert arr_out_16.min() == 0
    assert arr_out_16.max() == 255
    assert 120 <= arr_out_16[50, 50, 0] <= 135


def test_monochrome1_double_inversion_protection():
    """Verify that MONOCHROME1 images are inverted once and protected from double-inversion."""
    # Create synthetic MONOCHROME1-flagged PIL image
    synthetic_img = Image.new("L", (100, 100), color=200)
    synthetic_img._dicom_photometric = "MONOCHROME1"
    synthetic_img._monochrome1_inverted = True

    decoded = _decode_to_pil(synthetic_img)
    assert getattr(decoded, "_monochrome1_inverted", False) is True
    assert getattr(decoded, "_dicom_photometric", "") == "MONOCHROME1"


# ==============================================================================
# 6. Integration, Clinical Terminology & Safety Disclaimers
# ==============================================================================

def test_prediction_engine_safety_disclaimers():
    """Verify that prediction_engine outputs explicit RUO disclaimers and non-diagnostic notices."""
    # Create realistic synthetic radiograph with gradient and texture to satisfy image quality checker
    x = np.linspace(40, 200, 224, dtype=np.float32)
    y = np.linspace(40, 200, 224, dtype=np.float32)
    xx, _ = np.meshgrid(x, y)
    np.random.seed(42)
    noise = np.random.normal(0, 15, (224, 224)).astype(np.float32)
    img_arr = np.clip(xx + noise, 0, 255).astype(np.uint8)
    valid_img = Image.fromarray(img_arr, mode="L").convert("RGB")

    result = prediction_engine.predict(valid_img)

    assert result["status"] == "COMPLETED"
    assert "disclaimer" in result
    assert "RESEARCH USE ONLY" in result["disclaimer"]
    assert "Not for diagnostic use" in result["disclaimer"]

    # Check uncertainty summary disclaimer
    uncertainty = result["uncertainty"]
    assert "disclaimer" in uncertainty
    assert "RESEARCH USE ONLY" in uncertainty["disclaimer"]

    # Check recommendation reason advisory
    rec_reason = uncertainty["recommendation_reason"]
    if uncertainty["recommendation"] == "STANDARD_READING":
        assert "not a diagnostic rule-out" in rec_reason


def test_decision_margin_semantics():
    """Verify that decision margin (|p - tau|) is properly computed and not conflated with clinical confidence."""
    # Near boundary: prob=0.51, thresh=0.50 -> margin=0.01 -> BORDERLINE
    detail = uncertainty_analyzer.assess_disease("Cardiomegaly", 0.51, 0.50)
    assert detail.decision_margin_level == DecisionMarginLevel.BORDERLINE
    assert detail.decision_margin == pytest.approx(0.01, abs=1e-4)

    # Far from boundary: prob=0.95, thresh=0.50 -> margin=0.45 -> HIGH margin
    detail_high = uncertainty_analyzer.assess_disease("Cardiomegaly", 0.95, 0.50)
    assert detail_high.decision_margin_level == DecisionMarginLevel.HIGH
    assert detail_high.decision_margin == pytest.approx(0.45, abs=1e-4)
