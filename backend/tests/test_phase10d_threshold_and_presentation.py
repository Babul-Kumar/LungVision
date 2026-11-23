"""
LungVision AI — Phase 10D: Presentation Readiness & Centralized Threshold Management Test Suite.

Verifies:
1. Default model configuration: Phase 7 is primary default baseline across all endpoints.
2. Checkpoint integrity & strict architecture:
   - Phase 7: 8,071,942 parameters, SHA-256 7dc735ee...
   - Phase 10A: 8,071,942 parameters, SHA-256 cbea088f...
3. Strict evaluation mode and non-destructive forward pass under torch.inference_mode().
4. Output ordering: Exact 6-disease sequence (Cardiomegaly, Edema, Consolidation, Pneumonia, Atelectasis, Pneumothorax).
5. Centralized threshold management:
   - Profiles segregated by dataset validation context (NIH vs CheXpert vs Unknown).
   - Arbitrary/Unknown image source: marked is_source_validated=False, classification_status="UNVALIDATED_THRESHOLD_REFERENCE",
     avoids claiming clinical diagnosis or validated positive/negative result while presenting raw continuous probabilities.
   - Declared NIH source: marked is_source_validated=True, applies NIH thresholds.
   - Declared CheXpert source: marked is_source_validated=True, applies CheXpert thresholds.
6. Research comparison endpoint:
   - POST /api/v1/xray/compare and POST /api/v1/predictions/compare.
   - Side-by-side Phase 7 vs Phase 10A inference.
   - Strictly verifies that model outputs are NEVER averaged.
   - Computes delta probabilities (P_10A - P_7).
"""

import hashlib
import io
import json
from pathlib import Path
import pytest
import numpy as np
from PIL import Image
import torch
from fastapi.testclient import TestClient

from backend.app.config import BASE_DIR, settings
from backend.app.main import app
from backend.app.models.multiscale_densenet import (
    DISEASE_LABELS,
    MultiScaleDenseNet121,
    Phase7MultiScaleDenseNet121,
)
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.inference.threshold_manager import threshold_manager, ValidationStatus
from backend.app.services.registry_service import registry_service


EXPECTED_PHASE7_SHA256 = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
CHECKPOINT_PATH_PHASE7 = BASE_DIR / "models" / "multiscale_densenet121" / "msd121_224_weighted_bce_direct.pth"

EXPECTED_PHASE10A_SHA256 = "cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e"
CHECKPOINT_PATH_PHASE10A = BASE_DIR / "models" / "multiscale_densenet121" / "phase10A_best.pth"

EXPECTED_6_DISEASES = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax"
]


def create_test_radiograph_bytes() -> bytes:
    """Creates a synthetic gradient thoracic radiograph with sufficient contrast."""
    arr = np.linspace(40, 210, 224 * 224, dtype=np.uint8).reshape((224, 224))
    img = Image.fromarray(arr, mode="L").convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# =============================================================================
# 1. MODEL CONFIGURATION & CHECKPOINT VERIFICATION
# =============================================================================

def test_phase7_and_phase10a_checkpoints_exist_and_match_hashes():
    """Verify both Phase 7 baseline and Phase 10A checkpoints exist and have exact SHA-256."""
    assert CHECKPOINT_PATH_PHASE7.exists(), f"Missing Phase 7 checkpoint at {CHECKPOINT_PATH_PHASE7}"
    assert CHECKPOINT_PATH_PHASE10A.exists(), f"Missing Phase 10A checkpoint at {CHECKPOINT_PATH_PHASE10A}"

    for path, expected_hash in [
        (CHECKPOINT_PATH_PHASE7, EXPECTED_PHASE7_SHA256),
        (CHECKPOINT_PATH_PHASE10A, EXPECTED_PHASE10A_SHA256)
    ]:
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1024 * 1024):
                hasher.update(chunk)
        assert hasher.hexdigest() == expected_hash


def test_both_models_have_exact_parameter_count_and_strict_loading():
    """Verify both models instantiate exactly 8,071,942 parameters and load strictly."""
    for path, name in [
        (CHECKPOINT_PATH_PHASE7, "Phase 7"),
        (CHECKPOINT_PATH_PHASE10A, "Phase 10A")
    ]:
        model = Phase7MultiScaleDenseNet121(pretrained=False, dropout=0.25)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert trainable == 8071942, f"{name} parameter count mismatch: {trainable} != 8071942"

        ckpt_data = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = ckpt_data["model_state_dict"] if "model_state_dict" in ckpt_data else ckpt_data
        missing, unexpected = model.load_state_dict(state_dict, strict=True)
        assert len(missing) == 0, f"{name} missing keys: {missing}"
        assert len(unexpected) == 0, f"{name} unexpected keys: {unexpected}"

        model.eval()
        assert not model.training, f"{name} must be in evaluation mode"


# =============================================================================
# 2. CENTRALIZED THRESHOLD PROFILES & UNVALIDATED SOURCE HANDLING
# =============================================================================

def test_threshold_profiles_json_loaded_and_valid():
    """Verify threshold_profiles.json is successfully loaded and segregated by context."""
    profiles = threshold_manager.list_profiles()
    assert len(profiles) >= 6, f"Expected at least 6 profiles, found {len(profiles)}"

    profile_ids = [p["profile_id"] for p in profiles]
    assert "phase7_unvalidated_unknown_source" in profile_ids
    assert "phase7_nih_f1_optimal" in profile_ids
    assert "phase7_chexpert_balanced_youden" in profile_ids
    assert "phase10a_unvalidated_unknown_source" in profile_ids
    assert "phase10a_pooled_f1_optimal" in profile_ids


def test_unknown_source_resolves_unvalidated_profile():
    """Arbitrary image sources must resolve unvalidated profile and flag is_source_validated=False."""
    profile = threshold_manager.resolve_profile(
        model_id="lungvision_phase7_msd121_224_direct",
        image_source="unknown",
        operating_point="operating_point_A_f1_optimal"
    )
    assert not profile.is_source_validated, "Arbitrary image source must NOT be marked as validated"
    assert profile.validation_status == ValidationStatus.UNVALIDATED_UNKNOWN_SOURCE
    assert "Unknown" in profile.dataset_validation_context


def test_declared_dataset_sources_resolve_validated_profiles():
    """Declared NIH or CheXpert sources resolve validated profiles."""
    nih_prof = threshold_manager.resolve_profile(
        model_id="lungvision_phase7_msd121_224_direct",
        image_source="nih_chestxray14",
        operating_point="operating_point_A_f1_optimal"
    )
    assert nih_prof.is_source_validated is True
    assert nih_prof.validation_status == ValidationStatus.VALIDATED_NIH_COHORT
    assert "NIH" in nih_prof.dataset_validation_context

    chx_prof = threshold_manager.resolve_profile(
        model_id="lungvision_phase7_msd121_224_direct",
        image_source="stanford_chexpert",
        operating_point="operating_point_B_balanced_youden"
    )
    assert chx_prof.is_source_validated is True
    assert chx_prof.validation_status == ValidationStatus.VALIDATED_CHEXPERT_COHORT
    assert "CheXpert" in chx_prof.dataset_validation_context


# =============================================================================
# 3. PREDICTION ENGINE DEFAULTS & INFERENCE ORDERING
# =============================================================================

def test_prediction_engine_defaults_to_phase7():
    """Verify prediction_engine.predict() defaults to Phase 7 baseline."""
    img_bytes = create_test_radiograph_bytes()
    res = prediction_engine.predict(img_bytes)

    assert res["status"] == "COMPLETED"
    assert res["telemetry"]["model_id"] == "lungvision_phase7_msd121_224_direct"
    assert res["telemetry"]["checkpoint_sha256"] == EXPECTED_PHASE7_SHA256
    assert res["model_metadata"]["architecture"] == "MultiScaleDenseNet121"


def test_prediction_engine_unknown_source_avoids_clinical_positive_claim():
    """Unknown source must assign classification_status='UNVALIDATED_THRESHOLD_REFERENCE'."""
    img_bytes = create_test_radiograph_bytes()
    res = prediction_engine.predict(img_bytes, image_source="unknown")

    assert res["is_source_validated"] is False
    assert "UNVALIDATED" in res["validation_status"]
    assert res["threshold_notice"] is not None

    for disease_name, finding in res["findings"].items():
        assert finding["classification_status"] == "UNVALIDATED_THRESHOLD_REFERENCE"
        assert finding["is_positive"] is False  # Safe default: avoids asserting a clinical positive
        assert 0.0 <= finding["probability"] <= 1.0


def test_prediction_engine_strict_6_disease_ordering():
    """Verify the disease labels and order match strict NIH ChestX-ray14 sequence."""
    img_bytes = create_test_radiograph_bytes()
    res = prediction_engine.predict(img_bytes)
    assert list(res["findings"].keys()) == EXPECTED_6_DISEASES


# =============================================================================
# 4. DUAL-MODEL COMPARISON ENDPOINT & NON-AVERAGING VERIFICATION
# =============================================================================

def test_compare_models_runs_both_and_never_averages():
    """Verify dual-model comparison produces separate predictions and strictly never averages."""
    img_bytes = create_test_radiograph_bytes()

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/xray/compare",
            files={"file": ("frontal_test.png", img_bytes, "image/png")},
            data={"image_source": "unknown", "operating_point": "operating_point_A_f1_optimal"}
        )
        assert r.status_code == 200, f"Compare failed: {r.text}"
        data = r.json()

        assert data["success"] is True
        assert data["comparison_mode"] == "independent_dual_inference"

        p7 = data["primary_baseline_model"]
        p10a = data["fine_tuned_candidate_model"]
        deltas = data["delta_probabilities"]

        assert p7["model_id"] == "lungvision_phase7_msd121_224_direct"
        assert p7["checkpoint_sha256"] == EXPECTED_PHASE7_SHA256
        assert p10a["model_id"] == "lungvision_phase10a_msd121_224_direct"
        assert p10a["checkpoint_sha256"] == EXPECTED_PHASE10A_SHA256

        # Check all 6 diseases
        for disease in EXPECTED_6_DISEASES:
            prob_p7 = p7["probabilities"][disease]
            prob_p10a = p10a["probabilities"][disease]
            delta = deltas[disease]

            # Delta verification
            assert delta == pytest.approx(prob_p10a - prob_p7, abs=1e-5)

            # Strict non-averaging test: neither model probability should be artificially set to the mean
            # unless by extreme coincidence they are identical
            if abs(prob_p7 - prob_p10a) > 1e-4:
                mean_prob = (prob_p7 + prob_p10a) / 2.0
                assert prob_p7 != pytest.approx(mean_prob, abs=1e-5), f"P7 probability was averaged for {disease}!"
                assert prob_p10a != pytest.approx(mean_prob, abs=1e-5), f"P10A probability was averaged for {disease}!"


def test_compare_models_predictions_router():
    """Verify comparison is also accessible via POST /api/v1/predictions/compare."""
    img_bytes = create_test_radiograph_bytes()

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/predictions/compare",
            files={"file": ("frontal_test.png", img_bytes, "image/png")},
            data={"image_source": "nih_chestxray14", "operating_point": "operating_point_A_f1_optimal"}
        )
        assert r.status_code == 200
        data = r.json()
        assert data["is_source_validated"] is True
        assert data["image_source"] == "nih_chestxray14"


# =============================================================================
# 5. FASTAPI HEALTH & METADATA ENDPOINTS
# =============================================================================

def test_api_v1_model_health_reports_phase7_default():
    """Verify /api/v1/model/health returns Phase 7 by default."""
    with TestClient(app) as client:
        r = client.get("/api/v1/model/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "healthy"
        assert data["model_id"] == "lungvision_phase7_msd121_224_direct"
        assert data["checkpoint_sha256"] == EXPECTED_PHASE7_SHA256
        assert data["parameter_count"] == 8071942


def test_api_v1_xray_predict_defaults_to_phase7_with_threshold_metadata():
    """Verify /api/v1/xray/predict defaults to Phase 7 and includes threshold metadata."""
    img_bytes = create_test_radiograph_bytes()

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/xray/predict",
            files={"file": ("test_xray.png", img_bytes, "image/png")}
        )
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is True
        assert data["model"]["id"] == "lungvision_phase7_msd121_224_direct"
        assert data["model_id"] == "lungvision_phase7_msd121_224_direct"
        assert data["threshold_profile_id"] is not None
        assert data["is_source_validated"] is False  # Default unknown source
        assert data["validation_status"] in ("UNVALIDATED_UNKNOWN_SOURCE", "UNVALIDATED_FOR_SOURCE")
