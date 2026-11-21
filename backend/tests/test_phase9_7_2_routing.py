"""
LungVision AI — Phase 9.7.2 Regression Tests
Model Routing, Threshold Configuration & Multi-Label Transparency Verification
"""

import io
import hashlib
from pathlib import Path
import pytest
import torch
import numpy as np
from PIL import Image
from fastapi import HTTPException

from backend.app.core.model_registry import (
    MODEL_REGISTRY,
    resolve_model_configuration,
    resolve_operating_point,
    EXPECTED_6_DISEASES,
    EXPECTED_PHASE7_SHA256,
    EXPECTED_DENSENET121_SHA256,
)
from backend.app.models.multiscale_densenet import Phase7MultiScaleDenseNet121, DISEASE_LABELS
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.services.xray_service import xray_service, DEFAULT_NIH_THRESHOLDS
from backend.app.services.model_loader import model_loader
from backend.app.config import BASE_DIR

SAMPLE_IMAGE_PATH = BASE_DIR / "sample data" / "00022883_008.png"


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class TestPhase972ModelRouting:
    """Phase 9.7.2 Model Routing, Threshold Configuration and Transparency Tests."""

    def test_explicit_model_selection(self):
        """Verify explicit model IDs resolve to correct configuration and architectures."""
        # 1. Phase 7 MultiScale canonical ID
        cfg_p7 = resolve_model_configuration("lungvision_phase7_msd121_224_direct")
        assert cfg_p7.canonical_id == "lungvision_phase7_msd121_224_direct"
        assert cfg_p7.architecture == "MultiScaleDenseNet121"
        assert cfg_p7.parameter_count == 8071942
        assert cfg_p7.preprocessing_id == "phase7_direct_bilinear_224"
        assert cfg_p7.default_operating_point == "operating_point_A_f1_optimal"

        # 2. Phase 7 Aliases
        for alias in ["phase7_multiscale", "multiscale_densenet121"]:
            cfg_alias = resolve_model_configuration(alias)
            assert cfg_alias.canonical_id == "lungvision_phase7_msd121_224_direct"

        # 3. DenseNet121 NIH canonical ID
        cfg_dn = resolve_model_configuration("densenet121_nih_6disease")
        assert cfg_dn.canonical_id == "densenet121_nih_6disease"
        assert cfg_dn.architecture == "DenseNet121"
        assert cfg_dn.parameter_count == 6959750
        assert cfg_dn.preprocessing_id == "torchvision_densenet121_bilinear_224"
        assert cfg_dn.default_operating_point == "legacy_nih_default"

        # 4. DenseNet121 Aliases
        for alias in ["densenet121_nih", "densenet121_baseline"]:
            cfg_alias = resolve_model_configuration(alias)
            assert cfg_alias.canonical_id == "densenet121_nih_6disease"

    def test_correct_checkpoint_routing(self):
        """Verify checkpoint paths and cryptographic SHA-256 integrity for both models."""
        cfg_p7 = resolve_model_configuration("lungvision_phase7_msd121_224_direct")
        cfg_dn = resolve_model_configuration("densenet121_nih_6disease")

        assert cfg_p7.checkpoint_path.exists(), f"Phase 7 checkpoint missing: {cfg_p7.checkpoint_path}"
        assert cfg_dn.checkpoint_path.exists(), f"DenseNet121 checkpoint missing: {cfg_dn.checkpoint_path}"

        p7_sha = compute_file_sha256(cfg_p7.checkpoint_path)
        dn_sha = compute_file_sha256(cfg_dn.checkpoint_path)

        assert p7_sha == EXPECTED_PHASE7_SHA256, f"Phase 7 hash mismatch: {p7_sha}"
        assert dn_sha == EXPECTED_DENSENET121_SHA256, f"DenseNet121 hash mismatch: {dn_sha}"

    def test_unknown_model_rejection_fail_closed(self):
        """Verify passing an unknown model identifier fails closed with HTTP 400."""
        invalid_ids = ["unknown_model_v1", "resnet50_cxr", "nih_v2", "random_string_123"]
        for invalid_id in invalid_ids:
            with pytest.raises(HTTPException) as exc_info:
                resolve_model_configuration(invalid_id)
            assert exc_info.value.status_code == 400
            assert "Unknown model identifier" in exc_info.value.detail

    def test_model_specific_preprocessing_routing(self):
        """Verify preprocessing configs match model architecture specifications."""
        cfg_p7 = resolve_model_configuration("lungvision_phase7_msd121_224_direct")
        assert cfg_p7.preprocessing_id == "phase7_direct_bilinear_224"
        assert cfg_p7.input_dimensions[:2] == [224, 224]

        cfg_dn = resolve_model_configuration("densenet121_nih_6disease")
        assert cfg_dn.preprocessing_id == "torchvision_densenet121_bilinear_224"
        assert cfg_dn.input_dimensions[:2] == [224, 224]

    def test_model_specific_thresholds_and_operating_points(self):
        """Verify operating point resolution for both models and rejection of invalid operating points."""
        cfg_p7 = resolve_model_configuration("lungvision_phase7_msd121_224_direct")
        cfg_dn = resolve_model_configuration("densenet121_nih_6disease")

        # Phase 7 default and custom operating points
        op_id_p7, ths_p7 = resolve_operating_point(cfg_p7, None)
        assert op_id_p7 == "operating_point_A_f1_optimal"
        assert ths_p7["Atelectasis"] == 0.67
        assert ths_p7["Pneumonia"] == 0.55

        op_id_youden, ths_youden = resolve_operating_point(cfg_p7, "operating_point_B_balanced_youden")
        assert op_id_youden == "operating_point_B_balanced_youden"
        assert ths_youden["Pneumonia"] == 0.1126
        assert ths_youden["Atelectasis"] == 0.4114

        # DenseNet121 default operating point
        op_id_dn, ths_dn = resolve_operating_point(cfg_dn, None)
        assert op_id_dn == "legacy_nih_default"
        assert ths_dn["Atelectasis"] == 0.7495

        # Rejection of unsupported operating points for DenseNet121 NIH
        with pytest.raises(HTTPException) as exc_info:
            resolve_operating_point(cfg_dn, "operating_point_B_balanced_youden")
        assert exc_info.value.status_code == 400
        assert "Invalid operating point" in exc_info.value.detail
        assert "densenet121_nih_6disease" in exc_info.value.detail

    def test_api_response_transparency_fields(self):
        """Verify API response contains all 12 Section 5 transparency fields."""
        assert SAMPLE_IMAGE_PATH.exists(), f"Sample image {SAMPLE_IMAGE_PATH} not found"
        with open(SAMPLE_IMAGE_PATH, "rb") as f:
            img_bytes = f.read()

        response = xray_service.predict_multilabel(
            image_bytes=img_bytes,
            model_id="lungvision_phase7_msd121_224_direct",
            operating_point="operating_point_A_f1_optimal",
        )

        resp_dict = response.model_dump()

        # 12 Mandatory transparency fields
        transparency_fields = [
            "request_id",
            "model_id",
            "checkpoint_hash",
            "operating_point_id",
            "preprocessing_id",
            "calibration_id",
            "class_names",
            "raw_logits",
            "raw_probabilities",
            "calibrated_probabilities",
            "thresholds",
            "predicted_labels",
        ]
        for field in transparency_fields:
            assert field in resp_dict, f"Missing required transparency field: {field}"
            assert resp_dict[field] is not None, f"Field {field} is None"

        # Verify field contents
        assert resp_dict["model_id"] == "lungvision_phase7_msd121_224_direct"
        assert resp_dict["checkpoint_hash"] == EXPECTED_PHASE7_SHA256
        assert resp_dict["operating_point_id"] == "operating_point_A_f1_optimal"
        assert resp_dict["preprocessing_id"] == "phase7_direct_bilinear_224"
        assert resp_dict["class_names"] == EXPECTED_6_DISEASES
        assert len(resp_dict["raw_logits"]) == 6
        assert len(resp_dict["raw_probabilities"]) == 6
        assert len(resp_dict["thresholds"]) == 6
        assert len(resp_dict["predicted_labels"]) == 6

        # Verify signed decision margin in disease predictions
        for d in EXPECTED_6_DISEASES:
            pred = resp_dict["predictions"][d]
            assert "decision_margin" in pred
            expected_margin = round(pred["probability"] - pred["threshold"], 4)
            assert abs(pred["decision_margin"] - expected_margin) < 1e-4

    def test_class_ordering_conformance(self):
        """Verify strict class ordering across metadata, logits, probabilities, and labels."""
        cfg = resolve_model_configuration("lungvision_phase7_msd121_224_direct")
        assert cfg.class_names == EXPECTED_6_DISEASES

        with open(SAMPLE_IMAGE_PATH, "rb") as f:
            img_bytes = f.read()

        response = xray_service.predict_multilabel(
            image_bytes=img_bytes,
            model_id="lungvision_phase7_msd121_224_direct",
        )

        assert response.class_names == EXPECTED_6_DISEASES
        assert list(response.raw_logits.keys()) == EXPECTED_6_DISEASES
        assert list(response.raw_probabilities.keys()) == EXPECTED_6_DISEASES
        assert list(response.thresholds.keys()) == EXPECTED_6_DISEASES
        assert list(response.predicted_labels.keys()) == EXPECTED_6_DISEASES

    def test_repeated_inference_consistency(self):
        """Verify deterministic inference (delta logits == 0.0) across repeated runs."""
        with open(SAMPLE_IMAGE_PATH, "rb") as f:
            img_bytes = f.read()

        resp1 = xray_service.predict_multilabel(
            image_bytes=img_bytes,
            model_id="lungvision_phase7_msd121_224_direct",
            operating_point="operating_point_A_f1_optimal",
        )
        resp2 = xray_service.predict_multilabel(
            image_bytes=img_bytes,
            model_id="lungvision_phase7_msd121_224_direct",
            operating_point="operating_point_A_f1_optimal",
        )

        for d in EXPECTED_6_DISEASES:
            logit1 = resp1.raw_logits[d]
            logit2 = resp2.raw_logits[d]
            assert logit1 == logit2, f"Inconsistent logit for {d}: {logit1} vs {logit2}"

            prob1 = resp1.raw_probabilities[d]
            prob2 = resp2.raw_probabilities[d]
            assert prob1 == prob2, f"Inconsistent probability for {d}: {prob1} vs {prob2}"
