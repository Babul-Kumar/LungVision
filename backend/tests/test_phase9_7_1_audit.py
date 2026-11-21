"""
LungVision AI — Phase 9.7.1 Regression Test Suite
Prediction Failure Investigation: Atelectasis Misclassification & Pipeline Verification
"""

import sys
import os
import hashlib
from pathlib import Path
import pytest
import torch
import numpy as np
from PIL import Image

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from backend.app.models.multiscale_densenet import (
    DISEASE_LABELS,
    Phase7MultiScaleDenseNet121
)
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.inference.calibration import (
    OperatingPoint,
    PHASE7_F1_OPTIMAL_THRESHOLDS,
    PHASE7_BALANCED_YOUDEN_THRESHOLDS,
    PHASE7_HIGH_SENSITIVITY_THRESHOLDS,
    calibration_manager
)
from backend.app.services.xray_service import DEFAULT_NIH_THRESHOLDS, LABELS_6_DISEASE
from backend.app.inference.preprocessing import phase7_preprocessor, build_phase7_transform

EXPECTED_SHA256 = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
CHECKPOINT_PATH = WORKSPACE_ROOT / "models" / "multiscale_densenet121" / "msd121_224_weighted_bce_direct.pth"

EXPECTED_6_DISEASES = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax"
]


class TestPhase971RegressionSuite:
    """Rigorous audit tests protecting pipeline integrity and diagnosing inference behavior."""

    def test_checkpoint_immutability_and_sha256(self):
        """Verifies byte-for-byte immutability of the frozen Phase 7 model checkpoint."""
        assert CHECKPOINT_PATH.exists(), f"Checkpoint not found at {CHECKPOINT_PATH}"
        h = hashlib.sha256()
        with open(CHECKPOINT_PATH, "rb") as f:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
        actual_sha = h.hexdigest()
        assert actual_sha == EXPECTED_SHA256, (
            f"GOVERNANCE VIOLATION: Checkpoint SHA-256 altered! Expected {EXPECTED_SHA256}, got {actual_sha}"
        )

        # Check parameter count
        ckpt_data = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        model = Phase7MultiScaleDenseNet121(pretrained=False)
        model.load_state_dict(ckpt_data.get("model_state_dict", ckpt_data), strict=True)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert trainable_params == 8071942, f"Expected 8071942 params, got {trainable_params}"

    def test_class_index_ordering_across_all_layers(self):
        """Audits that the 6 classes maintain strict 0..5 order across checkpoint, models, and services."""
        # 1. Model module labels
        assert DISEASE_LABELS == EXPECTED_6_DISEASES, f"DISEASE_LABELS mismatch: {DISEASE_LABELS}"

        # 2. X-Ray service labels
        assert LABELS_6_DISEASE == EXPECTED_6_DISEASES, f"LABELS_6_DISEASE mismatch: {LABELS_6_DISEASE}"

        # 3. Checkpoint metadata labels
        ckpt_data = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        assert ckpt_data.get("labels") == EXPECTED_6_DISEASES, (
            f"Checkpoint labels mismatch: {ckpt_data.get('labels')}"
        )

        # 4. Calibration manager keys
        for op in OperatingPoint:
            th = calibration_manager.get_thresholds(op)
            assert list(th.keys()) == EXPECTED_6_DISEASES, f"Threshold keys mismatch for {op}: {list(th.keys())}"

        # 5. Model head index mapping
        model = prediction_engine.model
        assert len(model.heads) == 6, f"Expected 6 disease heads, found {len(model.heads)}"

    def test_single_sigmoid_application_and_no_softmax(self):
        """Verifies that sigmoid is applied exactly once and softmax is not used."""
        model = prediction_engine.model
        model.eval()
        dummy_input = torch.randn(1, 3, 224, 224, device=prediction_engine.device)

        with torch.inference_mode():
            logits = model(dummy_input)
            probs = torch.sigmoid(logits)

        # Sigmoid outputs must be strictly bounded in (0, 1)
        assert (probs > 0.0).all() and (probs < 1.0).all(), "Sigmoid outputs outside (0, 1)"

        # Independent multi-label check: probabilities should NOT sum to 1.0 (as softmax would)
        prob_sum = float(probs.sum())
        # Softmax would sum to exactly 1.0; independent sigmoids almost never sum to 1.0
        assert not np.isclose(prob_sum, 1.0, atol=1e-3), (
            f"Probability sum {prob_sum} is suspiciously close to 1.0; ensure softmax is not applied!"
        )

    def test_threshold_selection_and_operating_points(self):
        """Validates that operating points retrieve exact expected threshold values."""
        f1_th = calibration_manager.get_thresholds(OperatingPoint.F1_OPTIMAL)
        assert f1_th["Atelectasis"] == 0.67
        assert f1_th["Consolidation"] == 0.79
        assert f1_th["Pneumonia"] == 0.55

        youden_th = calibration_manager.get_thresholds(OperatingPoint.BALANCED_YOUDEN)
        assert youden_th["Atelectasis"] == 0.4114
        assert youden_th["Consolidation"] == 0.3162
        assert youden_th["Pneumonia"] == 0.1126

        high_sens_th = calibration_manager.get_thresholds(OperatingPoint.HIGH_SENSITIVITY)
        assert high_sens_th["Atelectasis"] == 0.45
        assert high_sens_th["Consolidation"] == 0.40
        assert high_sens_th["Pneumonia"] == 0.30

    def test_repeated_inference_consistency(self):
        """Verifies deterministic inference reproducibility across repeated forward passes (Delta = 0)."""
        model = prediction_engine.model
        model.eval()
        # Seeded test tensor
        torch.manual_seed(42)
        test_tensor = torch.randn(1, 3, 224, 224, device=prediction_engine.device)

        with torch.inference_mode():
            base_logits = model(test_tensor).cpu().numpy()[0]

            for _ in range(5):
                rep_logits = model(test_tensor).cpu().numpy()[0]
                delta = np.max(np.abs(rep_logits - base_logits))
                assert delta == 0.0, f"Non-deterministic forward pass detected! Delta: {delta}"

    def test_api_output_labels_and_schema_conformance(self):
        """Verifies that prediction engine output schema matches frontend expectations."""
        # Use a valid frontal radiograph from sample data
        sample_img_path = WORKSPACE_ROOT / "sample data" / "00022883_008.png"
        res = prediction_engine.predict(sample_img_path)

        assert res["status"] == "COMPLETED"
        assert "findings" in res
        findings = res["findings"]

        # Ensure all 6 diseases are present
        for disease in EXPECTED_6_DISEASES:
            assert disease in findings, f"Missing disease finding: {disease}"
            item = findings[disease]
            assert "probability" in item
            assert "threshold" in item
            assert "is_positive" in item
            assert "decision_margin" in item
            assert item["is_positive"] == (item["probability"] >= item["threshold"])

        assert res["telemetry"]["checkpoint_sha256"] == EXPECTED_SHA256
        assert res["telemetry"]["active_parameters"] == 8071942

    def test_isolated_atelectasis_behavior_and_threshold_effect(self):
        """Verifies that an Atelectasis probability of 0.50 is positive under Youden and standard 0.50, but negative under F1 and Default NIH."""
        # Atelectasis prob 0.5048 (from 00022883_008.png)
        p_atel = 0.5048
        p_pneumo = 0.3435
        p_consol = 0.2945

        # Under Balanced Youden
        yd_atel = p_atel >= PHASE7_BALANCED_YOUDEN_THRESHOLDS["Atelectasis"]  # 0.5048 >= 0.4114 -> True
        yd_pneumo = p_pneumo >= PHASE7_BALANCED_YOUDEN_THRESHOLDS["Pneumonia"]  # 0.3435 >= 0.1126 -> True
        yd_consol = p_consol >= PHASE7_BALANCED_YOUDEN_THRESHOLDS["Consolidation"]  # 0.2945 >= 0.3162 -> False
        assert yd_atel is True
        assert yd_pneumo is True
        assert yd_consol is False

        # Under F1-Optimal
        f1_atel = p_atel >= PHASE7_F1_OPTIMAL_THRESHOLDS["Atelectasis"]  # 0.5048 >= 0.67 -> False
        f1_pneumo = p_pneumo >= PHASE7_F1_OPTIMAL_THRESHOLDS["Pneumonia"]  # 0.3435 >= 0.55 -> False
        f1_consol = p_consol >= PHASE7_F1_OPTIMAL_THRESHOLDS["Consolidation"]  # 0.2945 >= 0.79 -> False
        assert f1_atel is False
        assert f1_pneumo is False
        assert f1_consol is False

        # Under Default NIH Baseline
        nih_atel = p_atel >= DEFAULT_NIH_THRESHOLDS["Atelectasis"]  # 0.5048 >= 0.7495 -> False
        nih_pneumo = p_pneumo >= DEFAULT_NIH_THRESHOLDS["Pneumonia"]  # 0.3435 >= 0.7529 -> False
        nih_consol = p_consol >= DEFAULT_NIH_THRESHOLDS["Consolidation"]  # 0.2945 >= 0.7329 -> False
        assert nih_atel is False
