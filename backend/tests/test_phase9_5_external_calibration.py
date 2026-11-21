"""
LungVision AI — Phase 9.5 External Calibration Transfer & Medical Image Integrity Test Suite.

Verifies:
1. Frozen checkpoint SHA-256 and 8,071,942 parameter immutability.
2. Phase 9.4 errata reconciliation (Pneumothorax vs Pneumonia bootstrap counts, true denominators, provenance).
3. Calibration transfer on CheXpert (AUROC ranking invariance under temperature scaling, isotonic prior shift breakdown).
4. Domain shift subgroup metrics and observational non-causal disclaimer.
5. Medical image integrity across 11 test configurations (8/12/16-bit, signed int16, zero-contrast, NaN/Inf).
6. Multi-institutional dataset manifests and explicit label mappings for MIMIC-CXR and PadChest.
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image

from backend.app.inference.phase9_preprocessing import _decode_to_pil
from backend.app.inference.preprocessing import phase7_preprocessor
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.models.multiscale_densenet import DISEASE_LABELS

FROZEN_CKPT_PATH = Path("models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth")
EXPECTED_SHA256 = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
EXPECTED_PARAMS = 8071942
REPORTS_DIR = Path("reports/phase9_5")


# ==============================================================================
# 1. Frozen Checkpoint Integrity
# ==============================================================================

def test_phase9_5_frozen_checkpoint_integrity():
    """Verify that checkpoint SHA-256 remains 100% byte-for-byte immutable."""
    assert FROZEN_CKPT_PATH.exists(), f"Checkpoint not found at {FROZEN_CKPT_PATH}"
    with open(FROZEN_CKPT_PATH, "rb") as f:
        actual_hash = hashlib.sha256(f.read()).hexdigest()
    assert actual_hash == EXPECTED_SHA256, f"Hash mismatch: {actual_hash} != {EXPECTED_SHA256}"

    # Check parameter count
    param_count = sum(p.numel() for p in prediction_engine.model.parameters())
    assert param_count == EXPECTED_PARAMS, f"Parameter count mismatch: {param_count} != {EXPECTED_PARAMS}"


# ==============================================================================
# 2. Phase 9.4 Errata & Denominators Verification
# ==============================================================================

def test_phase9_4_errata_deliverable_and_contents():
    """Verify that the Phase 9.4 errata report exists and reconciles all specific discrepancies."""
    errata_path = REPORTS_DIR / "phase9_4_errata.md"
    assert errata_path.exists(), "Missing phase9_4_errata.md"
    content = errata_path.read_text(encoding="utf-8")

    # Pneumothorax vs Pneumonia bootstrap counts
    assert "Resample #829" in content or "999" in content
    assert "1,000 / 1,000" in content

    # Correct denominator
    assert "135 / 195 = 69.23%" in content
    assert "135 / 202 = 66.83%" in content

    # Patient and image counts
    assert "202 frontal chest radiographs" in content
    assert "200 unique patients" in content
    assert "patient64541" in content
    assert "patient64740" in content


# ==============================================================================
# 3. Calibration Transfer Metrics & Prior Shift Breakdown
# ==============================================================================

def test_calibration_transfer_metrics_and_ranking_invariance():
    """
    Verify calibration transfer on CheXpert:
    - Temperature scaling preserves exact AUROC ranking.
    - Isotonic regression exhibits severe calibration error on Cardiomegaly due to prevalence shift.
    """
    cal_path = REPORTS_DIR / "calibration_transfer.json"
    assert cal_path.exists(), "Missing calibration_transfer.json"
    with open(cal_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    per_class = data["per_class_evaluation"]

    for d in DISEASE_LABELS:
        entry = per_class[d]["methods"]
        raw_auc = entry["raw_uncalibrated"]["auroc"]
        glob_auc = entry["global_temperature"]["auroc"]
        class_auc = entry["per_class_temperature"]["auroc"]

        # Ranking invariance: Temperature scaling AUROC MUST be identical to raw AUROC
        assert pytest.approx(glob_auc, abs=1e-4) == raw_auc, f"{d} Global T AUROC mismatch"
        assert pytest.approx(class_auc, abs=1e-4) == raw_auc, f"{d} Per-class T AUROC mismatch"

    # Cardiomegaly prevalence shift breakdown: Isotonic ECE must worsen relative to raw
    cardio_raw_ece = per_class["Cardiomegaly"]["methods"]["raw_uncalibrated"]["ece"]
    cardio_iso_ece = per_class["Cardiomegaly"]["methods"]["nih_isotonic_regression"]["ece"]
    assert cardio_iso_ece > cardio_raw_ece * 1.5, (
        f"Expected isotonic ECE to worsen under prevalence shift, got raw={cardio_raw_ece}, iso={cardio_iso_ece}"
    )

    # Per-class temperature scaling should yield superior macro ECE to raw
    macro = data["macro_summary"]
    assert macro["per_class_temperature"]["mean_ece"] < macro["raw_uncalibrated"]["mean_ece"]


# ==============================================================================
# 4. Domain Shift Subgroup Analysis & Observational Disclaimer
# ==============================================================================

def test_domain_shift_subgroup_analysis():
    """Verify domain shift subgroup metrics and ensure non-causal disclaimer is present."""
    domain_path = REPORTS_DIR / "domain_shift_analysis.json"
    assert domain_path.exists(), "Missing domain_shift_analysis.json"
    with open(domain_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "observational differences" in data["disclaimer"].lower()
    assert "not establish a causal mechanism" in data["disclaimer"].lower()

    subgroups = data["subgroups"]
    assert "Projection (AP vs PA)" in subgroups
    assert "Support Devices" in subgroups
    assert "Sex" in subgroups
    assert "Age Group" in subgroups

    # Check AP vs PA sample sizes
    proj = subgroups["Projection (AP vs PA)"]
    assert proj["AP"]["sample_count"] == 169
    assert proj["PA"]["sample_count"] == 33

    # Check Support Devices sample sizes
    devices = subgroups["Support Devices"]
    assert devices["0.0"]["sample_count"] == 103
    assert devices["1.0"]["sample_count"] == 99


# ==============================================================================
# 5. Medical Image Integrity Across 11 Cases
# ==============================================================================

def test_medical_image_integrity_cases():
    """Verify all 11 medical image integrity cases decode and predict cleanly."""
    dicom_path = REPORTS_DIR / "dicom_integrity_report.json"
    assert dicom_path.exists(), "Missing dicom_integrity_report.json"
    with open(dicom_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["cases_evaluated"] == 11
    results = data["results"]
    assert len(results) == 11

    for case_id, res in results.items():
        assert res["status"] == "PASS", f"Case {case_id} failed: {res.get('error')}"
        assert res["output_shape"] == [224, 224, 3]
        assert res["output_min"] >= 0
        assert res["output_max"] <= 255
        if case_id != "case_10_constant_value_zero_contrast":
            assert res["output_max"] == 255
            assert res["predictions_finite"] is True


def test_signed_int16_and_nan_inf_array_decoding():
    """Directly test signed int16 and nan/inf handling in _decode_to_pil."""
    # Signed int16 array
    signed_arr = np.array([[-1000, 0], [1000, 2000]], dtype=np.int16)
    pil_signed = _decode_to_pil(signed_arr)
    arr_out = np.array(pil_signed)
    assert arr_out.min() == 0
    assert arr_out.max() == 255

    # Array with NaN and Inf
    corrupted_arr = np.array([[np.nan, 50.0], [np.inf, -np.inf]], dtype=np.float32)
    pil_corrupted = _decode_to_pil(corrupted_arr)
    arr_corr = np.array(pil_corrupted)
    assert np.all(np.isfinite(arr_corr))
    assert arr_corr.dtype == np.uint8


# ==============================================================================
# 6. External Dataset Manifest (MIMIC-CXR & PadChest)
# ==============================================================================

def test_external_dataset_manifest_and_mappings():
    """Verify that MIMIC-CXR and PadChest pipelines are specified with DUA disclosure."""
    manifest_path = REPORTS_DIR / "external_dataset_manifest.json"
    assert manifest_path.exists(), "Missing external_dataset_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    datasets = data["datasets"]
    assert "MIMIC-CXR" in datasets
    assert "PadChest" in datasets

    mimic = datasets["MIMIC-CXR"]
    assert "BLOCKED" in mimic["local_access_status"]
    assert "PhysioNet" in mimic["source_institution"]
    for d in DISEASE_LABELS:
        assert d in mimic["label_mapping_to_lungvision_6"]

    padchest = datasets["PadChest"]
    assert "BLOCKED" in padchest["local_access_status"]
    assert "BIMCV" in padchest["source_institution"]
    for d in DISEASE_LABELS:
        assert d in padchest["label_mapping_to_lungvision_6"]
