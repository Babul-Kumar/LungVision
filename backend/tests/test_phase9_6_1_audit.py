"""
Test Suite for LungVision AI — Phase 9.6.1 Independent Statistical Reconciliation & Audit.

Verifies:
1. Frozen checkpoint immutability & parameter count
2. Macro-AUROC mathematical reconciliation (0.6972 vs 0.6698)
3. Threshold provenance categorization & isolation
4. DICOM constant array & zero contrast protection
5. DICOM signed int16 (negative Hounsfield) scaling
6. DICOM invalid window metadata recovery
7. DICOM multi-frame 2D slice extraction
8. DICOM decoded output compatibility with prediction_engine
9. Statistical audit exact denominators & positive counts
10. Temperature scaling ranking invariance
11. Verification of all Phase 9.6.1 deliverables in experiments/phase9_6_1/
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from pydicom.dataset import Dataset, FileDataset
from PIL import Image
from sklearn.metrics import roc_auc_score

from backend.app.models.multiscale_densenet import Phase7MultiScaleDenseNet121, DISEASE_LABELS
from backend.app.inference.prediction_engine import (
    EXPECTED_PHASE7_SHA256,
    PRIMARY_CHECKPOINT_PATH,
    prediction_engine,
)
from backend.app.inference.dicom_processor import (
    decode_dicom_file_fidelity,
    apply_dicom_voi_lut_or_window,
    DicomProcessingMetadata,
)


def make_test_dicom(
    pixel_array: np.ndarray,
    photometric: str = "MONOCHROME2",
    bits_stored: int = 16,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
    window_center: float = None,
    window_width: float = None,
    pixel_padding_val: int = None,
) -> FileDataset:
    meta = Dataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    meta.MediaStorageSOPInstanceUID = "1.2.3.4.5"
    meta.TransferSyntaxUID = "1.2.840.10008.1.2"

    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = True
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "CR"
    ds.PhotometricInterpretation = photometric
    ds.Rows, ds.Columns = pixel_array.shape[:2]

    if pixel_array.dtype == np.float32:
        ds.BitsAllocated = 32
        ds.BitsStored = 32
        ds.HighBit = 31
        ds.PixelRepresentation = 0
        ds.FloatPixelData = pixel_array.tobytes()
    else:
        ds.BitsAllocated = 16 if bits_stored > 8 else 8
        ds.BitsStored = bits_stored
        ds.HighBit = bits_stored - 1
        ds.PixelRepresentation = 1 if np.issubdtype(pixel_array.dtype, np.signedinteger) else 0
        ds.PixelData = pixel_array.tobytes()

    ds.SamplesPerPixel = 1
    ds.RescaleSlope = rescale_slope
    ds.RescaleIntercept = rescale_intercept

    if window_center is not None and window_width is not None:
        ds.WindowCenter = window_center
        ds.WindowWidth = window_width
    if pixel_padding_val is not None:
        ds.PixelPaddingValue = pixel_padding_val

    return ds


# 1. Frozen Checkpoint Immutability & Parameter Count
def test_phase9_6_1_checkpoint_immutability():
    assert PRIMARY_CHECKPOINT_PATH.exists()
    sha256 = hashlib.sha256(PRIMARY_CHECKPOINT_PATH.read_bytes()).hexdigest()
    assert sha256 == EXPECTED_PHASE7_SHA256, f"Checkpoint modified! {sha256}"

    model = Phase7MultiScaleDenseNet121(num_classes=6)
    ckpt = torch.load(PRIMARY_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    assert sum(p.numel() for p in model.parameters()) == 8071942


# 2. Macro-AUROC Mathematical Reconciliation
def test_phase9_6_1_macro_auroc_reconciliation():
    preds_csv = Path("experiments/phase9_6/error_analysis/case_level_predictions.csv")
    assert preds_csv.exists()
    df = pd.read_csv(preds_csv)

    diseases = ["Pneumonia", "Pneumothorax", "Atelectasis", "Edema", "Consolidation", "Cardiomegaly"]
    aurocs = []
    for d in diseases:
        sub = df[df["disease"] == d]
        auc = roc_auc_score(sub["true_label"], sub["predicted_probability"])
        aurocs.append(auc)

    arithmetic_macro = float(np.mean(aurocs))
    assert np.isclose(arithmetic_macro, 0.697191, atol=1e-4)
    # Confirm it rounds to 0.6972, NOT 0.6698
    assert round(arithmetic_macro, 4) == 0.6972
    assert round(arithmetic_macro, 4) != 0.6698


# 3. Threshold Provenance Categorization & Isolation
def test_phase9_6_1_threshold_provenance_isolation():
    csv_path = Path("experiments/phase9_6_1/threshold_provenance.csv")
    assert csv_path.exists()
    df = pd.read_csv(csv_path)

    # Check categories
    categories = df["category"].unique()
    assert "A_Source_Validation" in categories
    assert "B_External_Exploratory" in categories
    assert "C_Prespecified_Operating" in categories

    # Verify that Category A thresholds have NO external test influence
    cat_a = df[df["category"] == "A_Source_Validation"]
    assert len(cat_a) == 12  # 6 diseases x 2 (F1-Opt and Balanced Youden)
    for _, row in cat_a.iterrows():
        assert "NO" in str(row["external_labels_influenced"]).upper()
        assert row["status_for_external_validation"] == "VALID_PROSPECTIVE"

    # Verify that Category B thresholds are explicitly marked exploratory retrospective
    cat_b = df[df["category"] == "B_External_Exploratory"]
    assert len(cat_b) == 6
    for _, row in cat_b.iterrows():
        assert "YES" in str(row["external_labels_influenced"]).upper()
        assert row["status_for_external_validation"] == "EXPLORATORY_RETROSPECTIVE_ONLY"


# 4. DICOM Constant Array / Zero Contrast Handling
def test_phase9_6_1_dicom_constant_array_handling():
    flat_arr = np.full((224, 224), 1500, dtype=np.uint16)
    ds = make_test_dicom(flat_arr)
    pil_img, meta = decode_dicom_file_fidelity(ds)
    assert meta.zero_contrast_detected is True
    out_arr = np.array(pil_img)
    assert out_arr.min() == 0
    assert out_arr.max() == 0  # Black output safely without ZeroDivisionError


# 5. DICOM Signed int16 Handling (Negative Hounsfield Units)
def test_phase9_6_1_dicom_signed_int16_handling():
    signed_arr = np.linspace(-1000, 1000, 224 * 224, dtype=np.int16).reshape((224, 224))
    ds = make_test_dicom(signed_arr, window_center=0, window_width=2000)
    pil_img, meta = decode_dicom_file_fidelity(ds)
    assert meta.pixel_representation == 1
    assert meta.input_min < 0
    out_arr = np.array(pil_img)
    assert out_arr.min() >= 0
    assert out_arr.max() <= 255
    # Monotonic scaling from negative to positive
    assert out_arr[0, 0, 0] < out_arr[-1, -1, 0]


# 6. DICOM Invalid Window Metadata Recovery
def test_phase9_6_1_dicom_invalid_window_fallback():
    grad_arr = np.linspace(500, 3000, 224 * 224, dtype=np.uint16).reshape((224, 224))
    # Invalid non-positive window width
    ds_invalid = make_test_dicom(grad_arr, window_center=1000, window_width=-50)
    pil_img, meta = decode_dicom_file_fidelity(ds_invalid)
    assert meta.fallback_window_applied is True
    assert meta.window_applied is False
    assert 0 <= meta.output_min <= meta.output_max <= 255


# 7. DICOM Multi-Frame 2D Slice Extraction
def test_phase9_6_1_dicom_multiframe_handling():
    # Multi-frame (3 frames, 224, 224)
    frame0 = np.linspace(100, 200, 224 * 224, dtype=np.uint8).reshape((224, 224))
    frame1 = np.full((224, 224), 50, dtype=np.uint8)
    frame2 = np.full((224, 224), 250, dtype=np.uint8)
    multi_arr = np.stack([frame0, frame1, frame2], axis=0)  # shape (3, 224, 224)

    meta = Dataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    meta.MediaStorageSOPInstanceUID = "1.2.3.4.5"
    meta.TransferSyntaxUID = "1.2.840.10008.1.2"
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = True
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "CR"
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.NumberOfFrames = 3
    ds.Rows, ds.Columns = 224, 224
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PixelData = multi_arr.tobytes()

    pil_img, proc_meta = decode_dicom_file_fidelity(ds)
    assert pil_img.size == (224, 224)
    # Frame 0 extracted: values are rescaled from 100-200 to ~63-191 across the 3-frame volume
    extracted_arr = np.array(pil_img)[:, :, 0]
    assert extracted_arr.shape == (224, 224)
    assert 60 <= extracted_arr.min() <= 68
    assert 185 <= extracted_arr.max() <= 195


# 8. DICOM Decoded Output Compatibility with Prediction Engine
def test_phase9_6_1_dicom_model_inference_compatibility():
    raw_arr = np.linspace(200, 3500, 224 * 224, dtype=np.uint16).reshape((224, 224))
    ds = make_test_dicom(raw_arr, window_center=1800, window_width=3000)
    pil_img, _ = decode_dicom_file_fidelity(ds)
    result = prediction_engine.predict(pil_img)
    assert "findings" in result
    assert len(result["findings"]) == 6
    for d in DISEASE_LABELS:
        assert d in result["findings"]
        prob = result["findings"][d]["probability"]
        assert 0.0 <= prob <= 1.0


# 9. Statistical Audit Exact Denominators & Positive Counts
def test_phase9_6_1_statistical_audit_counts():
    csv_path = Path("experiments/phase9_6_1/statistical_audit.csv")
    assert csv_path.exists()
    df = pd.read_csv(csv_path)

    expected_counts = {
        "Cardiomegaly": (66, 136),
        "Edema": (42, 160),
        "Consolidation": (32, 170),
        "Atelectasis": (75, 127),
        "Pneumonia": (8, 194),
        "Pneumothorax": (7, 195),
    }

    for _, row in df.iterrows():
        dis = row["disease"]
        exp_pos, exp_neg = expected_counts[dis]
        assert row["positives"] == exp_pos
        assert row["negatives"] == exp_neg
        assert row["n_samples"] == 202
        assert row["n_patients"] == 200


# 10. Temperature Scaling Ranking Invariance
def test_phase9_6_1_calibration_ranking_invariance():
    cal_csv = Path("experiments/phase9_6_1/calibration_reassessment.csv")
    assert cal_csv.exists()
    df = pd.read_csv(cal_csv)

    for dis in DISEASE_LABELS:
        sub = df[df["disease"] == dis]
        raw_auc = sub[sub["calibration_method"] == "Raw_Uncalibrated"]["auroc"].values[0]
        glob_auc = sub[sub["calibration_method"] == "Global_Temperature"]["auroc"].values[0]
        pc_auc = sub[sub["calibration_method"] == "PerClass_Temperature"]["auroc"].values[0]
        iso_auc = sub[sub["calibration_method"] == "NIH_Isotonic_Regression"]["auroc"].values[0]

        # Temperature scaling must preserve ranking perfectly
        assert np.isclose(raw_auc, glob_auc, atol=1e-5)
        assert np.isclose(raw_auc, pc_auc, atol=1e-5)
        # Isotonic may distort AUROC
        assert "YES" in sub[sub["calibration_method"] == "PerClass_Temperature"]["ranking_preserved"].values[0]


# 11. Verification of All Phase 9.6.1 Deliverables
def test_phase9_6_1_deliverables_integrity():
    base = Path("experiments/phase9_6_1")
    expected_files = [
        "macro_auroc_reconciliation.csv",
        "threshold_provenance.csv",
        "dicom_capability_matrix.csv",
        "statistical_audit.csv",
        "calibration_reassessment.csv",
        "checkpoint_integrity.json",
        "test_results.json",
        "corrected_phase9_6_summary.md",
        "independent_audit_report.md",
    ]
    for fname in expected_files:
        fpath = base / fname
        assert fpath.exists(), f"Missing deliverable: {fname}"
        assert fpath.stat().st_size > 100, f"Empty or tiny deliverable: {fname}"

    # Verify JSON structures
    ckpt = json.load(open(base / "checkpoint_integrity.json", encoding="utf-8"))
    assert ckpt["status"] == "PASS"
    assert ckpt["pre_audit_sha256"] == EXPECTED_PHASE7_SHA256
    assert ckpt["post_audit_sha256"] == EXPECTED_PHASE7_SHA256

    test_res = json.load(open(base / "test_results.json", encoding="utf-8"))
    assert test_res["macro_auroc_reconciliation"]["status"] == "PASS"
    assert test_res["threshold_provenance_audit"]["status"] == "PASS"
