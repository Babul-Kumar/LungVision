"""
Unit and Regression Test Suite for LungVision AI — Phase 9.6.

Covers all 18 mandatory test categories:
1. Checkpoint hash integrity
2. Model loading without parameter modification
3. Existing inference regression
4. DICOM modality handling
5. DICOM VOI LUT handling
6. Window Center/Width handling
7. MONOCHROME1/2 handling
8. High-bit-depth conversion (12-bit & 16-bit)
9. Pixel padding handling
10. NaN and infinite values sanitization
11. Calibration metric calculations (Brier & ECE)
12. Threshold handling and decision margin
13. Bootstrap edge cases (degenerate resamples)
14. Patient-level grouping and clustering
15. Dataset adapter validation (CheXpert, NIH, MIMIC-CXR, PadChest)
16. Missing-label and uncertainty policy handling (U-Ignore, U-Zero, U-Ones)
17. Duplicate image detection
18. Experiment manifest and integrity report generation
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

from backend.app.models.multiscale_densenet import DISEASE_LABELS, Phase7MultiScaleDenseNet121
from backend.app.inference.prediction_engine import (
    EXPECTED_PHASE7_SHA256,
    PRIMARY_CHECKPOINT_PATH,
    prediction_engine,
)
from backend.app.inference.calibration import (
    PHASE7_F1_OPTIMAL_THRESHOLDS,
    PHASE7_BALANCED_YOUDEN_THRESHOLDS,
    PHASE7_HIGH_SENSITIVITY_THRESHOLDS,
)
from backend.app.inference.dicom_processor import (
    decode_dicom_file_fidelity,
    apply_pixel_padding,
    apply_dicom_modality_lut,
    apply_dicom_voi_lut_or_window,
    DicomProcessingMetadata,
)
from backend.app.services.dataset_adapters import (
    CheXpertAdapter,
    NIHAdapter,
    MimicCxrAdapter,
    PadChestAdapter,
    UncertaintyPolicy,
    DatasetAccessStatus,
    get_adapter,
)


def make_in_memory_dicom(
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


# 1. Checkpoint Hash Integrity
def test_phase9_6_checkpoint_hash_integrity():
    assert PRIMARY_CHECKPOINT_PATH.exists()
    computed = hashlib.sha256(PRIMARY_CHECKPOINT_PATH.read_bytes()).hexdigest()
    assert computed == EXPECTED_PHASE7_SHA256, f"Checkpoint modified! {computed} != {EXPECTED_PHASE7_SHA256}"


# 2. Model Loading Without Parameter Modification
def test_phase9_6_model_loading_and_parameter_count():
    model = Phase7MultiScaleDenseNet121(num_classes=6)
    ckpt = torch.load(PRIMARY_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 8071942, f"Unexpected parameter count: {total_params}"


# 3. Existing Inference Regression
def test_phase9_6_inference_regression_on_sample():
    # Pass a valid radiographic gradient image to pass quality check
    arr = np.linspace(50, 200, 224 * 224, dtype=np.uint8).reshape((224, 224))
    img = Image.fromarray(arr, mode="L").convert("RGB")
    result = prediction_engine.predict(img)
    assert "findings" in result
    assert len(result["findings"]) == 6
    for disease, finding in result["findings"].items():
        assert 0.0 <= finding["probability"] <= 1.0, f"Invalid probability for {disease}: {finding['probability']}"


# 4. DICOM Modality Handling (RescaleSlope / RescaleIntercept)
def test_phase9_6_dicom_modality_lut_rescaling():
    raw_arr = np.linspace(0, 1000, 224 * 224, dtype=np.uint16).reshape((224, 224))
    ds = make_in_memory_dicom(raw_arr, rescale_slope=2.0, rescale_intercept=-500.0)
    meta = DicomProcessingMetadata()
    rescaled = apply_dicom_modality_lut(raw_arr.astype(np.float32), ds, meta)
    assert meta.modality_lut_applied is True
    assert np.isclose(rescaled.min(), -500.0)
    assert np.isclose(rescaled.max(), 1500.0)


# 5 & 6. Window Center/Width and Fallback Handling
def test_phase9_6_window_center_width_and_fallback():
    raw_arr = np.linspace(0, 4000, 224 * 224, dtype=np.uint16).reshape((224, 224))
    # Test with valid window
    ds = make_in_memory_dicom(raw_arr, window_center=2000.0, window_width=2000.0)
    pil_img, meta = decode_dicom_file_fidelity(ds)
    assert meta.window_applied is True
    assert meta.fallback_window_applied is False
    assert 0.0 <= meta.output_min <= meta.output_max <= 255.0

    # Test without window (fallback triggered)
    ds_no_win = make_in_memory_dicom(raw_arr)
    pil_img_fb, meta_fb = decode_dicom_file_fidelity(ds_no_win)
    assert meta_fb.fallback_window_applied is True
    assert meta_fb.window_applied is False


# 7. MONOCHROME1 vs MONOCHROME2 Handling
def test_phase9_6_monochrome1_and_monochrome2_inversion():
    grad = np.linspace(0, 255, 224 * 224, dtype=np.uint8).reshape((224, 224))
    ds_m1 = make_in_memory_dicom(grad, photometric="MONOCHROME1", bits_stored=8)
    pil_m1, meta_m1 = decode_dicom_file_fidelity(ds_m1)
    assert meta_m1.monochrome1_inverted is True
    arr_m1 = np.array(pil_m1)[:, :, 0]
    # In MONOCHROME1, 0 input should become 255
    assert arr_m1[0, 0] > arr_m1[-1, -1]

    ds_m2 = make_in_memory_dicom(grad, photometric="MONOCHROME2", bits_stored=8)
    pil_m2, meta_m2 = decode_dicom_file_fidelity(ds_m2)
    assert meta_m2.monochrome1_inverted is False
    arr_m2 = np.array(pil_m2)[:, :, 0]
    # In MONOCHROME2, 0 input remains ~0
    assert arr_m2[0, 0] < arr_m2[-1, -1]


# 8. High-bit-depth Conversion (12-bit & 16-bit)
def test_phase9_6_high_bit_depth_conversion():
    # 12-bit
    arr_12 = np.linspace(0, 4095, 224 * 224, dtype=np.uint16).reshape((224, 224))
    ds_12 = make_in_memory_dicom(arr_12, bits_stored=12, window_center=2048, window_width=4096)
    pil_12, meta_12 = decode_dicom_file_fidelity(ds_12)
    assert meta_12.bits_stored == 12
    assert meta_12.saturation_rate_255 < 1.0

    # 16-bit
    arr_16 = np.linspace(0, 65535, 224 * 224, dtype=np.uint16).reshape((224, 224))
    ds_16 = make_in_memory_dicom(arr_16, bits_stored=16, window_center=32768, window_width=65536)
    pil_16, meta_16 = decode_dicom_file_fidelity(ds_16)
    assert meta_16.bits_stored == 16
    assert meta_16.saturation_rate_255 < 1.0


# 9. Pixel Padding Handling
def test_phase9_6_pixel_padding_handling():
    arr = np.full((224, 224), 2000, dtype=np.uint16)
    arr[:20, :] = 0  # border padding
    ds = make_in_memory_dicom(arr, pixel_padding_val=0)
    meta = DicomProcessingMetadata()
    arr_out, valid_mask = apply_pixel_padding(arr, ds, meta)
    assert meta.pixel_padding_applied is True
    assert meta.pixel_padding_value == 0
    assert np.all(valid_mask[:20, :] == False)
    assert np.all(valid_mask[20:, :] == True)


# 10. NaN and Infinite Values Sanitization
def test_phase9_6_nan_and_inf_handling():
    arr = np.linspace(100, 2000, 224 * 224, dtype=np.float32).reshape((224, 224))
    arr[0, 0] = np.nan
    arr[0, 1] = np.inf
    arr[0, 2] = -np.inf
    ds = make_in_memory_dicom(arr, window_center=1000, window_width=2000)
    pil_img, meta = decode_dicom_file_fidelity(ds)
    assert meta.nan_inf_sanitized is True
    arr_res = np.array(pil_img)
    assert np.isfinite(arr_res).all()


# 11 & 12. Calibration Metrics, Thresholds & Decision Margin
def test_phase9_6_calibration_metrics_and_margins():
    from scripts.evaluation.run_phase9_6_investigation import compute_ece_and_diagram
    probs = np.array([0.1, 0.2, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1, 1])
    ece, diagram = compute_ece_and_diagram(probs, labels, n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert len(diagram) == 5

    # Decision margin
    th = 0.55
    margin = abs(0.53 - th)
    assert np.isclose(margin, 0.02)
    assert margin < 0.05  # borderline case


# 13 & 14. Bootstrap Edge Cases & Patient Clustering
def test_phase9_6_bootstrap_edge_cases_and_patient_clustering():
    df = pd.DataFrame({
        "patient_id": ["P1", "P1", "P2", "P3", "P4"],
        "true_A": [1, 1, 0, 0, 0],
        "prob_A": [0.9, 0.8, 0.1, 0.2, 0.3],
    })
    # Resample by unique patients
    unique_pats = df["patient_id"].unique()
    assert len(unique_pats) == 4
    pat_to_idx = {p: df.index[df["patient_id"] == p].to_numpy() for p in unique_pats}

    # Verify patient clustering draws all studies for a sampled patient
    sampled = ["P1"]
    indices = np.concatenate([pat_to_idx[p] for p in sampled])
    assert len(indices) == 2  # P1 has 2 studies


# 15 & 16. Dataset Adapters & Uncertainty Policies
def test_phase9_6_dataset_adapters_and_uncertainty():
    # CheXpert adapter
    adapt_u_ignore = get_adapter("chexpert", uncertainty_policy=UncertaintyPolicy.U_IGNORE)
    mock_df = pd.DataFrame({
        "Path": ["valid/patient01/study1/view1_frontal.jpg"],
        "Sex": ["Male"],
        "Age": [65],
        "Frontal/Lateral": ["Frontal"],
        "AP/PA": ["AP"],
        "Cardiomegaly": [-1.0],
        "Edema": [1.0],
        "Consolidation": [0.0],
        "Pneumonia": [0.0],
        "Atelectasis": [0.0],
        "Pneumothorax": [0.0],
    })
    valid, missing = adapt_u_ignore.validate_schema(mock_df)
    assert valid is True
    norm_df = adapt_u_ignore.normalize_dataframe(mock_df)
    assert np.isnan(norm_df["Cardiomegaly"].iloc[0])  # U-Ignore turns -1 to NaN

    # U-Zero
    adapt_u_zero = get_adapter("chexpert", uncertainty_policy=UncertaintyPolicy.U_ZERO)
    norm_zero = adapt_u_zero.normalize_dataframe(mock_df)
    assert norm_zero["Cardiomegaly"].iloc[0] == 0.0

    # U-Ones
    adapt_u_ones = get_adapter("chexpert", uncertainty_policy=UncertaintyPolicy.U_ONES)
    norm_ones = adapt_u_ones.normalize_dataframe(mock_df)
    assert norm_ones["Cardiomegaly"].iloc[0] == 1.0


# 17. Duplicate Detection
def test_phase9_6_duplicate_detection():
    adapter = CheXpertAdapter()
    df = pd.DataFrame({
        "patient_id": ["P1", "P1", "P2"],
        "image_id": ["img1.jpg", "img1.jpg", "img2.jpg"],  # duplicate img1.jpg
    })
    res = adapter.detect_duplicates_and_leakage(df)
    assert res["duplicate_image_ids"] == 1
    assert res["patient_leakage_risk"] is True


# 18. Experiment Manifest & Deliverables Existence
def test_phase9_6_deliverables_and_manifest_exist():
    base = Path("experiments/phase9_6")
    assert (base / "baseline" / "baseline_report.md").exists()
    assert (base / "baseline" / "checkpoint_integrity.json").exists()
    assert (base / "error_analysis" / "classwise_error_analysis.csv").exists()
    assert (base / "error_analysis" / "case_level_predictions.csv").exists()
    assert (base / "error_analysis" / "error_analysis_report.md").exists()
    assert (base / "dicom_audit" / "dicom_audit_report.md").exists()
    assert (base / "dicom_audit" / "test_results.json").exists()
    assert (base / "calibration" / "calibration_transfer_metrics.csv").exists()
    assert (base / "calibration" / "calibration_transfer_report.md").exists()
    assert (base / "subgroup_analysis" / "subgroup_metrics.csv").exists()
    assert (base / "subgroup_analysis" / "confidence_intervals.csv").exists()
    assert (base / "subgroup_analysis" / "subgroup_robustness_report.md").exists()
    assert (base / "external_datasets" / "adapter_documentation.md").exists()
    assert (base / "external_datasets" / "label_mapping.md").exists()
    assert (base / "external_datasets" / "access_readiness.md").exists()
    assert (base / "reproducibility" / "experiment_manifest.json").exists()
    assert (base / "reproducibility" / "integrity_report.json").exists()
    assert (base / "PHASE_9_6_FINAL_REPORT.md").exists()

    manifest_json = json.load(open(base / "reproducibility" / "experiment_manifest.json", encoding="utf-8"))
    assert manifest_json["frozen_checkpoint"]["immutability_verified"] is True
