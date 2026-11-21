"""
LungVision AI — Phase 9.6 DICOM Fidelity and Image Processing Pipeline.

Provides rigorous, clinical-grade medical image decoding conforming to DICOM Part 3
and Part 4 display standards:
1. Safe pixel decoding across 8-bit, 12-bit, 16-bit, and signed int16 representations.
2. Pixel padding masking and boundary preservation (tags 0028,0120 & 0028,0121).
3. Modality LUT (0028,3000) and Rescale Slope/Intercept (0028,1052/1053) application.
4. VOI LUT Sequence (0028,3010) application.
5. Linear Window Center/Width (0028,1050/1051) transformation with multi-window support.
6. Robust percentile fallback windowing when window metadata is absent.
7. MONOCHROME1 photometric interpretation inversion to radiological standard.
8. Sanitization of NaN, infinite, and zero-contrast constant arrays.
9. Transformation tracking and metadata provenance preservation.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

try:
    import pydicom
    from pydicom.dataset import Dataset, FileDataset
    _PYDICOM_AVAILABLE = True
except ImportError:
    _PYDICOM_AVAILABLE = False
    pydicom = None

logger = logging.getLogger(__name__)


class DicomProcessingMetadata:
    """Records full provenance of DICOM transformations applied during decoding."""

    def __init__(self):
        self.photometric_interpretation: str = "UNKNOWN"
        self.bits_stored: int = 8
        self.bits_allocated: int = 8
        self.pixel_representation: int = 0  # 0 = unsigned, 1 = signed
        self.modality_lut_applied: bool = False
        self.voi_lut_applied: bool = False
        self.window_applied: bool = False
        self.window_center: Optional[float] = None
        self.window_width: Optional[float] = None
        self.multi_window_detected: bool = False
        self.window_index_selected: int = 0
        self.fallback_window_applied: bool = False
        self.pixel_padding_applied: bool = False
        self.pixel_padding_value: Optional[int] = None
        self.monochrome1_inverted: bool = False
        self.nan_inf_sanitized: bool = False
        self.zero_contrast_detected: bool = False
        self.input_shape: Tuple[int, ...] = ()
        self.input_dtype: str = ""
        self.input_min: float = 0.0
        self.input_max: float = 0.0
        self.output_min: float = 0.0
        self.output_max: float = 255.0
        self.output_mean: float = 0.0
        self.output_std: float = 0.0
        self.saturation_rate_255: float = 0.0
        self.blackout_rate_0: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


def apply_pixel_padding(arr: np.ndarray, ds: Any, meta: DicomProcessingMetadata) -> Tuple[np.ndarray, np.ndarray]:
    """
    Identifies and masks pixels designated by PixelPaddingValue (0028,0120)
    and PixelPaddingRangeLimit (0028,0121).

    Returns:
        (processed_arr, valid_mask): Valid mask is True for genuine clinical pixels,
        False for padded background borders.
    """
    pad_val = getattr(ds, "PixelPaddingValue", None)
    if pad_val is None:
        return arr, np.ones(arr.shape, dtype=bool)

    pad_limit = getattr(ds, "PixelPaddingRangeLimit", None)
    meta.pixel_padding_applied = True
    meta.pixel_padding_value = int(pad_val)

    if pad_limit is not None:
        low = min(int(pad_val), int(pad_limit))
        high = max(int(pad_val), int(pad_limit))
        valid_mask = (arr < low) | (arr > high)
    else:
        valid_mask = arr != pad_val

    return arr, valid_mask


def apply_dicom_modality_lut(arr: np.ndarray, ds: Any, meta: DicomProcessingMetadata) -> np.ndarray:
    """
    Applies DICOM Modality LUT Sequence or Rescale Slope/Intercept (PS 3.3 C.11.1).
    """
    if _PYDICOM_AVAILABLE and pydicom is not None:
        try:
            from pydicom.pixel_data_handlers.util import apply_modality_lut
            res = apply_modality_lut(arr, ds)
            meta.modality_lut_applied = True
            return res.astype(np.float32)
        except Exception as e:
            logger.debug(f"pydicom apply_modality_lut failed, falling back to tags: {e}")

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    if slope != 1.0 or intercept != 0.0:
        meta.modality_lut_applied = True
        return arr * slope + intercept

    return arr


def apply_dicom_voi_lut_or_window(
    arr: np.ndarray,
    ds: Any,
    valid_mask: np.ndarray,
    meta: DicomProcessingMetadata
) -> np.ndarray:
    """
    Applies DICOM VOI LUT Sequence or Window Center/Width (PS 3.3 C.11.2).
    If both are absent, executes clinical percentile fallback windowing.
    """
    # 1. Try VOI LUT Sequence
    if hasattr(ds, "VOILUTSequence") and len(ds.VOILUTSequence) > 0:
        if _PYDICOM_AVAILABLE and pydicom is not None:
            try:
                from pydicom.pixel_data_handlers.util import apply_voi_lut
                res = apply_voi_lut(arr, ds)
                meta.voi_lut_applied = True
                return res.astype(np.float32)
            except Exception as e:
                logger.debug(f"apply_voi_lut failed: {e}")

    # 2. Try WindowCenter & WindowWidth
    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)

    if wc is not None and ww is not None:
        if isinstance(wc, (list, tuple)) or hasattr(wc, "__getitem__"):
            meta.multi_window_detected = True
            wc_val = float(wc[0])
        else:
            wc_val = float(wc)

        if isinstance(ww, (list, tuple)) or hasattr(ww, "__getitem__"):
            meta.multi_window_detected = True
            ww_val = float(ww[0])
        else:
            ww_val = float(ww)

        if ww_val > 0.0:
            meta.window_applied = True
            meta.window_center = wc_val
            meta.window_width = ww_val

            # Standard DICOM linear VOI windowing equation (PS 3.3 C.11.2.1.2)
            # y = ((x - (c - 0.5)) / (w - 1) + 0.5) * 255
            w_minus_1 = max(ww_val - 1.0, 1e-4)
            c_minus_05 = wc_val - 0.5
            windowed = ((arr - c_minus_05) / w_minus_1 + 0.5) * 255.0
            return np.clip(windowed, 0.0, 255.0)

    # 3. Documented Fallback Strategy: Percentile Windowing (0.5th to 99.5th percentiles of valid pixels)
    meta.fallback_window_applied = True
    valid_pixels = arr[valid_mask] if np.any(valid_mask) else arr.flatten()

    if len(valid_pixels) == 0 or np.all(valid_pixels == valid_pixels[0]):
        meta.zero_contrast_detected = True
        return np.zeros_like(arr, dtype=np.float32)

    p_low = float(np.percentile(valid_pixels, 0.5))
    p_high = float(np.percentile(valid_pixels, 99.5))

    if p_high > p_low:
        windowed = ((arr - p_low) / (p_high - p_low)) * 255.0
        return np.clip(windowed, 0.0, 255.0)
    else:
        return np.zeros_like(arr, dtype=np.float32)


def decode_dicom_file_fidelity(
    dicom_input: Union[bytes, io.BytesIO, str, Path],
) -> Tuple[Image.Image, DicomProcessingMetadata]:
    """
    Fidelity-compliant DICOM decoder adhering to DICOM PS 3.3 display pipeline.

    Returns:
        (pil_image_rgb, metadata_object)
    """
    if not _PYDICOM_AVAILABLE or pydicom is None:
        raise RuntimeError("pydicom is required for DICOM fidelity decoding.")

    meta = DicomProcessingMetadata()

    if _PYDICOM_AVAILABLE and pydicom is not None and isinstance(dicom_input, (Dataset, FileDataset)):
        ds = dicom_input
    elif isinstance(dicom_input, (str, Path)):
        ds = pydicom.dcmread(str(dicom_input), force=True)
    elif isinstance(dicom_input, bytes):
        ds = pydicom.dcmread(io.BytesIO(dicom_input), force=True)
    elif isinstance(dicom_input, io.BytesIO):
        dicom_input.seek(0)
        ds = pydicom.dcmread(dicom_input, force=True)
    else:
        raise TypeError(f"Unsupported DICOM input type: {type(dicom_input)}")

    # Record acquisition attributes
    meta.photometric_interpretation = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).strip()
    meta.bits_stored = int(getattr(ds, "BitsStored", 8))
    meta.bits_allocated = int(getattr(ds, "BitsAllocated", 8))
    meta.pixel_representation = int(getattr(ds, "PixelRepresentation", 0))

    raw_arr = ds.pixel_array
    meta.input_shape = tuple(raw_arr.shape)
    meta.input_dtype = str(raw_arr.dtype)
    meta.input_min = float(raw_arr.min())
    meta.input_max = float(raw_arr.max())

    arr = raw_arr.astype(np.float32)

    # Sanitize NaN/Inf
    if np.isnan(arr).any() or np.isinf(arr).any():
        meta.nan_inf_sanitized = True
        arr = np.nan_to_num(arr, nan=0.0, posinf=float(meta.input_max or 255.0), neginf=0.0)

    # 1. Pixel Padding Handling
    arr, valid_mask = apply_pixel_padding(arr, ds, meta)

    # 2. Modality LUT (Rescale Slope & Intercept)
    arr = apply_dicom_modality_lut(arr, ds, meta)

    # 3. VOI LUT or Windowing
    arr = apply_dicom_voi_lut_or_window(arr, ds, valid_mask, meta)

    # Ensure array is in [0, 255] and strictly finite
    arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 255.0)

    # 4. Photometric Interpretation (MONOCHROME1 Inversion)
    if meta.photometric_interpretation == "MONOCHROME1":
        arr = 255.0 - arr
        meta.monochrome1_inverted = True

    # Compute output metrics
    meta.output_min = float(arr.min())
    meta.output_max = float(arr.max())
    meta.output_mean = round(float(np.mean(arr)), 2)
    meta.output_std = round(float(np.std(arr)), 2)
    total_px = arr.size
    meta.saturation_rate_255 = round(float(np.sum(arr >= 254.5) / total_px * 100.0), 2)
    meta.blackout_rate_0 = round(float(np.sum(arr <= 0.5) / total_px * 100.0), 2)

    uint8_arr = arr.astype(np.uint8)
    if uint8_arr.ndim == 2:
        pil_img = Image.fromarray(uint8_arr, mode="L").convert("RGB")
    elif uint8_arr.ndim == 3:
        if uint8_arr.shape[2] == 1:
            pil_img = Image.fromarray(uint8_arr[:, :, 0], mode="L").convert("RGB")
        elif uint8_arr.shape[2] in (3, 4):
            pil_img = Image.fromarray(uint8_arr[:, :, :3], mode="RGB")
        else:
            # Multi-frame (frames, H, W)
            pil_img = Image.fromarray(uint8_arr[0], mode="L").convert("RGB")
    else:
        raise ValueError(f"Unsupported array dimension: {uint8_arr.ndim}")

    pil_img._dicom_meta = meta.to_dict()
    pil_img._dicom_photometric = meta.photometric_interpretation
    pil_img._monochrome1_inverted = meta.monochrome1_inverted
    return pil_img, meta
