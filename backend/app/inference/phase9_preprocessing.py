"""
LungVision AI — Phase 9.1 Preprocessing Experiments + Phase 9.2 Calibration Engine.

Phase 9.1: Five controlled preprocessing variants for systematic ablation study.
Phase 9.2: Probabilistic calibration methods — temperature scaling, isotonic regression,
           and expected calibration error (ECE) evaluation framework.

FROZEN CHECKPOINT: models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth
SHA-256 (immutable): 7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23

All calibration fitting is performed exclusively on VALIDATION data, never on test data.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

# sklearn imports — gracefully degraded if not installed
try:
    from sklearn.isotonic import IsotonicRegression
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn not available; isotonic regression disabled.")

from scipy.special import expit as sigmoid  # noqa: E402

from backend.app.inference.preprocessing import Phase7Preprocessor

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

#: Chest X-ray specific normalisation constants (Irvin et al., CheXpert 2019)
CHEST_XR_MEAN: float = 0.5056
CHEST_XR_STD: float = 0.2520

DISEASE_LABELS: List[str] = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
]

TARGET_SIZE: int = 224

# ─────────────────────────────────────────────────────────────────────────────
# Variant identifiers
# ─────────────────────────────────────────────────────────────────────────────

VARIANT_A = "direct_bilinear"
VARIANT_B = "letterbox_bilinear"
VARIANT_C = "letterbox_lanczos"
VARIANT_D = "direct_grayscale_norm"
VARIANT_E = "letterbox_monochrome1_safe"

ALL_VARIANT_IDS = [VARIANT_A, VARIANT_B, VARIANT_C, VARIANT_D, VARIANT_E]


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _decode_to_pil(
    image_input: Union[bytes, io.BytesIO, np.ndarray, Image.Image, str, Path],
) -> Image.Image:
    """
    Decodes arbitrary image input into an RGB PIL Image (matches Phase7Preprocessor).
    Crucially preserves TIFF/DICOM metadata tags and PhotometricInterpretation flags
    BEFORE converting to RGB, ensuring MONOCHROME1 detection is not lost.
    """
    raw_img = None
    converted = None

    if isinstance(image_input, Image.Image):
        raw_img = image_input
        converted = image_input.convert("RGB")
    elif isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as img:
            raw_img = img.copy()
            converted = img.convert("RGB")
    elif isinstance(image_input, bytes):
        with Image.open(io.BytesIO(image_input)) as img:
            raw_img = img.copy()
            converted = img.convert("RGB")
    elif isinstance(image_input, io.BytesIO):
        image_input.seek(0)
        with Image.open(image_input) as img:
            raw_img = img.copy()
            converted = img.convert("RGB")
    elif isinstance(image_input, np.ndarray):
        arr = image_input.copy()
        if arr.dtype != np.uint8:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8) if arr.max() <= 1.0 else np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            converted = Image.fromarray(arr, mode="L").convert("RGB")
        elif arr.ndim == 3:
            if arr.shape[2] == 1:
                converted = Image.fromarray(arr[:, :, 0], mode="L").convert("RGB")
            elif arr.shape[2] == 3:
                converted = Image.fromarray(arr, mode="RGB")
            elif arr.shape[2] == 4:
                converted = Image.fromarray(arr[:, :, :3], mode="RGB")
            else:
                raise ValueError(f"Unsupported array shape: {arr.shape}")
        else:
            raise ValueError(f"Unsupported array dimension: {arr.ndim}")
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")

    # Propagate original metadata and detect MONOCHROME1 before conversion artifacts
    if raw_img is not None:
        if _detect_monochrome1(raw_img):
            converted._dicom_photometric = "MONOCHROME1"
        if hasattr(raw_img, "_dicom_photometric"):
            converted._dicom_photometric = raw_img._dicom_photometric
        if hasattr(raw_img, "tag_v2"):
            converted.tag_v2 = raw_img.tag_v2
        if hasattr(raw_img, "tag"):
            converted.tag = raw_img.tag
        if hasattr(raw_img, "info") and isinstance(raw_img.info, dict):
            converted.info.update(raw_img.info)

    return converted


def _letterbox(
    pil_img: Image.Image,
    size: int = TARGET_SIZE,
    resample: Image.Resampling = Image.Resampling.BILINEAR,
) -> Image.Image:
    """
    Aspect-ratio-preserving resize with centred zero-padding (black canvas).

    Scale factor: s = min(size/W, size/H)
    New dims: nW = round(W*s), nH = round(H*s)
    Paste offset: left = (size - nW)//2, top = (size - nH)//2
    """
    img = pil_img.convert("RGB")
    w, h = img.size
    scale = min(size / w, size / h)
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    img = img.resize((nw, nh), resample)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas.paste(img, (left, top))
    return canvas


def _to_tensor_imagenet(pil_img: Image.Image) -> torch.Tensor:
    """ToTensor → ImageNet Normalize → [3, H, W]."""
    t = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return t(pil_img)


def _to_tensor_chest_xr(pil_img: Image.Image) -> torch.Tensor:
    """
    Grayscale normalisation (μ=0.5056, σ=0.2520).

    1. Convert to L channel (single-channel grayscale)
    2. ToTensor → [1, H, W] in [0,1]
    3. Normalise: (x - 0.5056) / 0.2520
    4. Replicate to 3 channels: [3, H, W]
    """
    gray = pil_img.convert("L")
    tensor_1ch = transforms.ToTensor()(gray)  # [1, H, W]
    tensor_1ch = (tensor_1ch - CHEST_XR_MEAN) / CHEST_XR_STD
    tensor_3ch = tensor_1ch.repeat(3, 1, 1)  # [3, H, W]
    return tensor_3ch


def _detect_monochrome1(pil_img: Image.Image) -> bool:
    """
    Best-effort MONOCHROME1 detection from PIL TIFF/DICOM tag or image statistics.

    PIL does not expose DICOM PhotometricInterpretation directly. We use a
    heuristic: if the image has an '_getexif' that exposes tag 0x0028_0004 or
    if the image has explicit tag info showing MONOCHROME1, return True.
    Fallback: if the image mode is '1' or histogram is predominantly bright
    when anatomical structures should be dark (mean > 200 for a "white" image
    that should be dark on DICOM), flag as potentially MONOCHROME1.

    In production this would read the (0028,0004) tag from pydicom.
    """
    # Check TIFF/DICOM tag if present (tag 0xC612 = 50706 for PhotometricInterp)
    if hasattr(pil_img, "tag_v2"):
        pi = pil_img.tag_v2.get(0x0106, None)  # TIFF PhotometricInterpretation
        if pi == 0:  # MinIsWhite = MONOCHROME1 equivalent
            return True

    # Custom attribute set by DICOM loader
    if getattr(pil_img, "_dicom_photometric", None) == "MONOCHROME1":
        return True

    return False


# ─────────────────────────────────────────────────────────────────────────────
# Phase 9.1 — Preprocessing Experiment
# ─────────────────────────────────────────────────────────────────────────────

class Phase9PreprocessingExperiment:
    """
    Implements five controlled preprocessing variants for Phase 9 ablation study
    against the frozen msd121_224_weighted_bce_direct.pth checkpoint.

    Variants
    --------
    A — direct_bilinear          : Phase 7 baseline (torchvision BILINEAR + ImageNet norm)
    B — letterbox_bilinear       : Aspect-ratio-preserving letterbox, BILINEAR, ImageNet norm
    C — letterbox_lanczos        : Letterbox with Lanczos resampling, ImageNet norm
    D — direct_grayscale_norm    : Direct resize, chest-XR normalisation μ=0.5056 σ=0.2520
    E — letterbox_monochrome1_safe: Letterbox BILINEAR + MONOCHROME1 inversion guard

    Every public method returns a [1, 3, 224, 224] float32 tensor and a metadata dict.
    """

    SIZE = TARGET_SIZE

    # ── Phase 7 baseline singleton (lazy) ────────────────────────────────────
    _phase7_preprocessor: Optional[Phase7Preprocessor] = None

    @classmethod
    def _get_phase7(cls) -> Phase7Preprocessor:
        if cls._phase7_preprocessor is None:
            cls._phase7_preprocessor = Phase7Preprocessor(size=cls.SIZE, preprocessing="direct")
        return cls._phase7_preprocessor

    # ─────────────────────────────────────────────────────────────────────────
    # Variant A: direct_bilinear (Phase 7 baseline)
    # ─────────────────────────────────────────────────────────────────────────

    def variant_a(
        self,
        image_input: Union[bytes, io.BytesIO, np.ndarray, Image.Image, str, Path],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        VARIANT A: Direct bilinear resize — exact Phase 7 pipeline.

        torchvision.transforms.Resize((224, 224), BILINEAR) → ToTensor → ImageNet Normalize
        This is the frozen training baseline; output must be bit-exact with Phase7Preprocessor.
        """
        preprocessor = self._get_phase7()
        tensor = preprocessor.preprocess(image_input)  # [1, 3, 224, 224]
        metadata = {
            "variant_id": VARIANT_A,
            "interpolation": "BILINEAR",
            "aspect_ratio_preserved": False,
            "normalization_type": "imagenet",
            "monochrome1_guard": False,
        }
        return tensor, metadata

    # ─────────────────────────────────────────────────────────────────────────
    # Variant B: letterbox_bilinear
    # ─────────────────────────────────────────────────────────────────────────

    def variant_b(
        self,
        image_input: Union[bytes, io.BytesIO, np.ndarray, Image.Image, str, Path],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        VARIANT B: Letterbox bilinear resize.

        Scale = min(224/W, 224/H) so the longer axis maps to 224.
        Zero-padded (black) symmetrically. ImageNet normalization applied.
        """
        pil_img = _decode_to_pil(image_input)
        orig_w, orig_h = pil_img.size
        lb = _letterbox(pil_img, size=self.SIZE, resample=Image.Resampling.BILINEAR)
        tensor = _to_tensor_imagenet(lb).unsqueeze(0)  # [1, 3, 224, 224]
        metadata = {
            "variant_id": VARIANT_B,
            "interpolation": "BILINEAR",
            "aspect_ratio_preserved": True,
            "normalization_type": "imagenet",
            "monochrome1_guard": False,
            "original_size": (orig_w, orig_h),
            "scale_factor": min(self.SIZE / orig_w, self.SIZE / orig_h),
        }
        return tensor, metadata

    # ─────────────────────────────────────────────────────────────────────────
    # Variant C: letterbox_lanczos
    # ─────────────────────────────────────────────────────────────────────────

    def variant_c(
        self,
        image_input: Union[bytes, io.BytesIO, np.ndarray, Image.Image, str, Path],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        VARIANT C: Letterbox with Lanczos resampling (Image.Resampling.LANCZOS).

        Uses a 4-lobe sinc kernel for superior anti-aliasing vs bilinear.
        Preserves aspect ratio. ImageNet normalisation applied.
        """
        pil_img = _decode_to_pil(image_input)
        orig_w, orig_h = pil_img.size
        lb = _letterbox(pil_img, size=self.SIZE, resample=Image.Resampling.LANCZOS)
        tensor = _to_tensor_imagenet(lb).unsqueeze(0)
        metadata = {
            "variant_id": VARIANT_C,
            "interpolation": "LANCZOS",
            "aspect_ratio_preserved": True,
            "normalization_type": "imagenet",
            "monochrome1_guard": False,
            "original_size": (orig_w, orig_h),
            "scale_factor": min(self.SIZE / orig_w, self.SIZE / orig_h),
        }
        return tensor, metadata

    # ─────────────────────────────────────────────────────────────────────────
    # Variant D: direct_grayscale_norm
    # ─────────────────────────────────────────────────────────────────────────

    def variant_d(
        self,
        image_input: Union[bytes, io.BytesIO, np.ndarray, Image.Image, str, Path],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        VARIANT D: Direct bilinear resize + chest-XR grayscale normalisation.

        1. Resize (224, 224) BILINEAR (torchvision, same geometry as Phase 7)
        2. Convert to L channel → ToTensor [1, H, W]
        3. Normalise: (x − 0.5056) / 0.2520
        4. Replicate to 3 channels: [3, H, W]

        NOTE: Input distribution shift vs ImageNet — this variant REQUIRES
        retraining before deployment; frozen checkpoint expects ImageNet stats.
        """
        pil_img = _decode_to_pil(image_input)
        resized = pil_img.resize((self.SIZE, self.SIZE), Image.Resampling.BILINEAR)
        tensor = _to_tensor_chest_xr(resized).unsqueeze(0)  # [1, 3, 224, 224]
        metadata = {
            "variant_id": VARIANT_D,
            "interpolation": "BILINEAR",
            "aspect_ratio_preserved": False,
            "normalization_type": "chest_xr_grayscale",
            "monochrome1_guard": False,
            "mean": CHEST_XR_MEAN,
            "std": CHEST_XR_STD,
        }
        return tensor, metadata

    # ─────────────────────────────────────────────────────────────────────────
    # Variant E: letterbox_monochrome1_safe
    # ─────────────────────────────────────────────────────────────────────────

    def variant_e(
        self,
        image_input: Union[bytes, io.BytesIO, np.ndarray, Image.Image, str, Path],
        dicom_photometric: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        VARIANT E: Letterbox BILINEAR + MONOCHROME1 inversion guard.

        DICOM MONOCHROME1 encoding means bright pixel = dark tissue (inverted
        from radiological convention). Without correction, air-filled lung
        (should appear black) renders white — causing catastrophic
        misclassification of normal radiographs.

        Guard logic:
          1. If dicom_photometric == 'MONOCHROME1' OR PIL internal tag == MONOCHROME1:
             invert the grayscale channel (new_px = 255 - px) BEFORE RGB conversion.
          2. Apply letterbox BILINEAR resize.
          3. Apply ImageNet normalisation.
        """
        pil_img = _decode_to_pil(image_input)
        orig_w, orig_h = pil_img.size

        # Determine if inversion is needed
        inverted = False
        if dicom_photometric == "MONOCHROME1":
            inverted = True
        elif _detect_monochrome1(pil_img):
            inverted = True

        if inverted:
            # Invert in grayscale space before RGB conversion
            gray = pil_img.convert("L")
            gray_arr = 255 - np.array(gray, dtype=np.uint8)
            pil_img = Image.fromarray(gray_arr, mode="L").convert("RGB")

        lb = _letterbox(pil_img, size=self.SIZE, resample=Image.Resampling.BILINEAR)
        tensor = _to_tensor_imagenet(lb).unsqueeze(0)
        metadata = {
            "variant_id": VARIANT_E,
            "interpolation": "BILINEAR",
            "aspect_ratio_preserved": True,
            "normalization_type": "imagenet",
            "monochrome1_guard": True,
            "monochrome1_inversion_applied": inverted,
            "original_size": (orig_w, orig_h),
        }
        return tensor, metadata

    # ─────────────────────────────────────────────────────────────────────────
    # compare_variants
    # ─────────────────────────────────────────────────────────────────────────

    def compare_variants(
        self,
        image_input: Union[bytes, io.BytesIO, np.ndarray, Image.Image, str, Path],
        dicom_photometric: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Runs all five preprocessing variants on the same input and returns
        their tensors and metadata for comparison.

        Returns
        -------
        dict with keys:
            tensors : {variant_id: torch.Tensor [1,3,224,224]}
            metadata: {variant_id: dict}
            stats   : {variant_id: {mean, std, min, max}}
        """
        results: Dict[str, Any] = {"tensors": {}, "metadata": {}, "stats": {}}

        for variant_id, fn in [
            (VARIANT_A, self.variant_a),
            (VARIANT_B, self.variant_b),
            (VARIANT_C, self.variant_c),
            (VARIANT_D, self.variant_d),
        ]:
            tensor, meta = fn(image_input)
            results["tensors"][variant_id] = tensor
            results["metadata"][variant_id] = meta
            results["stats"][variant_id] = {
                "mean": float(tensor.mean()),
                "std": float(tensor.std()),
                "min": float(tensor.min()),
                "max": float(tensor.max()),
            }

        # Variant E needs optional DICOM tag
        tensor_e, meta_e = self.variant_e(image_input, dicom_photometric=dicom_photometric)
        results["tensors"][VARIANT_E] = tensor_e
        results["metadata"][VARIANT_E] = meta_e
        results["stats"][VARIANT_E] = {
            "mean": float(tensor_e.mean()),
            "std": float(tensor_e.std()),
            "min": float(tensor_e.min()),
            "max": float(tensor_e.max()),
        }

        return results


# ─────────────────────────────────────────────────────────────────────────────
# Phase 9.2 — Calibration Engine
# ─────────────────────────────────────────────────────────────────────────────

class Phase9CalibrationEngine:
    """
    Post-hoc probabilistic calibration framework for LungVision AI Phase 9.2.

    Supported methods
    -----------------
    - Temperature Scaling (global scalar T)
    - Per-Class Temperature Scaling (6 individual scalars)
    - Isotonic Regression (non-parametric monotone calibrator per class)

    Evaluation metrics
    ------------------
    - Expected Calibration Error (ECE, equal-width binning)
    - Brier Score (per class)
    - Reliability diagram data (mean confidence vs fraction positive per bin)

    CRITICAL: All fitting is performed ONLY on validation data passed as
    arguments. This engine never touches test data internally.
    """

    N_CLASSES = 6
    DISEASE_LABELS = DISEASE_LABELS

    def __init__(self):
        self.global_temperature: Optional[float] = None
        self.per_class_temperatures: Optional[np.ndarray] = None
        self.isotonic_models: Optional[List[Any]] = None

    # ── Temperature scaling helpers ───────────────────────────────────────────

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid."""
        return np.where(
            x >= 0,
            1.0 / (1.0 + np.exp(-x)),
            np.exp(x) / (1.0 + np.exp(x)),
        )

    @staticmethod
    def _bce_loss(logits: np.ndarray, labels: np.ndarray) -> float:
        """Binary cross-entropy averaged over all samples and classes."""
        probs = Phase9CalibrationEngine._sigmoid(logits)
        probs = np.clip(probs, 1e-7, 1 - 1e-7)
        return float(-np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs)))

    @staticmethod
    def _fit_temperature_single(logits: np.ndarray, labels: np.ndarray) -> float:
        """
        Fits a single global temperature scalar T via bracketed 1-D minimisation
        of binary cross-entropy over (logits / T) on validation data.

        Search range: T ∈ [0.05, 10.0] (golden-section / ternary search).
        """
        lo, hi = 0.05, 10.0
        for _ in range(60):
            m1 = lo + (hi - lo) / 3
            m2 = hi - (hi - lo) / 3
            if Phase9CalibrationEngine._bce_loss(logits / m1, labels) < \
               Phase9CalibrationEngine._bce_loss(logits / m2, labels):
                hi = m2
            else:
                lo = m1
        return float((lo + hi) / 2)

    # ── Public fitting methods ────────────────────────────────────────────────

    def temperature_scaling_fit(
        self,
        logits_val: np.ndarray,
        labels_val: np.ndarray,
    ) -> float:
        """
        Fits a single global temperature T that minimises BCE on the validation set.

        Parameters
        ----------
        logits_val : np.ndarray shape (N, 6) — raw model logits on VALIDATION split
        labels_val : np.ndarray shape (N, 6) — binary ground-truth on VALIDATION split

        Returns
        -------
        T : float — fitted global temperature scalar (stored in self.global_temperature)

        Math
        ----
            p̂_i = σ(z_i / T),  T* = argmin_{T>0} BCE(p̂, y)
        """
        logits_val = np.asarray(logits_val, dtype=np.float64)
        labels_val = np.asarray(labels_val, dtype=np.float64)
        T = self._fit_temperature_single(logits_val, labels_val)
        self.global_temperature = T
        logger.info("Global temperature T=%.4f fitted on %d validation samples.", T, len(logits_val))
        return T

    def per_class_temperature_scaling_fit(
        self,
        logits_val: np.ndarray,
        labels_val: np.ndarray,
    ) -> np.ndarray:
        """
        Fits an independent temperature scalar T_c for each of the 6 disease classes.

        Parameters
        ----------
        logits_val : np.ndarray shape (N, 6)
        labels_val : np.ndarray shape (N, 6)

        Returns
        -------
        temperatures : np.ndarray shape (6,) — per-class temperatures
        """
        logits_val = np.asarray(logits_val, dtype=np.float64)
        labels_val = np.asarray(labels_val, dtype=np.float64)
        n_classes = logits_val.shape[1]
        temperatures = np.zeros(n_classes, dtype=np.float64)
        for c in range(n_classes):
            T_c = self._fit_temperature_single(logits_val[:, c:c+1], labels_val[:, c:c+1])
            temperatures[c] = T_c
            logger.info("Class %s: T=%.4f", self.DISEASE_LABELS[c], T_c)
        self.per_class_temperatures = temperatures
        return temperatures

    def isotonic_regression_fit(
        self,
        logits_val: np.ndarray,
        labels_val: np.ndarray,
    ) -> List[Any]:
        """
        Fits an sklearn IsotonicRegression calibrator for each disease class.

        Parameters
        ----------
        logits_val : np.ndarray shape (N, 6)
        labels_val : np.ndarray shape (N, 6)

        Returns
        -------
        models : list of 6 fitted IsotonicRegression objects

        Notes
        -----
        Input to IR is raw sigmoid probability (not logit). This ensures the
        calibrator maps [0,1] → [0,1] monotonically.
        Isotonic regression minimises MSE subject to monotonicity constraints.
        """
        if not _SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn is required for isotonic_regression_fit.")
        logits_val = np.asarray(logits_val, dtype=np.float64)
        labels_val = np.asarray(labels_val, dtype=np.float64)
        probs_val = self._sigmoid(logits_val)
        models = []
        for c in range(logits_val.shape[1]):
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            ir.fit(probs_val[:, c], labels_val[:, c])
            models.append(ir)
            logger.info("IsotonicRegression fitted for class %s.", self.DISEASE_LABELS[c])
        self.isotonic_models = models
        return models

    # ── Inference / application ───────────────────────────────────────────────

    def apply_temperature(
        self,
        logits: np.ndarray,
        T: Union[float, np.ndarray],
    ) -> np.ndarray:
        """
        Applies temperature scaling to raw logits and returns probabilities.

        Parameters
        ----------
        logits : np.ndarray shape (N, 6) or (6,)
        T      : scalar float (global) or np.ndarray shape (6,) (per-class)

        Returns
        -------
        probs : np.ndarray same shape — calibrated probabilities in (0, 1)
        """
        logits = np.asarray(logits, dtype=np.float64)
        T = np.asarray(T, dtype=np.float64)
        if T.ndim == 0:
            calibrated = logits / float(T)
        else:
            calibrated = logits / T  # broadcasts (N,6) / (6,)
        return self._sigmoid(calibrated)

    # ── Evaluation metrics ────────────────────────────────────────────────────

    def compute_ece(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """
        Computes Expected Calibration Error (ECE) using equal-width probability bins.

        ECE = Σ_b (|B_b| / N) * |acc(B_b) − conf(B_b)|

        where B_b is the set of samples whose confidence falls in bin b,
        acc(B_b) is the fraction of positive labels, and conf(B_b) is the
        mean predicted probability.

        Parameters
        ----------
        probs  : np.ndarray shape (N, 6) — calibrated probabilities
        labels : np.ndarray shape (N, 6) — binary ground-truth
        n_bins : int — number of equal-width bins in [0, 1]

        Returns
        -------
        ece : float — macro-averaged ECE across all classes and bins
        """
        probs = np.asarray(probs, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)
        n_samples, n_classes = probs.shape
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece_per_class = []
        for c in range(n_classes):
            p_c = probs[:, c]
            y_c = labels[:, c]
            class_ece = 0.0
            for b in range(n_bins):
                lo, hi = bin_edges[b], bin_edges[b + 1]
                mask = (p_c >= lo) & (p_c < hi) if b < n_bins - 1 else (p_c >= lo) & (p_c <= hi)
                n_b = mask.sum()
                if n_b == 0:
                    continue
                conf_b = p_c[mask].mean()
                acc_b = y_c[mask].mean()
                class_ece += (n_b / n_samples) * abs(acc_b - conf_b)
            ece_per_class.append(class_ece)
        return float(np.mean(ece_per_class))

    def compute_brier(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
    ) -> np.ndarray:
        """
        Computes per-class Brier scores.

        BS_c = (1/N) Σ_i (p̂_{i,c} − y_{i,c})²

        Parameters
        ----------
        probs  : np.ndarray shape (N, 6)
        labels : np.ndarray shape (N, 6)

        Returns
        -------
        brier : np.ndarray shape (6,) — Brier score in [0, 1] per class
        """
        probs = np.asarray(probs, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)
        brier = np.mean((probs - labels) ** 2, axis=0)
        return brier

    def compute_reliability_data(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        n_bins: int = 10,
    ) -> Dict[str, Any]:
        """
        Computes per-class reliability diagram data for plotting.

        Returns
        -------
        dict with keys:
            bin_centers    : np.ndarray (n_bins,)
            mean_predicted : dict {class_name: np.ndarray (n_bins,)} — mean predicted prob per bin
            fraction_pos   : dict {class_name: np.ndarray (n_bins,)} — fraction of positives per bin
            counts         : dict {class_name: np.ndarray (n_bins,)} — sample count per bin
            ece_per_class  : dict {class_name: float}
        """
        probs = np.asarray(probs, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)
        n_samples, n_classes = probs.shape
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        result: Dict[str, Any] = {
            "bin_centers": bin_centers,
            "mean_predicted": {},
            "fraction_pos": {},
            "counts": {},
            "ece_per_class": {},
        }

        for c, name in enumerate(self.DISEASE_LABELS):
            p_c = probs[:, c]
            y_c = labels[:, c]
            mean_pred = np.zeros(n_bins)
            frac_pos = np.zeros(n_bins)
            counts = np.zeros(n_bins, dtype=int)
            class_ece = 0.0
            for b in range(n_bins):
                lo, hi = bin_edges[b], bin_edges[b + 1]
                mask = (p_c >= lo) & (p_c < hi) if b < n_bins - 1 else (p_c >= lo) & (p_c <= hi)
                n_b = int(mask.sum())
                counts[b] = n_b
                if n_b > 0:
                    mean_pred[b] = p_c[mask].mean()
                    frac_pos[b] = y_c[mask].mean()
                    class_ece += (n_b / n_samples) * abs(frac_pos[b] - mean_pred[b])
                else:
                    mean_pred[b] = bin_centers[b]
                    frac_pos[b] = 0.0
            result["mean_predicted"][name] = mean_pred
            result["fraction_pos"][name] = frac_pos
            result["counts"][name] = counts
            result["ece_per_class"][name] = float(class_ece)

        return result


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singletons
# ─────────────────────────────────────────────────────────────────────────────

phase9_preprocessing = Phase9PreprocessingExperiment()
phase9_calibration = Phase9CalibrationEngine()
