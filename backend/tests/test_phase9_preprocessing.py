"""
Phase 9 Preprocessing Experiments & Calibration Engine — pytest test suite.

Covers:
  Phase 9.1 — All 5 preprocessing variants
  Phase 9.2 — Temperature scaling, Brier score, isotonic regression

All tests are deterministic and self-contained (no model loading required).
Run with:
    cd "c:\\Users\\babul\\Desktop\\computer vision"
    python -m pytest backend/tests/test_phase9_preprocessing.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch
from PIL import Image

# ── Ensure project root on path ───────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.inference.phase9_preprocessing import (
    VARIANT_A,
    VARIANT_B,
    VARIANT_C,
    VARIANT_D,
    VARIANT_E,
    ALL_VARIANT_IDS,
    Phase9PreprocessingExperiment,
    Phase9CalibrationEngine,
)
from backend.app.inference.preprocessing import Phase7Preprocessor


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def exp() -> Phase9PreprocessingExperiment:
    """Module-scoped experiment instance."""
    return Phase9PreprocessingExperiment()


@pytest.fixture(scope="module")
def engine() -> Phase9CalibrationEngine:
    """Module-scoped calibration engine instance."""
    return Phase9CalibrationEngine()


@pytest.fixture(scope="module")
def square_pil() -> Image.Image:
    """224×224 grayscale synthetic image (square)."""
    rng = np.random.default_rng(42)
    arr = rng.integers(30, 220, size=(224, 224), dtype=np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


@pytest.fixture(scope="module")
def nonsquare_pil() -> Image.Image:
    """Non-square 280×350 synthetic image (W=280, H=350) — 4:5 portrait."""
    rng = np.random.default_rng(99)
    arr = rng.integers(0, 255, size=(350, 280, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture(scope="module")
def wide_pil() -> Image.Image:
    """Wide 400×200 synthetic image (W=400, H=200) — 2:1 landscape."""
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, size=(200, 400, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture(scope="module")
def synth_logits_labels():
    """
    Synthetic logits and binary labels for calibration tests.

    N=400 samples, C=6 classes. Logits are deliberately over-confident
    (large magnitude) to give non-trivial ECE before calibration.
    """
    rng = np.random.default_rng(2024)
    N, C = 400, 6
    # Positive rate ~15% per class (realistic chest-XR prevalence)
    labels = rng.binomial(1, 0.15, size=(N, C)).astype(np.float64)
    # Over-confident logits: shift by +2.0 to inflate sigmoid output
    logits = rng.normal(loc=2.0, scale=2.5, size=(N, C))
    return logits, labels


# ─────────────────────────────────────────────────────────────────────────────
# Phase 9.1 — Preprocessing Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestVariantA:
    """Variant A must produce bit-exact parity with Phase7Preprocessor."""

    def test_variant_a_matches_phase7_baseline(self, exp, square_pil):
        """
        Variant A tensor must equal Phase7Preprocessor output exactly.

        Both call torchvision.Resize((224,224), BILINEAR) → ToTensor → ImageNet Normalize
        on the same PIL image. Comparison tolerance: atol=0.0 (bit-identical).
        """
        phase7 = Phase7Preprocessor(size=224, preprocessing="direct")
        expected = phase7.preprocess(square_pil)
        actual, meta = exp.variant_a(square_pil)

        assert expected.shape == actual.shape, (
            f"Shape mismatch: Phase7={expected.shape}, VariantA={actual.shape}"
        )
        assert torch.allclose(expected, actual, atol=0.0, rtol=0.0), (
            f"Variant A differs from Phase7 baseline. Max diff: {(expected - actual).abs().max():.6e}"
        )
        assert meta["variant_id"] == VARIANT_A
        assert meta["aspect_ratio_preserved"] is False
        assert meta["normalization_type"] == "imagenet"

    def test_variant_a_shape(self, exp, square_pil):
        tensor, _ = exp.variant_a(square_pil)
        assert tensor.shape == (1, 3, 224, 224)

    def test_variant_a_dtype_float32(self, exp, square_pil):
        tensor, _ = exp.variant_a(square_pil)
        assert tensor.dtype == torch.float32


class TestVariantB:
    """Variant B: letterbox bilinear — aspect-ratio preservation."""

    def test_letterbox_preserves_aspect_ratio(self, exp, nonsquare_pil):
        """
        For a 280×350 image (W=280, H=350), letterbox scale = min(224/280, 224/350)
        = min(0.8, 0.64) = 0.64. So nW=179, nH=224.
        The content region is 179px wide and 224px tall; padding = 22px each side.
        No distortion means aspect ratio of content region ≈ original AR.
        """
        orig_w, orig_h = nonsquare_pil.size  # 280, 350
        scale = min(224 / orig_w, 224 / orig_h)
        expected_nw = max(1, round(orig_w * scale))
        expected_nh = max(1, round(orig_h * scale))

        _, meta = exp.variant_b(nonsquare_pil)

        assert meta["aspect_ratio_preserved"] is True
        assert abs(meta["scale_factor"] - scale) < 1e-9

        # Verify content fits within 224×224
        assert expected_nw <= 224
        assert expected_nh <= 224

        # Verify at least one axis is exactly 224 (no wasted padding on the long axis)
        assert expected_nw == 224 or expected_nh == 224

        # Verify aspect ratio of content region ≈ original
        content_ar = expected_nw / expected_nh
        orig_ar = orig_w / orig_h
        assert abs(content_ar - orig_ar) < 0.01, (
            f"Letterbox distorted AR: original={orig_ar:.4f}, content={content_ar:.4f}"
        )

    def test_variant_b_shape(self, exp, nonsquare_pil):
        tensor, _ = exp.variant_b(nonsquare_pil)
        assert tensor.shape == (1, 3, 224, 224)

    def test_variant_b_no_imagenet_shift(self, exp, wide_pil):
        """Letterbox should not introduce extreme values beyond ImageNet norm range."""
        tensor, _ = exp.variant_b(wide_pil)
        # ImageNet normalised values are typically in [-3, 3]
        assert float(tensor.abs().max()) < 5.0


class TestVariantC:
    """Variant C: letterbox lanczos — numerically differs from bilinear."""

    def test_lanczos_differs_from_bilinear(self, exp, nonsquare_pil):
        """
        Same input → variants B (BILINEAR) vs C (LANCZOS) produce different tensors.

        Lanczos uses a 4-lobe windowed sinc kernel; bilinear uses linear
        interpolation. For natural images, pixel values will differ.
        """
        tensor_b, _ = exp.variant_b(nonsquare_pil)
        tensor_c, _ = exp.variant_c(nonsquare_pil)

        assert tensor_b.shape == tensor_c.shape
        # They must differ somewhere
        assert not torch.allclose(tensor_b, tensor_c, atol=1e-4), (
            "Lanczos and Bilinear tensors are identical — resampling not applied correctly."
        )
        max_diff = float((tensor_b - tensor_c).abs().max())
        assert max_diff > 1e-4, f"Max diff={max_diff:.6e} too small; kernels may be identical."

    def test_variant_c_shape(self, exp, nonsquare_pil):
        tensor, _ = exp.variant_c(nonsquare_pil)
        assert tensor.shape == (1, 3, 224, 224)

    def test_variant_c_metadata(self, exp, square_pil):
        _, meta = exp.variant_c(square_pil)
        assert meta["variant_id"] == VARIANT_C
        assert meta["interpolation"] == "LANCZOS"
        assert meta["aspect_ratio_preserved"] is True


class TestVariantD:
    """Variant D: direct resize + chest-XR grayscale normalisation."""

    def test_grayscale_norm_different_from_imagenet(self, exp, square_pil):
        """
        Variant D uses μ=0.5056, σ=0.2520 (chest-XR) vs ImageNet μ,σ.
        Even with the same geometry, normalised pixel values must differ.
        """
        tensor_a, _ = exp.variant_a(square_pil)
        tensor_d, _ = exp.variant_d(square_pil)

        assert tensor_a.shape == tensor_d.shape
        assert not torch.allclose(tensor_a, tensor_d, atol=1e-3), (
            "Variant D (chest-XR norm) is identical to Variant A (ImageNet norm). "
            "Normalisation constants may not be applied correctly."
        )
        max_diff = float((tensor_a - tensor_d).abs().max())
        assert max_diff > 0.01, f"Max diff={max_diff:.4f} too small."

    def test_variant_d_shape(self, exp, square_pil):
        tensor, _ = exp.variant_d(square_pil)
        assert tensor.shape == (1, 3, 224, 224)

    def test_variant_d_channels_identical(self, exp, square_pil):
        """
        Variant D replicates the grayscale channel 3×. All 3 channels must be equal.
        """
        tensor, _ = exp.variant_d(square_pil)
        t = tensor[0]  # [3, 224, 224]
        assert torch.allclose(t[0], t[1], atol=1e-6), "Channel 0 ≠ Channel 1 in Variant D."
        assert torch.allclose(t[0], t[2], atol=1e-6), "Channel 0 ≠ Channel 2 in Variant D."

    def test_variant_d_metadata(self, exp, square_pil):
        _, meta = exp.variant_d(square_pil)
        assert meta["variant_id"] == VARIANT_D
        assert meta["normalization_type"] == "chest_xr_grayscale"
        assert meta["aspect_ratio_preserved"] is False
        assert abs(meta["mean"] - 0.5056) < 1e-6
        assert abs(meta["std"] - 0.2520) < 1e-6


class TestVariantE:
    """Variant E: letterbox + MONOCHROME1 inversion guard."""

    def test_variant_e_no_inversion_by_default(self, exp, square_pil):
        """Normal image: inversion should NOT be applied."""
        _, meta = exp.variant_e(square_pil)
        assert meta["monochrome1_guard"] is True
        assert meta["monochrome1_inversion_applied"] is False

    def test_variant_e_inversion_applied_on_monochrome1(self, exp, square_pil):
        """With dicom_photometric='MONOCHROME1', inversion MUST be applied."""
        _, meta = exp.variant_e(square_pil, dicom_photometric="MONOCHROME1")
        assert meta["monochrome1_inversion_applied"] is True

    def test_variant_e_inversion_changes_tensor(self, exp, square_pil):
        """Inverted and non-inverted tensors must differ."""
        t_normal, _ = exp.variant_e(square_pil, dicom_photometric=None)
        t_inverted, _ = exp.variant_e(square_pil, dicom_photometric="MONOCHROME1")
        assert not torch.allclose(t_normal, t_inverted, atol=1e-4), (
            "MONOCHROME1 inversion produced no change in pixel values."
        )

    def test_variant_e_shape(self, exp, square_pil):
        tensor, _ = exp.variant_e(square_pil)
        assert tensor.shape == (1, 3, 224, 224)


class TestAllVariantShapes:
    """All 5 variants must return [1, 3, 224, 224] tensors."""

    def test_all_variants_return_correct_shape(self, exp, square_pil):
        """
        Runs all 5 variants via compare_variants() and verifies shape [1,3,224,224].
        """
        result = exp.compare_variants(square_pil)
        for vid in ALL_VARIANT_IDS:
            tensor = result["tensors"][vid]
            assert tensor.shape == (1, 3, 224, 224), (
                f"Variant {vid}: expected shape (1,3,224,224), got {tensor.shape}"
            )

    def test_all_variants_float32(self, exp, square_pil):
        result = exp.compare_variants(square_pil)
        for vid in ALL_VARIANT_IDS:
            assert result["tensors"][vid].dtype == torch.float32, (
                f"Variant {vid} tensor dtype: {result['tensors'][vid].dtype}"
            )

    def test_all_metadata_keys_present(self, exp, square_pil):
        result = exp.compare_variants(square_pil)
        required_keys = {
            "variant_id", "interpolation", "aspect_ratio_preserved",
            "normalization_type", "monochrome1_guard"
        }
        for vid in ALL_VARIANT_IDS:
            meta = result["metadata"][vid]
            missing = required_keys - set(meta.keys())
            assert not missing, f"Variant {vid} metadata missing keys: {missing}"


# ─────────────────────────────────────────────────────────────────────────────
# Phase 9.2 — Calibration Engine Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestTemperatureScaling:
    """Temperature scaling fitting and ECE reduction."""

    def test_temperature_scaling_decreases_ece(self, engine, synth_logits_labels):
        """
        Fit temperature on synthetic over-confident logits.
        Post-calibration ECE must be ≤ pre-calibration ECE (on same val data).

        Note: we evaluate on the same validation data used for fitting (worst
        case scenario); on a held-out test set improvement would be expected
        but not guaranteed on small samples.
        """
        logits, labels = synth_logits_labels
        probs_before = engine._sigmoid(logits)
        ece_before = engine.compute_ece(probs_before, labels, n_bins=10)

        T = engine.temperature_scaling_fit(logits, labels)
        probs_after = engine.apply_temperature(logits, T)
        ece_after = engine.compute_ece(probs_after, labels, n_bins=10)

        assert T > 0.0, f"Temperature must be positive, got T={T}"
        assert ece_after <= ece_before + 1e-6, (
            f"Temperature scaling did not reduce ECE: before={ece_before:.4f}, after={ece_after:.4f}, T={T:.4f}"
        )

    def test_temperature_returns_scalar(self, engine, synth_logits_labels):
        logits, labels = synth_logits_labels
        T = engine.temperature_scaling_fit(logits, labels)
        assert isinstance(T, float)

    def test_apply_temperature_shape(self, engine, synth_logits_labels):
        logits, labels = synth_logits_labels
        T = engine.temperature_scaling_fit(logits, labels)
        probs = engine.apply_temperature(logits, T)
        assert probs.shape == logits.shape

    def test_apply_temperature_range(self, engine, synth_logits_labels):
        """Calibrated probabilities must be strictly in (0, 1)."""
        logits, labels = synth_logits_labels
        T = engine.temperature_scaling_fit(logits, labels)
        probs = engine.apply_temperature(logits, T)
        assert float(probs.min()) > 0.0
        assert float(probs.max()) < 1.0

    def test_per_class_temperature_shape(self, engine, synth_logits_labels):
        """Per-class temperatures must have shape (6,)."""
        logits, labels = synth_logits_labels
        temps = engine.per_class_temperature_scaling_fit(logits, labels)
        assert temps.shape == (6,)
        assert np.all(temps > 0), f"All temperatures must be positive: {temps}"

    def test_per_class_temperature_apply(self, engine, synth_logits_labels):
        """Per-class temperatures can be applied via apply_temperature."""
        logits, labels = synth_logits_labels
        temps = engine.per_class_temperature_scaling_fit(logits, labels)
        probs = engine.apply_temperature(logits, temps)
        assert probs.shape == logits.shape
        assert float(probs.min()) > 0.0
        assert float(probs.max()) < 1.0


class TestBrierScores:
    """Brier scores must be in [0, 1] for all classes."""

    def test_brier_scores_bounded(self, engine, synth_logits_labels):
        """
        All per-class Brier scores must lie in [0.0, 1.0].

        Theoretical bounds: BS = 0 for perfect predictions, BS = 1 for
        completely wrong predictions (predicting 1 for all negatives and 0
        for all positives).
        """
        logits, labels = synth_logits_labels
        probs = engine._sigmoid(logits)
        brier = engine.compute_brier(probs, labels)

        assert brier.shape == (6,), f"Expected shape (6,), got {brier.shape}"
        assert np.all(brier >= 0.0), f"Negative Brier score detected: {brier}"
        assert np.all(brier <= 1.0), f"Brier score > 1.0 detected: {brier}"

    def test_brier_perfect_predictor(self, engine):
        """Perfect predictor (probs == labels) gives Brier = 0 for all classes."""
        labels = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]], dtype=np.float64)
        probs = labels.copy()
        brier = engine.compute_brier(probs, labels)
        assert np.allclose(brier, 0.0, atol=1e-10)

    def test_brier_worst_predictor(self, engine):
        """Worst predictor (probs = 1 - labels) gives Brier = 1 for all classes."""
        labels = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]], dtype=np.float64)
        probs = 1.0 - labels
        brier = engine.compute_brier(probs, labels)
        assert np.allclose(brier, 1.0, atol=1e-10)


class TestIsotonicRegression:
    """Isotonic regression calibrator must produce monotone outputs."""

    @pytest.fixture(scope="class")
    def fitted_isotonic(self, engine, synth_logits_labels):
        """Return fitted models and training data."""
        logits, labels = synth_logits_labels
        models = engine.isotonic_regression_fit(logits, labels)
        return models, logits, labels

    def test_isotonic_regression_monotonic(self, engine, synth_logits_labels):
        """
        Calibrated probabilities from isotonic regression must be
        monotonically non-decreasing with raw sigmoid probabilities.

        Validation: sort by raw prob, verify calibrated prob is non-decreasing.
        """
        logits, labels = synth_logits_labels
        models = engine.isotonic_regression_fit(logits, labels)
        raw_probs = engine._sigmoid(logits)

        for c, model in enumerate(models):
            p_c = raw_probs[:, c]
            cal_c = model.predict(p_c)

            # Sort by raw prob
            order = np.argsort(p_c)
            cal_sorted = cal_c[order]

            # Check monotone non-decreasing (allow small floating-point slack)
            diffs = np.diff(cal_sorted)
            violations = np.sum(diffs < -1e-9)
            assert violations == 0, (
                f"Class {engine.DISEASE_LABELS[c]}: {violations} monotonicity violations "
                f"in isotonic regression outputs."
            )

    def test_isotonic_models_count(self, engine, synth_logits_labels):
        """Must return exactly 6 models (one per class)."""
        logits, labels = synth_logits_labels
        models = engine.isotonic_regression_fit(logits, labels)
        assert len(models) == 6

    def test_isotonic_outputs_in_range(self, engine, synth_logits_labels):
        """IsotonicRegression outputs must be in [0, 1]."""
        logits, labels = synth_logits_labels
        models = engine.isotonic_regression_fit(logits, labels)
        raw_probs = engine._sigmoid(logits)
        for c, model in enumerate(models):
            cal_c = model.predict(raw_probs[:, c])
            assert np.all(cal_c >= 0.0), f"Class {engine.DISEASE_LABELS[c]}: negative calibrated prob."
            assert np.all(cal_c <= 1.0), f"Class {engine.DISEASE_LABELS[c]}: calibrated prob > 1."


class TestECE:
    """Expected Calibration Error consistency checks."""

    def test_ece_perfect_calibration(self, engine):
        """
        A perfectly calibrated predictor (probs = empirical fraction positive)
        should have ECE ≈ 0.
        """
        N, C = 1000, 6
        rng = np.random.default_rng(1)
        labels = rng.binomial(1, 0.3, size=(N, C)).astype(np.float64)
        # Perfect calibration: predict the true fraction for all samples
        frac_pos = labels.mean(axis=0)  # (6,)
        probs = np.tile(frac_pos, (N, 1))  # (N, 6)
        ece = engine.compute_ece(probs, labels, n_bins=10)
        assert ece < 0.05, f"Perfect calibrator ECE={ece:.4f} unexpectedly high."

    def test_ece_bounded(self, engine, synth_logits_labels):
        """ECE must always be in [0, 1]."""
        logits, labels = synth_logits_labels
        probs = engine._sigmoid(logits)
        ece = engine.compute_ece(probs, labels)
        assert 0.0 <= ece <= 1.0, f"ECE={ece:.4f} out of valid range [0,1]."

    def test_reliability_data_structure(self, engine, synth_logits_labels):
        """compute_reliability_data must return correct dict structure."""
        logits, labels = synth_logits_labels
        probs = engine._sigmoid(logits)
        rel = engine.compute_reliability_data(probs, labels, n_bins=10)

        assert "bin_centers" in rel
        assert "mean_predicted" in rel
        assert "fraction_pos" in rel
        assert "counts" in rel
        assert "ece_per_class" in rel

        assert len(rel["bin_centers"]) == 10
        for name in engine.DISEASE_LABELS:
            assert name in rel["mean_predicted"]
            assert name in rel["fraction_pos"]
            assert name in rel["counts"]
            assert name in rel["ece_per_class"]
            assert len(rel["mean_predicted"][name]) == 10
