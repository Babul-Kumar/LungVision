"""
Phase 9 — Experiment & Comparison Tests
========================================
pytest suite covering:
  - ExperimentConfig field validation
  - EXP_001 matches Phase 7 NIH parameters
  - compute_per_class_metrics valid ranges
  - bootstrap_confidence_intervals coverage
  - Phase9ModelComparison regression flagging
  - Phase9ModelComparison eligible path
  - ExperimentRegistry JSON serialisation round-trip
"""

from __future__ import annotations

import json
import math
import sys
import os
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Path setup — make sure the backend package is importable
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from backend.app.training.phase9_experiment_runner import (
    DISEASE_LABELS,
    NIH_POS_WEIGHTS,
    EXP_001,
    EXP_002,
    EXP_003,
    PREDEFINED_EXPERIMENTS,
    ExperimentConfig,
    ExperimentRegistry,
    ExperimentStatus,
    Phase9ExperimentRunner,
    bootstrap_confidence_intervals,
    compute_per_class_metrics,
)
from backend.app.services.phase9_model_comparison import (
    PNEUMONIA_SENSITIVITY_IMPROVEMENT_REQUIRED,
    AUROC_REGRESSION_THRESHOLD,
    Phase9ModelComparison,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _synthetic_perfect(n: int = 500, n_classes: int = 6, seed: int = 0):
    """Perfect predictor: scores == labels (± tiny noise to avoid ties)."""
    rng = np.random.default_rng(seed)
    y_true = (rng.random((n, n_classes)) > 0.7).astype(float)
    # Ensure at least one positive per class
    for c in range(n_classes):
        if y_true[:, c].sum() == 0:
            y_true[0, c] = 1.0
    # Scores: label + small noise so order is correct
    noise = rng.random((n, n_classes)) * 0.01
    y_scores = np.clip(y_true + noise - 0.005, 0.0, 1.0)
    return y_true, y_scores


def _synthetic_random(n: int = 500, n_classes: int = 6, seed: int = 42):
    rng = np.random.default_rng(seed)
    y_true = (rng.random((n, n_classes)) > 0.7).astype(float)
    for c in range(n_classes):
        if y_true[:, c].sum() == 0:
            y_true[0, c] = 1.0
    y_scores = rng.random((n, n_classes))
    return y_true, y_scores


# ---------------------------------------------------------------------------
# TASK 3.1 — test_experiment_configs_have_required_fields
# ---------------------------------------------------------------------------

class TestExperimentConfigs:
    """Structural validation of pre-defined experiment configs."""

    @pytest.mark.parametrize("exp", PREDEFINED_EXPERIMENTS)
    def test_experiment_configs_have_required_fields(self, exp: ExperimentConfig):
        """All three configs must carry experiment_id, loss_function, random_seed."""
        assert exp.experiment_id, "experiment_id must be non-empty"
        assert exp.loss_function, "loss_function must be non-empty"
        assert isinstance(exp.random_seed, int), "random_seed must be an int"

    def test_three_experiments_registered(self):
        assert len(PREDEFINED_EXPERIMENTS) == 3

    def test_experiment_ids_unique(self):
        ids = [e.experiment_id for e in PREDEFINED_EXPERIMENTS]
        assert len(ids) == len(set(ids)), "Experiment IDs must be unique"

    def test_all_experiments_have_valid_lr(self):
        for exp in PREDEFINED_EXPERIMENTS:
            assert exp.lr > 0, f"{exp.experiment_id}: lr must be positive"

    def test_all_experiments_have_valid_batch_size(self):
        for exp in PREDEFINED_EXPERIMENTS:
            assert exp.batch_size > 0


# ---------------------------------------------------------------------------
# TASK 3.2 — test_experiment_001_matches_phase7_params
# ---------------------------------------------------------------------------

class TestExperiment001:

    def test_experiment_001_matches_phase7_params(self):
        """EXP_001 pos_weights must match NIH class imbalance ratios."""
        exp = EXP_001
        assert exp.experiment_id == "EXP_001"
        assert exp.loss_function == "WeightedBCE"

        expected_weights = [NIH_POS_WEIGHTS[c] for c in DISEASE_LABELS]
        actual_weights   = exp.loss_params["pos_weights"]

        assert len(actual_weights) == len(DISEASE_LABELS), (
            "pos_weights length must match DISEASE_LABELS"
        )
        for cls, expected, actual in zip(DISEASE_LABELS, expected_weights, actual_weights):
            assert abs(actual - expected) < 1e-6, (
                f"{cls}: expected pos_weight={expected}, got {actual}"
            )

    def test_exp001_is_completed(self):
        assert EXP_001.status == ExperimentStatus.COMPLETED

    def test_exp001_has_frozen_checkpoint(self):
        assert EXP_001.best_val_checkpoint_path is not None
        assert "msd121_224_weighted_bce_direct.pth" in EXP_001.best_val_checkpoint_path

    def test_exp001_lr_is_phase7_value(self):
        assert abs(EXP_001.lr - 1e-4) < 1e-10

    def test_exp001_seed_is_42(self):
        assert EXP_001.random_seed == 42

    def test_exp002_uses_asymmetric_loss(self):
        assert EXP_002.loss_function == "AsymmetricLoss"
        assert EXP_002.loss_params["gamma_neg"] == 4.0
        assert EXP_002.loss_params["gamma_pos"] == 0.0

    def test_exp003_uses_focal_loss(self):
        assert EXP_003.loss_function == "FocalLoss"
        assert EXP_003.loss_params["alpha"] == 0.25
        assert EXP_003.loss_params["gamma"] == 2.0

    def test_exp002_exp003_use_letterbox(self):
        for exp in (EXP_002, EXP_003):
            assert exp.preprocessing_variant == "letterbox_bilinear", (
                f"{exp.experiment_id} must use letterbox_bilinear (Phase 9.1 requirement)"
            )

    def test_exp002_exp003_use_cosine_annealing(self):
        for exp in (EXP_002, EXP_003):
            assert exp.lr_schedule == "cosine_annealing"


# ---------------------------------------------------------------------------
# TASK 3.3 — test_compute_per_class_metrics_valid_range
# ---------------------------------------------------------------------------

class TestComputePerClassMetrics:

    def test_compute_per_class_metrics_valid_range(self):
        """Perfect predictor should yield AUROC≈1.0 and Brier≈0.0."""
        y_true, y_scores = _synthetic_perfect(n=400, seed=1)
        result = compute_per_class_metrics(y_true, y_scores)

        for cls in DISEASE_LABELS:
            m = result[cls]
            assert not math.isnan(m["auroc"]), f"{cls}: AUROC is NaN"
            assert m["auroc"] > 0.98, f"{cls}: expected AUROC≈1.0, got {m['auroc']:.4f}"
            assert m["brier_score"] < 0.02, f"{cls}: expected Brier≈0, got {m['brier_score']:.4f}"
            assert 0.0 <= m["auroc"] <= 1.0
            assert 0.0 <= m["brier_score"] <= 1.0

    def test_metrics_all_in_valid_range(self):
        """All returned metric values must be in [0, 1] or NaN."""
        y_true, y_scores = _synthetic_random()
        result = compute_per_class_metrics(y_true, y_scores)
        bounded_keys = ["auroc", "prauc", "sensitivity", "specificity", "precision", "f1", "brier_score"]
        for cls, metrics in result.items():
            for k in bounded_keys:
                v = metrics[k]
                if not math.isnan(v):
                    assert 0.0 <= v <= 1.0, f"{cls}.{k}={v} is out of [0, 1]"

    def test_metrics_returns_all_disease_labels(self):
        y_true, y_scores = _synthetic_random()
        result = compute_per_class_metrics(y_true, y_scores)
        for cls in DISEASE_LABELS:
            assert cls in result

    def test_metrics_sensitivity_specificity_add_to_at_most_2(self):
        """Sanity: sensitivity + specificity <= 2."""
        y_true, y_scores = _synthetic_random()
        result = compute_per_class_metrics(y_true, y_scores)
        for cls, m in result.items():
            s = m["sensitivity"]
            sp = m["specificity"]
            if not (math.isnan(s) or math.isnan(sp)):
                assert s + sp <= 2.0 + 1e-9


# ---------------------------------------------------------------------------
# TASK 3.4 — test_bootstrap_ci_coverage
# ---------------------------------------------------------------------------

class TestBootstrapCI:

    def test_bootstrap_ci_coverage(self):
        """CI width > 0 and lower < upper for all classes."""
        y_true, y_scores = _synthetic_random(n=600, seed=7)
        ci_result = bootstrap_confidence_intervals(
            y_true, y_scores, n_bootstrap=200, ci=0.95, random_seed=7
        )
        for cls in DISEASE_LABELS:
            bounds = ci_result[cls]
            lo, hi = bounds["lower"], bounds["upper"]
            if not (math.isnan(lo) or math.isnan(hi)):
                assert lo < hi, f"{cls}: CI lower={lo} >= upper={hi}"
                assert hi - lo > 0, f"{cls}: CI width is 0"

    def test_bootstrap_ci_returns_all_classes(self):
        y_true, y_scores = _synthetic_random(n=400, seed=10)
        ci_result = bootstrap_confidence_intervals(y_true, y_scores, n_bootstrap=100)
        for cls in DISEASE_LABELS:
            assert cls in ci_result

    def test_bootstrap_ci_bounds_in_01(self):
        y_true, y_scores = _synthetic_random(n=400, seed=11)
        ci_result = bootstrap_confidence_intervals(y_true, y_scores, n_bootstrap=100)
        for cls, bounds in ci_result.items():
            lo, hi = bounds["lower"], bounds["upper"]
            if not (math.isnan(lo) or math.isnan(hi)):
                assert 0.0 <= lo <= 1.0, f"{cls}: lower={lo} out of [0,1]"
                assert 0.0 <= hi <= 1.0, f"{cls}: upper={hi} out of [0,1]"

    def test_bootstrap_mean_close_to_point_auroc(self):
        """Bootstrap mean AUROC should be close to the point AUROC estimate."""
        y_true, y_scores = _synthetic_random(n=600, seed=99)
        ci_result = bootstrap_confidence_intervals(y_true, y_scores, n_bootstrap=300)
        point = compute_per_class_metrics(y_true, y_scores)
        for cls in DISEASE_LABELS:
            if not math.isnan(ci_result[cls]["mean"]) and not math.isnan(point[cls]["auroc"]):
                assert abs(ci_result[cls]["mean"] - point[cls]["auroc"]) < 0.05


# ---------------------------------------------------------------------------
# TASK 3.5 — test_model_comparison_flags_regression
# ---------------------------------------------------------------------------

class TestModelComparisonRegression:

    def _build_candidate_with_auroc_drop(
        self, baseline: Dict, drop_class: str = "Cardiomegaly", drop: float = 0.05
    ) -> Dict:
        """Return a copy of baseline with one class AUROC artificially lowered."""
        candidate = {cls: dict(vals) for cls, vals in baseline.items()}
        candidate[drop_class]["auroc"] -= drop
        return candidate

    def test_model_comparison_flags_regression(self):
        """Artificial AUROC drop > 0.02 → REJECTED verdict."""
        svc = Phase9ModelComparison()
        baseline  = {cls: dict(vals) for cls, vals in svc.PHASE8_BASELINE_METRICS.items()}
        candidate = self._build_candidate_with_auroc_drop(
            baseline, drop_class="Cardiomegaly", drop=0.05
        )
        report = svc.compare_against_baseline(candidate, baseline)
        assert report.verdict == "REJECTED", (
            f"Expected REJECTED, got {report.verdict}: {report.verdict_reason}"
        )
        assert "Cardiomegaly" in report.regressions

    def test_regression_exactly_at_threshold_not_flagged(self):
        """Drop exactly at threshold (0.02) is NOT a regression (must be strictly greater)."""
        svc = Phase9ModelComparison()
        baseline  = {cls: dict(vals) for cls, vals in svc.PHASE8_BASELINE_METRICS.items()}
        candidate = self._build_candidate_with_auroc_drop(
            baseline, drop_class="Edema", drop=AUROC_REGRESSION_THRESHOLD
        )
        report = svc.compare_against_baseline(candidate, baseline)
        # A drop of exactly 0.02 is at the boundary — not strictly greater
        assert "Edema" not in report.regressions

    def test_multiple_regressions_all_reported(self):
        """Two simultaneous regressions → both appear in report.regressions."""
        svc = Phase9ModelComparison()
        baseline  = {cls: dict(vals) for cls, vals in svc.PHASE8_BASELINE_METRICS.items()}
        candidate = self._build_candidate_with_auroc_drop(baseline, "Cardiomegaly", 0.04)
        candidate = self._build_candidate_with_auroc_drop({c: dict(v) for c, v in candidate.items()}, "Edema", 0.03)
        report = svc.compare_against_baseline(candidate, baseline)
        assert report.verdict == "REJECTED"
        assert "Cardiomegaly" in report.regressions
        assert "Edema" in report.regressions


# ---------------------------------------------------------------------------
# TASK 3.6 — test_model_comparison_eligible_path
# ---------------------------------------------------------------------------

class TestModelComparisonEligible:

    def test_model_comparison_eligible_path(self):
        """
        Pneumonia sensitivity +10% with no regressions → ELIGIBLE possible.
        """
        svc = Phase9ModelComparison()
        baseline  = {cls: dict(vals) for cls, vals in svc.PHASE8_BASELINE_METRICS.items()}
        # Build candidate: same AUROC (no regression) + Pneumonia sens +10%
        candidate = {cls: dict(vals) for cls, vals in baseline.items()}
        candidate["Pneumonia"]["sensitivity"] += 0.10  # +10 pp

        report = svc.compare_against_baseline(candidate, baseline)
        assert report.pneumonia_sensitivity_criterion_met, (
            f"Criterion not met; delta={report.pneumonia_sensitivity_delta}"
        )
        assert not report.any_regression, f"Unexpected regressions: {report.regressions}"
        assert report.verdict == "ELIGIBLE", (
            f"Expected ELIGIBLE, got {report.verdict}: {report.verdict_reason}"
        )

    def test_pneumonia_sensitivity_just_below_threshold_inconclusive(self):
        """Pneumonia sens +4% (< 5%) → INCONCLUSIVE."""
        svc = Phase9ModelComparison()
        baseline  = {cls: dict(vals) for cls, vals in svc.PHASE8_BASELINE_METRICS.items()}
        candidate = {cls: dict(vals) for cls, vals in baseline.items()}
        candidate["Pneumonia"]["sensitivity"] += 0.04

        report = svc.compare_against_baseline(candidate, baseline)
        assert report.verdict == "INCONCLUSIVE"

    def test_comparison_table_shape(self):
        """generate_comparison_table returns all classes and expected metric keys."""
        svc = Phase9ModelComparison()
        baseline  = {cls: dict(vals) for cls, vals in svc.PHASE8_BASELINE_METRICS.items()}
        candidate = {cls: dict(vals) for cls, vals in baseline.items()}
        candidate["Pneumonia"]["sensitivity"] += 0.10

        report = svc.compare_against_baseline(candidate, baseline)
        table  = svc.generate_comparison_table(report)

        for cls in DISEASE_LABELS:
            assert cls in table
            for metric in ("auroc", "sensitivity", "f1"):
                assert metric in table[cls], f"Missing metric {metric} for {cls}"
                assert "baseline" in table[cls][metric]
                assert "candidate" in table[cls][metric]
                assert "delta" in table[cls][metric]


# ---------------------------------------------------------------------------
# TASK 3.7 — test_registry_serialization
# ---------------------------------------------------------------------------

class TestRegistrySerialization:

    def test_registry_serialization(self):
        """ExperimentConfig → JSON → ExperimentConfig round-trip."""
        original = EXP_002

        # To JSON
        json_str = original.to_json()
        payload  = json.loads(json_str)

        # Verify JSON is a valid dict with required keys
        for key in ("experiment_id", "loss_function", "random_seed", "status"):
            assert key in payload, f"Key '{key}' missing from serialised JSON"

        # From JSON
        restored = ExperimentConfig.from_json(json_str)

        assert restored.experiment_id    == original.experiment_id
        assert restored.loss_function    == original.loss_function
        assert restored.random_seed      == original.random_seed
        assert restored.lr               == original.lr
        assert restored.lr_schedule      == original.lr_schedule
        assert restored.preprocessing_variant == original.preprocessing_variant
        assert restored.loss_params      == original.loss_params
        assert restored.status           == original.status

    def test_registry_full_roundtrip(self):
        """ExperimentRegistry → JSON string → ExperimentRegistry (in-memory)."""
        registry = ExperimentRegistry.__new__(ExperimentRegistry)
        registry.registry_path = Path(":memory:")
        registry._experiments  = {e.experiment_id: e for e in PREDEFINED_EXPERIMENTS}

        json_str = registry.to_json()
        restored = ExperimentRegistry.from_json(json_str)

        for exp_id in ("EXP_001", "EXP_002", "EXP_003"):
            orig = registry.get(exp_id)
            rest = restored.get(exp_id)
            assert orig.experiment_id == rest.experiment_id
            assert orig.loss_function  == rest.loss_function
            assert orig.random_seed    == rest.random_seed

    def test_registry_file_roundtrip(self, tmp_path):
        """ExperimentRegistry saves to disk and reloads correctly."""
        path = tmp_path / "registry_test.json"

        # Create and save
        reg1 = ExperimentRegistry.__new__(ExperimentRegistry)
        reg1.registry_path = path
        reg1._experiments  = {e.experiment_id: e for e in PREDEFINED_EXPERIMENTS}
        reg1.save()

        assert path.exists()

        # Reload
        reg2 = ExperimentRegistry(path)
        for exp_id in ("EXP_001", "EXP_002", "EXP_003"):
            assert reg2.get(exp_id).experiment_id == exp_id

    def test_all_experiments_serializable(self):
        """All 3 pre-defined experiments survive a JSON round-trip."""
        for exp in PREDEFINED_EXPERIMENTS:
            restored = ExperimentConfig.from_json(exp.to_json())
            assert restored.experiment_id == exp.experiment_id
            assert restored.loss_params   == exp.loss_params

    def test_status_enum_survives_serialization(self):
        """ExperimentStatus enum must round-trip correctly."""
        exp = EXP_001
        restored = ExperimentConfig.from_json(exp.to_json())
        assert isinstance(restored.status, ExperimentStatus)
        assert restored.status == ExperimentStatus.COMPLETED
