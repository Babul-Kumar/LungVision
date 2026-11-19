"""
Phase 9.7 — Model Selection & Clinical Safety Tests
===================================================
Tests for model selection rules, promotion criteria gates, regression detection,
and baseline integrity verification.
"""

import pytest
import math
from typing import Dict, Any

from app.services.phase9_model_comparison import (
    Phase9ModelComparison,
    ComparisonReport,
    AUROC_REGRESSION_THRESHOLD,
    PNEUMONIA_SENSITIVITY_IMPROVEMENT_REQUIRED,
    DISEASE_LABELS
)


class TestPhase9ModelSelection:
    """Verifies Phase 9 model selection logic, regression detection, and promotion gates."""

    @pytest.fixture
    def comparison_service(self):
        return Phase9ModelComparison()

    def test_baseline_metrics_preserved(self, comparison_service):
        """Verifies Phase 8 baseline metrics are loaded and all AUROCs are in valid range [0.5, 1.0]."""
        baseline = comparison_service.PHASE8_BASELINE_METRICS
        assert len(baseline) == 6
        for cls in DISEASE_LABELS:
            assert cls in baseline, f"Missing disease label in baseline: {cls}"
            metrics = baseline[cls]
            assert "auroc" in metrics
            assert "sensitivity" in metrics
            assert "f1" in metrics
            auroc = metrics["auroc"]
            assert 0.5 <= auroc <= 1.0, f"Baseline AUROC out of range for {cls}: {auroc}"
            assert 0.0 <= metrics["sensitivity"] <= 1.0
            assert 0.0 <= metrics["f1"] <= 1.0

    def test_selection_verdict_format(self, comparison_service):
        """Verifies that selection verdict returns one of ELIGIBLE, REJECTED, or INCONCLUSIVE."""
        baseline = comparison_service.PHASE8_BASELINE_METRICS
        candidate = {cls: dict(vals) for cls, vals in baseline.items()}

        report = comparison_service.compare_against_baseline(candidate, baseline)
        assert report.verdict in {"ELIGIBLE", "REJECTED", "INCONCLUSIVE"}
        assert isinstance(report.verdict_reason, str)
        assert len(report.verdict_reason) > 0

    def test_regression_flag_at_002_threshold(self, comparison_service):
        """AUROC drop of 0.021 (> 0.02) is flagged as regression and rejects candidate."""
        baseline = comparison_service.PHASE8_BASELINE_METRICS
        candidate = {cls: dict(vals) for cls, vals in baseline.items()}
        # Inject regression in Cardiomegaly
        candidate["Cardiomegaly"]["auroc"] -= 0.021
        # Even with Pneumonia sensitivity gain
        candidate["Pneumonia"]["sensitivity"] += 0.15

        report = comparison_service.compare_against_baseline(candidate, baseline)
        assert report.any_regression is True
        assert "Cardiomegaly" in report.regressions
        assert report.verdict == "REJECTED"
        assert "regression" in report.verdict_reason.lower()

    def test_pneumonia_sensitivity_floor(self, comparison_service):
        """Sensitivity gain < 5% does not achieve ELIGIBLE alone (returns INCONCLUSIVE)."""
        baseline = comparison_service.PHASE8_BASELINE_METRICS
        candidate = {cls: dict(vals) for cls, vals in baseline.items()}
        # Slight gain below +5% threshold (+3%)
        candidate["Pneumonia"]["sensitivity"] += 0.03

        report = comparison_service.compare_against_baseline(candidate, baseline)
        assert report.any_regression is False
        assert report.pneumonia_sensitivity_criterion_met is False
        assert report.verdict == "INCONCLUSIVE"
        assert report.verdict != "ELIGIBLE"

    def test_eligible_when_criteria_satisfied(self, comparison_service):
        """Eligible when no regressions exist and Pneumonia sensitivity improves >= 5%."""
        baseline = comparison_service.PHASE8_BASELINE_METRICS
        candidate = {cls: dict(vals) for cls, vals in baseline.items()}
        candidate["Pneumonia"]["sensitivity"] += 0.08  # +8% gain

        report = comparison_service.compare_against_baseline(candidate, baseline)
        assert report.any_regression is False
        assert report.pneumonia_sensitivity_criterion_met is True
        assert report.verdict == "ELIGIBLE"

    def test_promotion_gate_checklist(self, comparison_service):
        """Verifies report dictionary contains all necessary fields for model governance."""
        baseline = comparison_service.PHASE8_BASELINE_METRICS
        candidate = {cls: dict(vals) for cls, vals in baseline.items()}
        report = comparison_service.compare_against_baseline(candidate, baseline)

        data = report.to_dict()
        required_keys = [
            "verdict",
            "verdict_reason",
            "macro_auroc_baseline",
            "macro_auroc_candidate",
            "macro_auroc_delta",
            "pneumonia_sensitivity_delta",
            "pneumonia_sensitivity_criterion_met",
            "any_regression",
            "regressions",
            "per_class"
        ]
        for key in required_keys:
            assert key in data, f"Missing key in report dictionary: {key}"
        assert len(data["per_class"]) == 6
