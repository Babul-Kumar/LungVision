"""
Phase 9.3 — Label Quality Audit Service Tests
LungVision AI | Phase 9 Controlled Model Improvements

Tests for Phase9LabelAuditService covering:
- Initialization
- Pneumonia/Infiltration overlap analysis output schema
- View-position subgroup output schema
- Longitudinal redundancy validity
- Expert review list constraints (no relabeling, size bound)
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from backend.app.services.phase9_label_audit import Phase9LabelAuditService


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def service_no_manifest():
    """Service in synthetic-fallback mode (no CSV loaded)."""
    svc = Phase9LabelAuditService()
    return svc


@pytest.fixture
def tiny_manifest_csv(tmp_path):
    """Create a minimal in-memory manifest CSV for testing."""
    rows = []
    # 20 rows with known characteristics
    for i in range(20):
        is_pneumonia = 1 if i < 5 else 0
        is_infiltration = 1 if i < 12 else 0
        view = "PA" if i < 10 else ("AP" if i < 18 else "LL")
        is_cardiomegaly = 1 if i % 4 == 0 else 0
        rows.append(
            {
                "Image Index": f"{i:08d}_000.png",
                "Finding Labels": "Pneumonia|Infiltration" if (is_pneumonia and is_infiltration)
                    else ("Infiltration" if is_infiltration else "No Finding"),
                "Patient ID": i % 7,  # 7 unique patients for 20 images
                "Patient Age": 40 + i,
                "Patient Gender": "M",
                "View Position": view,
                "OriginalImage[Width": 2500 - i * 50,
                "OriginalImagePixelSpacing[x": 0.14 + i * 0.005,
                "Cardiomegaly": is_cardiomegaly,
                "Edema": 0,
                "Consolidation": 0,
                "Pneumonia": is_pneumonia,
                "Atelectasis": 0,
                "Pneumothorax": 0,
                "Infiltration": is_infiltration,
                "image_path": f"/data/{i:08d}_000.png",
                "patient_id": i % 7,
                "split": "train" if i < 14 else "val",
            }
        )
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "nih_phase7_split_manifest.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def service_with_manifest(tiny_manifest_csv):
    """Service loaded with tiny manifest CSV."""
    svc = Phase9LabelAuditService()
    svc.load_manifest(tiny_manifest_csv)
    return svc


# ---------------------------------------------------------------------------
# TASK 2 Tests
# ---------------------------------------------------------------------------

class TestAuditServiceInitializes:
    """test_audit_service_initializes: service constructs without errors."""

    def test_audit_service_initializes(self):
        svc = Phase9LabelAuditService()
        assert svc is not None
        assert svc.df is None
        assert svc._manifest_loaded is False

    def test_audit_service_loads_nonexistent_csv_gracefully(self, tmp_path):
        """Missing CSV should trigger fallback, not crash."""
        svc = Phase9LabelAuditService()
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            svc.load_manifest(tmp_path / "does_not_exist.csv")
            assert any("synthetic" in str(warning.message).lower() for warning in w)
        assert svc._manifest_loaded is False

    def test_audit_service_loads_real_csv(self, service_with_manifest):
        assert service_with_manifest._manifest_loaded is True
        assert service_with_manifest.df is not None
        assert len(service_with_manifest.df) == 20


class TestInfiltrationAnalysisReturnsDict:
    """test_infiltration_analysis_returns_dict."""

    REQUIRED_KEYS = {
        "total_images",
        "pneumonia_positive",
        "infiltration_positive",
        "both_pneu_and_infiltration",
        "only_infiltration_not_pneumonia",
        "overlap_rate_within_pneumonia",
        "estimated_label_noise_rate",
        "source",
        "methodology_note",
    }

    def test_infiltration_analysis_returns_dict_synthetic(self, service_no_manifest):
        result = service_no_manifest.pneumonia_infiltration_overlap_analysis()
        assert isinstance(result, dict)
        assert self.REQUIRED_KEYS.issubset(result.keys()), (
            f"Missing keys: {self.REQUIRED_KEYS - result.keys()}"
        )

    def test_infiltration_analysis_returns_dict_real(self, service_with_manifest):
        result = service_with_manifest.pneumonia_infiltration_overlap_analysis()
        assert isinstance(result, dict)
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_infiltration_counts_non_negative(self, service_with_manifest):
        result = service_with_manifest.pneumonia_infiltration_overlap_analysis()
        for key in ("pneumonia_positive", "infiltration_positive",
                    "both_pneu_and_infiltration", "only_infiltration_not_pneumonia"):
            assert result[key] >= 0, f"{key} must be non-negative"

    def test_overlap_rate_in_unit_interval(self, service_with_manifest):
        result = service_with_manifest.pneumonia_infiltration_overlap_analysis()
        assert 0.0 <= result["overlap_rate_within_pneumonia"] <= 1.0
        assert 0.0 <= result["estimated_label_noise_rate"] <= 1.0

    def test_infiltration_known_values(self, service_with_manifest):
        """With tiny manifest: Pneumonia=1 for rows 0-4, Infiltration=1 for rows 0-11."""
        result = service_with_manifest.pneumonia_infiltration_overlap_analysis()
        assert result["pneumonia_positive"] == 5
        assert result["infiltration_positive"] == 12
        assert result["both_pneu_and_infiltration"] == 5  # all pneumonia rows have infiltration
        assert result["only_infiltration_not_pneumonia"] == 7  # rows 5–11


class TestViewAnalysisReturnsExpectedKeys:
    """test_view_analysis_returns_expected_keys: AP, PA, OTHER keys present."""

    def test_view_analysis_has_ap_pa_other_synthetic(self, service_no_manifest):
        result = service_no_manifest.acquisition_subgroup_analysis()
        assert "AP" in result
        assert "PA" in result
        assert "OTHER" in result

    def test_view_analysis_has_ap_pa_other_real(self, service_with_manifest):
        result = service_with_manifest.acquisition_subgroup_analysis()
        assert "AP" in result
        assert "PA" in result
        assert "OTHER" in result

    def test_view_subgroup_has_count_and_fraction(self, service_with_manifest):
        result = service_with_manifest.acquisition_subgroup_analysis()
        for view in ("AP", "PA", "OTHER"):
            assert "count" in result[view]
            assert "fraction" in result[view]
            assert "class_prevalence" in result[view]
            assert result[view]["count"] >= 0
            assert 0.0 <= result[view]["fraction"] <= 1.0

    def test_view_counts_sum_to_total(self, service_with_manifest):
        result = service_with_manifest.acquisition_subgroup_analysis()
        total = sum(result[v]["count"] for v in ("AP", "PA", "OTHER"))
        assert total == len(service_with_manifest.df)

    def test_fractions_sum_to_one(self, service_with_manifest):
        result = service_with_manifest.acquisition_subgroup_analysis()
        total_frac = sum(result[v]["fraction"] for v in ("AP", "PA", "OTHER"))
        assert abs(total_frac - 1.0) < 1e-3


class TestLongitudinalRedundancySummaryValid:
    """test_longitudinal_redundancy_summary_valid: max >= mean, all counts positive."""

    def test_max_gte_mean_synthetic(self, service_no_manifest):
        result = service_no_manifest.longitudinal_redundancy_analysis()
        assert result["max_scans_per_patient"] >= result["mean_scans_per_patient"]

    def test_max_gte_mean_real(self, service_with_manifest):
        result = service_with_manifest.longitudinal_redundancy_analysis()
        assert result["max_scans_per_patient"] >= result["mean_scans_per_patient"]

    def test_all_counts_positive(self, service_with_manifest):
        result = service_with_manifest.longitudinal_redundancy_analysis()
        assert result["total_patients"] > 0
        assert result["total_images"] > 0
        assert result["mean_scans_per_patient"] > 0
        assert result["median_scans_per_patient"] > 0
        assert result["max_scans_per_patient"] > 0

    def test_top_n_counts_non_empty(self, service_with_manifest):
        result = service_with_manifest.longitudinal_redundancy_analysis(top_n=5)
        assert len(result["top_n_scan_counts"]) > 0

    def test_top_n_counts_descending(self, service_with_manifest):
        result = service_with_manifest.longitudinal_redundancy_analysis(top_n=5)
        counts = result["top_n_scan_counts"]
        for i in range(len(counts) - 1):
            assert counts[i] >= counts[i + 1], "top_n counts should be descending"

    def test_redundancy_ratio_consistent(self, service_with_manifest):
        result = service_with_manifest.longitudinal_redundancy_analysis()
        expected_ratio = result["max_scans_per_patient"] / result["mean_scans_per_patient"]
        assert abs(result["redundancy_ratio"] - expected_ratio) < 0.2


class TestExpertReviewListNoRelabeling:
    """test_expert_review_list_no_relabeling: candidate list has only flag reasons, no new labels."""

    def test_no_new_label_columns(self, service_with_manifest):
        df = service_with_manifest.create_expert_review_candidate_list(n=200)
        # Only allowed columns: image_id and suggested_review_reason
        assert set(df.columns) == {"image_id", "suggested_review_reason"}

    def test_no_relabeling_in_reasons(self, service_with_manifest):
        df = service_with_manifest.create_expert_review_candidate_list(n=200)
        # Reasons should not contain label assignments like "label = 1" or "relabel"
        for reason in df["suggested_review_reason"]:
            lower = reason.lower()
            assert "relabel" not in lower, f"Found relabeling language: {reason}"
            assert "new label" not in lower, f"Found relabeling language: {reason}"
            assert "label changed" not in lower, f"Found relabeling language: {reason}"

    def test_reasons_are_strings(self, service_with_manifest):
        df = service_with_manifest.create_expert_review_candidate_list(n=200)
        for reason in df["suggested_review_reason"]:
            assert isinstance(reason, str)
            assert len(reason) > 0

    def test_image_ids_are_strings(self, service_with_manifest):
        df = service_with_manifest.create_expert_review_candidate_list(n=200)
        for img_id in df["image_id"]:
            assert isinstance(img_id, str)
            assert len(img_id) > 0

    def test_no_duplicate_image_ids(self, service_with_manifest):
        df = service_with_manifest.create_expert_review_candidate_list(n=200)
        assert df["image_id"].nunique() == len(df), "image_ids must be unique in candidate list"

    def test_synthetic_fallback_has_correct_schema(self, service_no_manifest):
        df = service_no_manifest.create_expert_review_candidate_list(n=50)
        assert set(df.columns) == {"image_id", "suggested_review_reason"}


class TestExpertReviewListSizeBounded:
    """test_expert_review_list_size_bounded: candidate list len <= 200."""

    def test_size_bounded_200(self, service_with_manifest):
        df = service_with_manifest.create_expert_review_candidate_list(n=200)
        assert len(df) <= 200

    def test_size_bounded_custom_n(self, service_with_manifest):
        for n in (10, 50, 100, 200):
            df = service_with_manifest.create_expert_review_candidate_list(n=n)
            assert len(df) <= n, f"Expected <= {n} rows, got {len(df)}"

    def test_size_bounded_synthetic(self, service_no_manifest):
        df = service_no_manifest.create_expert_review_candidate_list(n=200)
        assert len(df) <= 200

    def test_returns_dataframe(self, service_with_manifest):
        result = service_with_manifest.create_expert_review_candidate_list(n=200)
        assert isinstance(result, pd.DataFrame)

    def test_empty_safe(self):
        """Service with no data should still return valid empty-ish DataFrame."""
        svc = Phase9LabelAuditService()
        df = svc.create_expert_review_candidate_list(n=200)
        assert isinstance(df, pd.DataFrame)
        assert len(df) <= 200
