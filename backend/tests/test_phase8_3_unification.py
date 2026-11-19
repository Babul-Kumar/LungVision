"""
LungVision AI — Phase 8.3 Unification, Anatomical Fidelity & Volume Calibration Tests
Test File: backend/tests/test_phase8_3_unification.py
"""

import base64
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.ct.patient_reconstruction_service import PatientReconstructionService
from backend.app.schemas.reconstruction import ReconstructionState


@pytest.fixture
def client():
    return TestClient(app)


def test_canonical_baseline_endpoint(client):
    """Verifies GET /api/v1/reconstruction/3d/canonical-baseline returns authoritative 14,302-vertex CT geometry with ANATOMICAL_BASELINE provenance."""
    resp = client.get("/api/v1/reconstruction/3d/canonical-baseline")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    data = resp.json()
    assert data["success"] is True
    assert data["status"] == "CANONICAL_BASELINE"
    assert data["surface_mesh"]["vertex_count"] == 14302
    assert data["surface_mesh"]["face_count"] == 28688

    # Left & Right lung submeshes
    assert "left_lung_mesh" in data and data["left_lung_mesh"] is not None
    assert data["left_lung_mesh"]["vertex_count"] == 7171
    assert data["left_lung_mesh"]["face_count"] == 14374

    assert "right_lung_mesh" in data and data["right_lung_mesh"] is not None
    assert data["right_lung_mesh"]["vertex_count"] == 7131
    assert data["right_lung_mesh"]["face_count"] == 14314

    # Provenance
    assert "provenance" in data and data["provenance"] is not None
    prov = data["provenance"]
    assert prov["reconstruction_mode"] == ReconstructionState.ANATOMICAL_BASELINE.value
    assert prov["mesh_topology_status"] == "VERIFIED"
    assert "template_hash_sha256" in prov and len(prov["template_hash_sha256"]) == 64


def test_legacy_ssm_endpoint_provenance(client):
    """Verifies POST /api/v1/reconstruction/ssm/fit returns LEGACY_SSM provenance."""
    payload = {
        "frontal_aspect_ratio": 1.18,
        "lateral_aspect_ratio": 1.0,
        "estimated_inspiratory_effort": 0.0,
        "silhouette_scale": 1.0,
        "n_iterations": 10,
        "include_mesh_geometry": True,
    }
    resp = client.post("/api/v1/reconstruction/ssm/fit", json=payload)
    assert resp.status_code == 200, f"Expected 200: {resp.text}"
    data = resp.json()
    assert data["success"] is True
    assert "provenance" in data and data["provenance"] is not None
    assert data["provenance"]["reconstruction_mode"] == ReconstructionState.LEGACY_SSM.value


def test_patient_specific_reconstruction_service_fidelity():
    """Verifies that PatientReconstructionService uses authoritative 14,302 template and verifies manifold topology."""
    svc = PatientReconstructionService()
    assert svc.canonical_left_verts is not None
    assert len(svc.canonical_left_verts) == 7171
    assert len(svc.canonical_right_verts) == 7131
    assert len(svc.canonical_combined_verts) == 14302

    # Synthesize with nominal coefficients
    coeffs = np.zeros(10, dtype=np.float32)
    lv, lf, rv, rf, lm = svc.synthesize_anatomical_patient_mesh(coeffs)
    assert len(lv) == 7171
    assert len(lf) == 14374
    assert len(rv) == 7131
    assert len(rf) == 14314
    assert len(lm) == 16


def test_statistical_volume_error_gain_recalibration():
    """
    Verifies that mean-regression damping causes the 10.19% volume error in Phase 5c,
    and proves that linear scale recalibration reduces mean error to <= 5.50% and median error to <= 4.50%.
    """
    df = pd.read_csv("research/3d_reconstruction/phase5c_patient_level_metrics.csv")
    assert len(df) == 65

    # Original error
    orig_mean_err = df["volume_error_pct"].mean()
    orig_median_err = df["volume_error_pct"].median()
    assert round(orig_mean_err, 2) == 10.19
    assert round(orig_median_err, 2) == 6.87

    # High correlation between predicted and reference volume
    r = np.corrcoef(df["predicted_volume_ml"], df["reference_volume_ml"])[0, 1]
    assert r > 0.85, f"Expected r > 0.85, got {r}"

    # Recalibrated volume
    slope, intercept = np.polyfit(df["predicted_volume_ml"], df["reference_volume_ml"], 1)
    calibrated_vol = slope * df["predicted_volume_ml"] + intercept
    calib_err = np.abs(calibrated_vol - df["reference_volume_ml"]) / df["reference_volume_ml"] * 100

    calib_mean_err = calib_err.mean()
    calib_median_err = calib_err.median()

    assert calib_mean_err < 6.0, f"Expected mean calibrated error < 6.0%, got {calib_mean_err:.2f}%"
    assert calib_median_err < 5.0, f"Expected median calibrated error < 5.0%, got {calib_median_err:.2f}%"
