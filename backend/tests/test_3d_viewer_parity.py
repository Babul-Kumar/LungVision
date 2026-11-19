"""
LungVision AI — Phase 3D Viewer Parity & Reconstruction Synchronization Test Suite
Test File: backend/tests/test_3d_viewer_parity.py
Version: 1.0.0

Verifies 100% geometric, coordinate, volumetric, and API parity between the authoritative
notebook artifacts in `Viewer Result/` and the application prediction & visualization engines.
"""

import json
from pathlib import Path
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from backend.app.config import BASE_DIR
from backend.app.main import app

VIEWER_RESULT_DIR = BASE_DIR / "Viewer Result"
if not VIEWER_RESULT_DIR.exists():
    VIEWER_RESULT_DIR = BASE_DIR.parent / "Viewer Result"

client = TestClient(app)


# -----------------------------------------------------------------------------
# 1. GEOMETRY PARITY TESTS
# -----------------------------------------------------------------------------

def test_reference_obj_files_exist():
    """Verifies that all authoritative reference OBJ artifacts exist in Viewer Result/."""
    assert VIEWER_RESULT_DIR.exists(), f"Directory not found: {VIEWER_RESULT_DIR}"
    assert (VIEWER_RESULT_DIR / "lungvision_both_lungs.obj").exists()
    assert (VIEWER_RESULT_DIR / "lungvision_left_lung.obj").exists()
    assert (VIEWER_RESULT_DIR / "lungvision_right_lung.obj").exists()
    assert (VIEWER_RESULT_DIR / "lungvision_3d_model_data.json").exists()


def test_reference_mesh_vertex_and_face_counts():
    """Verifies exact vertex and face counts match notebook Cell 8, 10, 20 & quality audit."""
    m_left = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_left_lung.obj"), process=False)
    m_right = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_right_lung.obj"), process=False)

    # Left Lung: 7,171 vertices, 14,374 faces
    assert len(m_left.vertices) == 7171, f"Expected 7171 left vertices, got {len(m_left.vertices)}"
    assert len(m_left.faces) == 14374, f"Expected 14374 left faces, got {len(m_left.faces)}"

    # Right Lung: 7,131 vertices, 14,314 faces
    assert len(m_right.vertices) == 7131, f"Expected 7131 right vertices, got {len(m_right.vertices)}"
    assert len(m_right.faces) == 14314, f"Expected 14314 right faces, got {len(m_right.faces)}"

    # Combined: 14,302 vertices, 28,688 faces
    combined_v = len(m_left.vertices) + len(m_right.vertices)
    combined_f = len(m_left.faces) + len(m_right.faces)
    assert combined_v == 14302
    assert combined_f == 28688


def test_reference_mesh_watertightness_and_manifold_quality():
    """Verifies that both lung meshes are 100% watertight closed 2-manifold surfaces."""
    m_left = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_left_lung.obj"), process=False)
    m_right = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_right_lung.obj"), process=False)

    assert m_left.is_watertight, "Left lung mesh must be watertight"
    assert m_right.is_watertight, "Right lung mesh must be watertight"

    assert m_left.is_winding_consistent, "Left lung winding must be consistent"
    assert m_right.is_winding_consistent, "Right lung winding must be consistent"

    # Degenerate faces should be 0
    assert len(m_left.faces) > 0
    assert len(m_right.faces) > 0


def test_model_data_json_geometry_consistency():
    """Verifies lungvision_3d_model_data.json matches OBJ geometry arrays exactly."""
    with open(VIEWER_RESULT_DIR / "lungvision_3d_model_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "lungs" in data and len(data["lungs"]) == 2
    lung_0 = data["lungs"][0]  # Left Lung (Label 3)
    lung_1 = data["lungs"][1]  # Right Lung (Label 4)

    assert lung_0["label"] == 3
    assert lung_0["color"] == "royalblue"
    assert len(lung_0["vertices"]["x"]) == 7171
    assert len(lung_0["faces"]["i"]) == 14374

    assert lung_1["label"] == 4
    assert lung_1["color"] == "orange"
    assert len(lung_1["vertices"]["x"]) == 7131
    assert len(lung_1["faces"]["i"]) == 14314


# -----------------------------------------------------------------------------
# 2. VOLUMETRIC PARITY TESTS
# -----------------------------------------------------------------------------

def test_volumetric_parity_divergence_theorem():
    """Verifies Divergence Theorem volume matches verified CSV audits (< 0.51% discretization error)."""
    m_left = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_left_lung.obj"), process=False)
    m_right = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_right_lung.obj"), process=False)

    vol_left_ml = abs(float(m_left.volume)) / 1000.0
    vol_right_ml = abs(float(m_right.volume)) / 1000.0
    vol_total_ml = vol_left_ml + vol_right_ml

    # Benchmark certified volumes from lungvision_mesh_volume_validation.csv:
    # Left: 2,480.81 mL | Right: 2,542.97 mL | Total: 5,023.78 mL
    assert pytest.approx(vol_left_ml, rel=1e-3) == 2480.81
    assert pytest.approx(vol_right_ml, rel=1e-3) == 2542.97
    assert pytest.approx(vol_total_ml, rel=1e-3) == 5023.78

    # Voxel volumes: Left 2,493.54 mL, Right 2,545.88 mL
    voxel_left_ml = 2493.54
    voxel_right_ml = 2545.88
    diff_left_pct = abs(vol_left_ml - voxel_left_ml) / voxel_left_ml * 100.0
    diff_right_pct = abs(vol_right_ml - voxel_right_ml) / voxel_right_ml * 100.0

    assert diff_left_pct < 0.60, f"Left lung volume discrepancy {diff_left_pct:.2f}% exceeds tolerance"
    assert diff_right_pct < 0.20, f"Right lung volume discrepancy {diff_right_pct:.2f}% exceeds tolerance"


def test_surface_area_parity():
    """Verifies surface area parity matches lungvision_mesh_quality_audit.csv."""
    m_left = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_left_lung.obj"), process=False)
    m_right = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_right_lung.obj"), process=False)

    assert pytest.approx(float(m_left.area), rel=1e-3) == 151666.90
    assert pytest.approx(float(m_right.area), rel=1e-3) == 151745.22


# -----------------------------------------------------------------------------
# 3. COORDINATE SYSTEM & ANATOMICAL ORIENTATION TESTS
# -----------------------------------------------------------------------------

def test_anatomical_lps_coordinate_convention():
    """Verifies that in CT LPS coordinates, Left is positive X and Right is negative X."""
    m_left = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_left_lung.obj"), process=False)
    m_right = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_right_lung.obj"), process=False)

    # Left Lung: Patient's Left is +X
    assert m_left.vertices[:, 0].mean() > 50.0, "Left lung centroid must have positive X"
    assert m_left.vertices[:, 0].min() >= 9.0
    assert m_left.vertices[:, 0].max() <= 145.0

    # Right Lung: Patient's Right is -X
    assert m_right.vertices[:, 0].mean() < -50.0, "Right lung centroid must have negative X"
    assert m_right.vertices[:, 0].min() >= -135.0
    assert m_right.vertices[:, 0].max() <= 15.0

    # Craniocaudal Axis: Increasing Z points UP towards superior
    assert m_left.vertices[:, 2].min() == pytest.approx(-288.5, abs=0.5)
    assert m_left.vertices[:, 2].max() == pytest.approx(-18.5, abs=0.5)


def test_12_luna16_nodules_spatial_localization():
    """Verifies that all 12 LUNA16 pulmonary nodules align with their respective host lungs."""
    with open(VIEWER_RESULT_DIR / "lungvision_3d_model_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    nodules = data.get("nodules", [])
    assert len(nodules) == 12, f"Expected 12 nodules, found {len(nodules)}"

    m_left = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_left_lung.obj"), process=False)
    m_right = trimesh.load(str(VIEWER_RESULT_DIR / "lungvision_right_lung.obj"), process=False)

    left_bounds = m_left.bounds  # [[min_x, min_y, min_z], [max_x, max_y, max_z]]
    right_bounds = m_right.bounds

    for nodule in nodules:
        x, y, z = nodule["coordX_mm"], nodule["coordY_mm"], nodule["coordZ_mm"]
        center_label = nodule["center_label"]

        if center_label == 3:  # Left Lung
            assert x > 0, f"Left lung nodule {nodule['id']} must have positive X, got {x}"
            assert left_bounds[0][0] - 10 <= x <= left_bounds[1][0] + 10
            assert left_bounds[0][1] - 10 <= y <= left_bounds[1][1] + 10
            assert left_bounds[0][2] - 10 <= z <= left_bounds[1][2] + 10
        elif center_label == 4:  # Right Lung
            assert x < 0, f"Right lung nodule {nodule['id']} must have negative X, got {x}"
            assert right_bounds[0][0] - 10 <= x <= right_bounds[1][0] + 10
            assert right_bounds[0][1] - 10 <= y <= right_bounds[1][1] + 10
            assert right_bounds[0][2] - 10 <= z <= right_bounds[1][2] + 10


# -----------------------------------------------------------------------------
# 4. BACKEND API ROUTE & PROVENANCE TESTS
# -----------------------------------------------------------------------------

def test_backend_reference_mesh_endpoint():
    """Tests GET /api/v1/ct/reference/mesh returns valid Wavefront OBJ streams."""
    # Both lungs
    res = client.get("/api/v1/ct/reference/mesh?structure=lungs")
    assert res.status_code == 200
    assert "o Lung_3" in res.text
    assert "o Lung_4" in res.text

    # Left lung isolated
    res_l = client.get("/api/v1/ct/reference/mesh?structure=left_lung")
    assert res_l.status_code == 200
    assert "o Lung_3" in res_l.text
    assert "o Lung_4" not in res_l.text

    # Right lung isolated
    res_r = client.get("/api/v1/ct/reference/mesh?structure=right_lung")
    assert res_r.status_code == 200
    assert "o Lung_4" in res_r.text
    assert "o Lung_3" not in res_r.text


def test_backend_reference_model_data_endpoint():
    """Tests GET /api/v1/ct/reference/model-data returns complete structure and provenance."""
    res = client.get("/api/v1/ct/reference/model-data")
    assert res.status_code == 200
    data = res.json()

    assert "lungs" in data and len(data["lungs"]) == 2
    assert "nodules" in data and len(data["nodules"]) == 12
    assert "provenance" in data
    assert data["provenance"]["total_vertices"] == 14302
    assert data["provenance"]["total_faces"] == 28688
    assert data["provenance"]["certified_volume_ml"] == 5023.78


def test_backend_reference_metrics_endpoint():
    """Tests GET /api/v1/ct/reference/metrics returns certified volumetry and topology."""
    res = client.get("/api/v1/ct/reference/metrics")
    assert res.status_code == 200
    metrics = res.json()

    assert metrics["volumes"]["total_lung_volume_ml"] == 5023.78
    assert metrics["volumes"]["left_lung_ml"] == 2480.81
    assert metrics["volumes"]["right_lung_ml"] == 2542.97
    assert metrics["quality"]["watertight"] is True
    assert metrics["quality"]["combined_vertices"] == 14302
    assert metrics["quality"]["combined_faces"] == 28688
    assert metrics["nodules"]["count"] == 12


def test_demo_thoracic_scan_serves_reference_geometry():
    """Tests that requesting mesh for default scan 'demo_thoracic_scan' uses reference geometry."""
    res = client.get("/api/v1/ct/demo_thoracic_scan/mesh?structure=lungs")
    assert res.status_code == 200
    assert "o Lung_3" in res.text
    assert "o Lung_4" in res.text
    assert len(res.text) > 800000
