"""
LungVision AI — Phase 8.1 Adversarial 3D Mesh Topology & Integrity Tests
Test File: backend/tests/test_phase8_1_adversarial_topology.py

Validates 3D mesh representations against the 6 canonical failure modes:
1. Valid closed geometry (watertight, manifold, Euler characteristic)
2. Open boundary surface (missing faces -> NOT_WATERTIGHT)
3. Duplicate faces -> INVALID_MESH
4. Degenerate faces -> INVALID_MESH
5. Disconnected components mismatch -> INVALID_MESH
6. Non-finite / NaN coordinates -> INVALID_MESH

Also validates authoritative LIDC-IDRI reference lung meshes and patient reconstruction deformation robustness.
"""

from pathlib import Path
import numpy as np
import pytest
import trimesh

from backend.app.config import BASE_DIR
from backend.app.services.ct.mesh_service import CTMeshService
from backend.app.services.ct.patient_reconstruction_service import patient_reconstruction_service
from backend.app.schemas.reconstruction import DualViewReconstructionRequest


def create_cube_mesh(side_mm: float = 10.0):
    """Creates a canonical closed cube mesh centered at origin."""
    h = side_mm / 2.0
    vertices = np.array([
        [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
        [-h, -h,  h], [h, -h,  h], [h, h,  h], [-h, h,  h]
    ], dtype=np.float32)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],  # bottom
        [4, 5, 6], [4, 6, 7],  # top
        [0, 1, 5], [0, 5, 4],  # front
        [2, 3, 7], [2, 7, 6],  # back
        [0, 4, 7], [0, 7, 3],  # left
        [1, 2, 6], [1, 6, 5],  # right
    ], dtype=np.int32)
    return vertices, faces


def test_audit_mesh_topology_closed_cube_verified():
    """A valid closed cube must evaluate to VERIFIED status with zero boundary edges and Euler=2."""
    v, f = create_cube_mesh(10.0)
    audit = CTMeshService.audit_mesh_topology(v, f, expected_components=1)

    assert audit["status"] == "VERIFIED"
    assert audit["is_watertight"] is True
    assert audit["is_manifold"] is True
    assert audit["is_winding_consistent"] is True
    assert audit["boundary_edge_count"] == 0
    assert audit["non_manifold_edge_count"] == 0
    assert audit["degenerate_face_count"] == 0
    assert audit["duplicate_face_count"] == 0
    assert audit["connected_component_count"] == 1
    assert audit["euler_number"] == 2
    assert audit["has_finite_coordinates"] is True


def test_audit_mesh_topology_open_cube_not_watertight():
    """An open surface missing even 1 face must evaluate to NOT_WATERTIGHT with boundary edges > 0."""
    v, f = create_cube_mesh(10.0)
    # Remove last face
    f_open = f[:-1]
    audit = CTMeshService.audit_mesh_topology(v, f_open, expected_components=1)

    assert audit["status"] == "NOT_WATERTIGHT"
    assert audit["is_watertight"] is False
    assert audit["boundary_edge_count"] > 0


def test_audit_mesh_topology_duplicate_faces_invalid():
    """Mesh with duplicate faces must evaluate to INVALID_MESH."""
    v, f = create_cube_mesh(10.0)
    f_dup = np.vstack([f, f[0:1]])
    audit = CTMeshService.audit_mesh_topology(v, f_dup, expected_components=1)

    assert audit["status"] == "INVALID_MESH"
    assert audit["duplicate_face_count"] == 1


def test_audit_mesh_topology_degenerate_faces_invalid():
    """Mesh with repeated vertex indices in a face must evaluate to INVALID_MESH."""
    v, f = create_cube_mesh(10.0)
    f_degen = f.copy()
    f_degen[0] = [0, 0, 1]  # degenerate repeated vertex
    audit = CTMeshService.audit_mesh_topology(v, f_degen, expected_components=1)

    assert audit["status"] == "INVALID_MESH"
    assert audit["degenerate_face_count"] >= 1


def test_audit_mesh_topology_disconnected_components_invalid():
    """Mesh with 2 disconnected cubes when expected_components=1 must evaluate to INVALID_MESH."""
    v1, f1 = create_cube_mesh(10.0)
    v2, f2 = create_cube_mesh(10.0)
    v2_trans = v2 + np.array([50.0, 0.0, 0.0], dtype=np.float32)

    v_two = np.vstack([v1, v2_trans])
    f_two = np.vstack([f1, f2 + len(v1)])

    audit = CTMeshService.audit_mesh_topology(v_two, f_two, expected_components=1)
    assert audit["status"] == "INVALID_MESH"
    assert audit["connected_component_count"] == 2


def test_audit_mesh_topology_nan_coordinates_invalid():
    """Mesh containing NaN or Inf coordinates must evaluate to INVALID_MESH."""
    v, f = create_cube_mesh(10.0)
    v_nan = v.copy()
    v_nan[0, 0] = np.nan

    audit = CTMeshService.audit_mesh_topology(v_nan, f, expected_components=1)
    assert audit["status"] == "INVALID_MESH"
    assert audit["has_finite_coordinates"] is False


def test_audit_mesh_topology_reference_left_lung_verified():
    """Authoritative Left Lung mesh from Viewer Result must evaluate to VERIFIED."""
    viewer_dir = BASE_DIR / "Viewer Result"
    left_obj = viewer_dir / "lungvision_left_lung.obj"
    assert left_obj.exists()

    m = trimesh.load(str(left_obj), process=False)
    audit = CTMeshService.audit_mesh_topology(
        np.asarray(m.vertices, dtype=np.float32),
        np.asarray(m.faces, dtype=np.int32),
        expected_components=1
    )
    assert audit["status"] == "VERIFIED"
    assert audit["is_watertight"] is True
    assert audit["boundary_edge_count"] == 0
    assert audit["non_manifold_edge_count"] == 0
    assert audit["connected_component_count"] == 1


def test_audit_mesh_topology_reference_right_lung_verified():
    """Authoritative Right Lung mesh from Viewer Result must evaluate to VERIFIED."""
    viewer_dir = BASE_DIR / "Viewer Result"
    right_obj = viewer_dir / "lungvision_right_lung.obj"
    assert right_obj.exists()

    m = trimesh.load(str(right_obj), process=False)
    audit = CTMeshService.audit_mesh_topology(
        np.asarray(m.vertices, dtype=np.float32),
        np.asarray(m.faces, dtype=np.int32),
        expected_components=1
    )
    assert audit["status"] == "VERIFIED"
    assert audit["is_watertight"] is True
    assert audit["boundary_edge_count"] == 0
    assert audit["non_manifold_edge_count"] == 0
    assert audit["connected_component_count"] == 1


def test_audit_mesh_topology_reference_both_lungs_verified():
    """Authoritative Bilateral Both Lungs mesh from Viewer Result must evaluate to VERIFIED with 2 components."""
    viewer_dir = BASE_DIR / "Viewer Result"
    both_obj = viewer_dir / "lungvision_both_lungs.obj"
    assert both_obj.exists()

    m = trimesh.load(str(both_obj), process=False)
    audit = CTMeshService.audit_mesh_topology(
        np.asarray(m.vertices, dtype=np.float32),
        np.asarray(m.faces, dtype=np.int32),
        expected_components=2
    )
    assert audit["status"] == "VERIFIED"
    assert audit["is_watertight"] is True
    assert audit["boundary_edge_count"] == 0
    assert audit["non_manifold_edge_count"] == 0
    assert audit["connected_component_count"] == 2


def test_patient_reconstruction_service_deforms_with_extreme_coefficients():
    """Extreme and NaN coefficients must be clamped safely without introducing NaNs or degenerate meshes."""
    extreme_coeffs = np.array([100.0, -100.0, np.nan, 50.0, -50.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    left_v, left_f, right_v, right_f, landmarks = patient_reconstruction_service.synthesize_anatomical_patient_mesh(extreme_coeffs)

    assert np.all(np.isfinite(left_v))
    assert np.all(np.isfinite(right_v))

    audit_l = CTMeshService.audit_mesh_topology(left_v, left_f, expected_components=1)
    audit_r = CTMeshService.audit_mesh_topology(right_v, right_f, expected_components=1)

    assert audit_l["status"] == "VERIFIED"
    assert audit_r["status"] == "VERIFIED"
    assert len(landmarks) == 16
