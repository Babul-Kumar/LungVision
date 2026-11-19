"""
LungVision AI — Phase 8.1 Volumetry Mathematical Verification & Divergence Theorem Suite
Test File: backend/tests/test_phase8_1_volumetry_mathematics.py

Validates the discrete Divergence Theorem:
  V = 1/6 * sum_{(a,b,c) in F} a . (b x c)

Mathematical Theorems Tested:
1. Exact analytical volume on canonical geometries (cubes, rectangular prisms)
2. Translation Invariance: V(S + t) = V(S) for closed surfaces
3. Translation Discrepancy on Open Surfaces: Proof that divergence volume is undefined on open meshes
4. Rotation Invariance: V(R * S) = V(S) for arbitrary 3D rotation R in SO(3)
5. Scaling Law: V(s * S) = s^3 * V(S) for isotropic scale factor s > 0
6. Volumetric Additivity: V_total = V_left + V_right on separate non-overlapping lung meshes
7. Winding Sensitivity: Inverting triangle winding reverses the sign of the divergence volume
"""

import math
import numpy as np
import pytest
import trimesh

from backend.app.config import BASE_DIR


def compute_divergence_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Computes signed volume via discrete Divergence Theorem (Gauss's Theorem)."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross_prod = np.cross(v1, v2)
    signed_vol = np.sum(v0 * cross_prod) / 6.0
    return float(signed_vol)


def create_closed_box(dx: float, dy: float, dz: float):
    """Creates a closed rectangular cuboid with dimensions dx, dy, dz."""
    hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
    vertices = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz]
    ], dtype=np.float64)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],  # -Z
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 1, 5], [0, 5, 4],  # -Y
        [2, 3, 7], [2, 7, 6],  # +Y
        [0, 4, 7], [0, 7, 3],  # -X
        [1, 2, 6], [1, 6, 5],  # +X
    ], dtype=np.int32)
    return vertices, faces


def test_divergence_theorem_cube_10mm():
    """10mm cube must have exact volume of 1,000.0 mm^3 (1.0 mL)."""
    v, f = create_closed_box(10.0, 10.0, 10.0)
    vol = compute_divergence_volume(v, f)
    assert math.isclose(vol, 1000.0, rel_tol=1e-9)


def test_divergence_theorem_cube_20mm():
    """20mm cube must have exact volume of 8,000.0 mm^3 (8.0 mL)."""
    v, f = create_closed_box(20.0, 20.0, 20.0)
    vol = compute_divergence_volume(v, f)
    assert math.isclose(vol, 8000.0, rel_tol=1e-9)


def test_divergence_theorem_box_10x20x30mm():
    """10x20x30mm box must have exact volume of 6,000.0 mm^3 (6.0 mL)."""
    v, f = create_closed_box(10.0, 20.0, 30.0)
    vol = compute_divergence_volume(v, f)
    assert math.isclose(vol, 6000.0, rel_tol=1e-9)


def test_translation_invariance_closed_mesh():
    """Closed surface volume must be strictly invariant under spatial translation."""
    v, f = create_closed_box(10.0, 20.0, 30.0)
    v_origin = v.copy()
    v_trans = v + np.array([123.456, -789.012, 456.789])

    vol_orig = compute_divergence_volume(v_origin, f)
    vol_trans = compute_divergence_volume(v_trans, f)

    assert math.isclose(vol_orig, vol_trans, rel_tol=1e-9)


def test_translation_discrepancy_on_open_mesh():
    """
    Mathematical Proof Test:
    On an open surface (boundary != 0), the Divergence Theorem is invalid and
    translating the surface changes the calculated volume drastically.
    """
    v, f = create_closed_box(10.0, 20.0, 30.0)
    f_open = f[:-1]  # Remove 1 triangular face

    vol_open_origin = compute_divergence_volume(v, f_open)
    vol_open_trans = compute_divergence_volume(v + np.array([100.0, 100.0, 100.0]), f_open)

    # Discrepancy must be large, demonstrating why watertightness is a prerequisite
    assert abs(vol_open_origin - vol_open_trans) > 100.0


def test_rotation_invariance_closed_mesh():
    """Closed surface volume must be invariant under 3D spatial rotation."""
    v, f = create_closed_box(10.0, 20.0, 30.0)

    # Euler rotation matrix (yaw 30 deg, pitch 45 deg, roll 60 deg)
    alpha, beta, gamma = np.radians(30), np.radians(45), np.radians(60)
    Rz = np.array([[np.cos(alpha), -np.sin(alpha), 0], [np.sin(alpha), np.cos(alpha), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(beta), 0, np.sin(beta)], [0, 1, 0], [-np.sin(beta), 0, np.cos(beta)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(gamma), -np.sin(gamma)], [0, np.sin(gamma), np.cos(gamma)]])
    R = Rz @ Ry @ Rx

    v_rot = v @ R.T
    vol_orig = compute_divergence_volume(v, f)
    vol_rot = compute_divergence_volume(v_rot, f)

    assert math.isclose(vol_orig, vol_rot, rel_tol=1e-8)


def test_scaling_law_closed_mesh():
    """Scaling surface vertices by factor s scales volume by s^3."""
    v, f = create_closed_box(10.0, 10.0, 10.0)
    scale = 2.5
    v_scaled = v * scale

    vol_orig = compute_divergence_volume(v, f)
    vol_scaled = compute_divergence_volume(v_scaled, f)

    expected_scaled = vol_orig * (scale ** 3)
    assert math.isclose(vol_scaled, expected_scaled, rel_tol=1e-8)


def test_winding_sensitivity():
    """Reversing the face winding order negates the signed divergence volume."""
    v, f = create_closed_box(10.0, 20.0, 30.0)
    f_inverted = f[:, [0, 2, 1]]

    vol_pos = compute_divergence_volume(v, f)
    vol_neg = compute_divergence_volume(v, f_inverted)

    assert math.isclose(vol_pos, -vol_neg, rel_tol=1e-9)


def test_reference_lungs_volumetric_additivity():
    """Left lung volume + Right lung volume must equal Total Bilateral volume."""
    viewer_dir = BASE_DIR / "Viewer Result"
    m_left = trimesh.load(str(viewer_dir / "lungvision_left_lung.obj"), process=False)
    m_right = trimesh.load(str(viewer_dir / "lungvision_right_lung.obj"), process=False)
    m_both = trimesh.load(str(viewer_dir / "lungvision_both_lungs.obj"), process=False)

    vol_l = abs(compute_divergence_volume(np.asarray(m_left.vertices), np.asarray(m_left.faces))) / 1000.0
    vol_r = abs(compute_divergence_volume(np.asarray(m_right.vertices), np.asarray(m_right.faces))) / 1000.0
    vol_both = abs(compute_divergence_volume(np.asarray(m_both.vertices), np.asarray(m_both.faces))) / 1000.0

    # Must agree within 0.01 mL
    assert math.isclose(vol_l + vol_r, vol_both, abs_tol=0.01)
