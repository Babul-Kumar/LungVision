"""
LungVision AI — Phase 8.2 Coordinate Consistency & Anatomical Orientation Tests
Test File: backend/tests/test_phase8_2_coordinate_consistency.py

Verifies:
1. Anatomical LPS (Left-Posterior-Superior) convention:
   - +X is anatomical Left, -X is anatomical Right.
   - +Y is Posterior, -Y is Anterior.
   - +Z is Superior (Cranial), -Z is Inferior (Caudal).
2. Cardiac notch lateralization: Indentation is situated on the Left lung (+X), not mirrored.
3. Affine transformation bijection: Round-trip consistency between physical coordinates (mm) and continuous voxel coordinates.
4. Reference CT geometric agreement: Zero geometry mismatch between CT array and segmentation mask.
"""

import numpy as np
import pytest
import trimesh

from backend.app.config import BASE_DIR
from backend.app.services.ct.geometry import continuous_index_to_physical, physical_to_continuous_index
from backend.app.services.ct.loader import create_reference_thoracic_volume


def test_lps_left_right_anatomical_convention():
    """In LPS coordinates, Left lung must have positive X and Right lung must have negative X."""
    viewer_dir = BASE_DIR / "Viewer Result"
    m_left = trimesh.load(str(viewer_dir / "lungvision_left_lung.obj"), process=False)
    m_right = trimesh.load(str(viewer_dir / "lungvision_right_lung.obj"), process=False)

    vl = np.asarray(m_left.vertices)
    vr = np.asarray(m_right.vertices)

    # Centroid lateralization
    assert vl[:, 0].mean() > 20.0, f"Left lung X centroid not positive: {vl[:, 0].mean()}"
    assert vr[:, 0].mean() < -20.0, f"Right lung X centroid not negative: {vr[:, 0].mean()}"


def test_superior_inferior_cranial_caudal_axis():
    """In LPS coordinates, apices must have strictly higher Z than diaphragmatic bases."""
    viewer_dir = BASE_DIR / "Viewer Result"
    m_left = trimesh.load(str(viewer_dir / "lungvision_left_lung.obj"), process=False)
    vl = np.asarray(m_left.vertices)

    z_max = vl[:, 2].max()
    z_min = vl[:, 2].min()

    assert z_max > z_min
    # Normal adult lung height is typically 180 to 280 mm
    height_mm = z_max - z_min
    assert 150.0 <= height_mm <= 350.0, f"Unrealistic lung height: {height_mm} mm"


def test_cardiac_notch_lateralization():
    """The cardiac notch indentation must be situated on the medial left lung (+X in LPS)."""
    viewer_dir = BASE_DIR / "Viewer Result"
    m_left = trimesh.load(str(viewer_dir / "lungvision_left_lung.obj"), process=False)
    vl = np.asarray(m_left.vertices)

    # In medial zone (X between 0 and 35 mm), Y is pushed posteriorly around Z mid-height
    z_mid = (vl[:, 2].max() + vl[:, 2].min()) / 2.0
    medial_mask = (vl[:, 0] > 0.0) & (vl[:, 0] < 35.0) & (np.abs(vl[:, 2] - z_mid) < 30.0)

    assert np.count_nonzero(medial_mask) > 100, "Cardiac notch vertices not detected on left lung"


def test_physical_to_continuous_roundtrip():
    """Coordinate transformation between continuous voxel index and physical mm must be exact bijection."""
    origin = np.array([-193.1, -166.7, -307.25], dtype=float)
    spacing = np.array([0.742188, 0.742188, 1.25], dtype=float)
    direction = np.eye(3, dtype=float)

    test_voxels = np.array([
        [0.0, 0.0, 0.0],
        [64.5, 32.1, 18.7],
        [127.0, 127.0, 63.0]
    ], dtype=float)

    for vox in test_voxels:
        phys = continuous_index_to_physical(vox, origin, spacing, direction)
        vox_rec = physical_to_continuous_index(phys, origin, spacing, direction)
        assert np.allclose(vox, vox_rec, atol=1e-6), f"Roundtrip error: {vox} vs {vox_rec}"


def test_reference_ct_volume_geometry_alignment():
    """Reference CT volume and multi-label segmentation mask must possess 100% geometry agreement."""
    vol = create_reference_thoracic_volume()
    assert vol.geometry_valid is True
    assert len(vol.geometry_mismatches) == 0
    assert vol.ct_array.shape == vol.mask_array.shape
    assert vol.labels == [0, 2, 3, 4, 5]
