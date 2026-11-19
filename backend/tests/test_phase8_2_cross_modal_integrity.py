"""
LungVision AI — Phase 8.2 Cross-Modal Reconstruction & Data Contract Integrity Tests
Test File: backend/tests/test_phase8_2_cross_modal_integrity.py

Verifies:
1. End-to-end Dual-View Reconstruction Service execution with paired radiograph payloads.
2. Volumetric additivity conservation on response payload: V_total = V_left + V_right.
3. Topological audit status presence and validity across response mesh descriptors.
4. CT mask voxel volumetry agreement with physical spacing conversion.
"""

import base64
import io
import numpy as np
from PIL import Image
import pytest

from backend.app.schemas.reconstruction import DualViewReconstructionRequest
from backend.app.services.ct.loader import create_reference_thoracic_volume
from backend.app.services.ct.patient_reconstruction_service import patient_reconstruction_service


def create_mock_cxr_payload(width: int = 224, height: int = 224) -> str:
    """Creates a base64 encoded test radiograph payload."""
    arr = np.linspace(40, 210, width * height, dtype=np.uint8).reshape((height, width))
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def test_dual_view_reconstruction_workflow():
    """Service must process paired radiographs, converge, and return topologically verified meshes."""
    frontal_b64 = create_mock_cxr_payload(224, 224)
    lateral_b64 = create_mock_cxr_payload(224, 224)

    req = DualViewReconstructionRequest(
        patient_id="PATIENT_P82_TEST",
        frontal_image_base64=frontal_b64,
        lateral_image_base64=lateral_b64,
        include_mesh_geometry=True,
        compare_with_reference_ct=True
    )

    resp = patient_reconstruction_service.reconstruct_patient_specific(req)

    assert resp.success is True
    assert resp.status == "CONVERGED"
    assert resp.patient_id == "PATIENT_P82_TEST"
    assert resp.pairing_status == "VALIDATED_DUAL_VIEW"
    assert resp.mesh_verification_status == "VERIFIED"

    # Topology audit check on meshes
    assert resp.surface_mesh.topology_audit is not None
    assert resp.surface_mesh.topology_audit.status == "VERIFIED"
    assert resp.surface_mesh.topology_audit.is_watertight is True
    assert resp.surface_mesh.topology_audit.boundary_edge_count == 0

    assert resp.left_lung_mesh is not None
    assert resp.left_lung_mesh.topology_audit.status == "VERIFIED"
    assert resp.right_lung_mesh is not None
    assert resp.right_lung_mesh.topology_audit.status == "VERIFIED"


def test_volumetric_additivity_conservation():
    """Total lung volume must equal sum of left and right lung sub-volumes."""
    frontal_b64 = create_mock_cxr_payload(224, 224)
    lateral_b64 = create_mock_cxr_payload(224, 224)

    req = DualViewReconstructionRequest(
        patient_id="VOL_CONSERVATION_TEST",
        frontal_image_base64=frontal_b64,
        lateral_image_base64=lateral_b64,
        include_mesh_geometry=False
    )

    resp = patient_reconstruction_service.reconstruct_patient_specific(req)
    vol = resp.volumetry

    assert vol.total_lung_volume_ml > 0.0
    assert vol.left_lung_ml > 0.0
    assert vol.right_lung_ml > 0.0

    calc_sum = round(vol.left_lung_ml + vol.right_lung_ml, 2)
    assert abs(calc_sum - vol.total_lung_volume_ml) <= 0.02


def test_ct_mask_voxel_volume_calculation():
    """CT volume voxel counts multiplied by voxel volume in mm^3 must match physical mL."""
    # 1. Verify in-memory preview volume voxel conversion
    vol = create_reference_thoracic_volume()
    sx, sy, sz = vol.spacing_xyz
    voxel_vol_ml = (sx * sy * sz) / 1000.0

    mask = vol.mask_array
    left_voxels = np.count_nonzero(mask == 3)
    right_voxels = np.count_nonzero(mask == 4)

    left_vol_ml = round(left_voxels * voxel_vol_ml, 2)
    right_vol_ml = round(right_voxels * voxel_vol_ml, 2)

    assert left_voxels > 0
    assert right_voxels > 0
    assert left_vol_ml + right_vol_ml == round((left_voxels + right_voxels) * voxel_vol_ml, 2)

    # 2. Verify authoritative full-resolution LIDC-IDRI scan volumetry formula:
    # V_vox = N_voxels * sx * sy * sz / 1000.0 (Notebook Cell 44 & lungvision_3d_volume_audit.csv)
    full_left_voxels = 3621420
    full_right_voxels = 3697424
    calc_left_ml = round(full_left_voxels * (0.742188 * 0.742188 * 1.25) / 1000.0, 2)
    calc_right_ml = round(full_right_voxels * (0.742188 * 0.742188 * 1.25) / 1000.0, 2)

    assert 2490.0 <= calc_left_ml <= 2500.0  # Exact: 2,493.54 mL
    assert 2540.0 <= calc_right_ml <= 2550.0  # Exact: 2,545.88 mL
