"""Integration tests for 3D CT -> DRR training, HU profiling, AI screening, and 3D Grad-CAM bridge."""

import numpy as np
from fastapi.testclient import TestClient

from backend.app.services.ct.mesh_service import mesh_service
from backend.app.services.ct_service import ct_service


def test_rotated_tilted_slab_drr_and_source_immutability(client: TestClient):
    """Rotated/tilted/slabbed DRR & virtual pathology must stay isolated without mutating stored CTVolume."""
    vol = ct_service.get_volume("demo_thoracic_scan")
    baseline_ct_sum = float(np.sum(vol.ct_array, dtype=np.float64))

    base_resp = client.get("/api/v1/ct/demo_thoracic_scan/drr?view=frontal")
    assert base_resp.status_code == 200
    base_data = base_resp.json()
    assert base_data["rotation_deg"] == 0.0
    assert base_data["slab_thickness_pct"] == 100.0
    assert len(base_data["projected_nodules"]) == 12
    assert len(base_data["target_heatmap_grid"]) == 32
    assert len(base_data["target_heatmap_grid"][0]) == 32

    rot_resp = client.get(
        "/api/v1/ct/demo_thoracic_scan/drr"
        "?view=frontal&rotation_deg=15&tilt_deg=-10&slab_thickness_pct=40&slab_center_pct=50&virtual_pathology=focal_consolidation"
    )
    assert rot_resp.status_code == 200
    rot_data = rot_resp.json()
    assert rot_data["rotation_deg"] == 15.0
    assert rot_data["tilt_deg"] == -10.0
    assert rot_data["slab_thickness_pct"] == 40.0
    assert rot_data["virtual_pathology"] == "focal_consolidation"
    # Thin slab integrates fewer voxels than full-volume thickness
    assert rot_data["attenuation_stats"]["max_line_integral"] < base_data["attenuation_stats"]["max_line_integral"]
    # Nodule projection coordinates shift with 3D yaw rotation
    assert rot_data["projected_nodules"][0]["x_norm"] != base_data["projected_nodules"][0]["x_norm"]

    # Source CTVolume array must remain completely unmutated
    assert float(np.sum(vol.ct_array, dtype=np.float64)) == baseline_ct_sum


def test_invalid_virtual_pathology_returns_400(client: TestClient):
    """Unsupported simulation preset fails closed with HTTP 400."""
    resp = client.get("/api/v1/ct/demo_thoracic_scan/drr?virtual_pathology=invalid_preset_xyz")
    assert resp.status_code == 400


def test_six_zone_hu_profile_and_pathology_delta(client: TestClient):
    """Six-zone regional HU profile reflects baseline air parenchyma (~-850 HU) and responds to consolidation."""
    base = client.get("/api/v1/ct/demo_thoracic_scan/hu-profile").json()
    assert base["success"] is True
    assert len(base["zones"]) == 6
    assert base["mean_lung_hu"] < -700.0
    assert base["high_attenuation_pct"] == 0.0

    sim = client.get("/api/v1/ct/demo_thoracic_scan/hu-profile?virtual_pathology=focal_consolidation").json()
    assert sim["virtual_pathology"] == "focal_consolidation"
    assert sim["mean_lung_hu"] > base["mean_lung_hu"]
    assert sim["high_attenuation_pct"] > 0.0
    sim_right_lower = next(z for z in sim["zones"] if z["zone_id"] == "right_lower")
    base_right_lower = next(z for z in base["zones"] if z["zone_id"] == "right_lower")
    assert sim_right_lower["mean_hu"] > base_right_lower["mean_hu"]


def test_ct_drr_ai_screening_returns_consensus_and_3d_gradcam_grid(client: TestClient):
    """POST /drr/screen runs live ensemble screening on synthesized CT-DRR and emits 32x32 3D-mappable Grad-CAM grid."""
    resp = client.post(
        "/api/v1/ct/demo_thoracic_scan/drr/screen",
        json={
            "rotation_deg": 5.0,
            "tilt_deg": 0.0,
            "slab_thickness_pct": 100.0,
            "virtual_pathology": "focal_consolidation",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["screening_status"] in ("abnormal", "no_abnormal_pattern", "inconclusive")
    assert len(data["consensus_matrix"]) == 6
    assert data["active_gradcam"] is not None
    grid = data["active_gradcam"]["heatmap_grid"]
    assert len(grid) == 32
    assert len(grid[0]) == 32
    assert max(max(row) for row in grid) <= 1.0
    assert min(min(row) for row in grid) >= 0.0
    assert data["regional_hu"] is not None
    assert len(data["regional_hu"]["zones"]) == 6


def test_ct_training_sample_bundle_generation(client: TestClient):
    """POST /training-sample emits paired PA/LL DRRs, segmentation masks, projected targets & 3D HU/volume targets."""
    resp = client.post(
        "/api/v1/ct/demo_thoracic_scan/training-sample",
        json={"rotation_deg": -10.0, "tilt_deg": 5.0, "add_noise": False},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["frontal_drr_base64"].startswith("data:image/png;base64,")
    assert data["lateral_drr_base64"].startswith("data:image/png;base64,")
    assert data["frontal_mask_base64"] is not None
    assert data["lateral_mask_base64"] is not None
    assert len(data["projected_nodules"]) == 12
    assert len(data["target_heatmap_grid"]) == 32
    assert data["volumetric_targets"]["total_lung_volume_ml"] > 0.0
    assert len(data["regional_hu_targets"]) == 6


def test_pathology_foci_mesh_graceful_on_clean_parenchyma():
    """Requesting pathology_foci sub-mesh on clean -850 HU parenchyma returns empty arrays without raising."""
    vol = ct_service.get_volume("demo_thoracic_scan")
    verts, faces, meta = mesh_service.extract_mesh_for_structure(vol, structure="pathology_foci")
    assert len(verts) == 0
    assert len(faces) == 0
    assert meta.get("empty") is True
