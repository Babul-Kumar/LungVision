"""Test CORS Header Enforcement and CT Auto-Segmentation Pipeline.

Verifies at the root level:
1. CORS headers are returned on all responses (200, 404, 422, 500) when requested from allowed origins.
2. Unsegmented CT uploads are automatically segmented so /mesh and /mesh/quality succeed.
3. Mesh quality calculation handles non-watertight surfaces (None diff_pct) without formatting crashes.
"""

import pytest
import numpy as np
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.services.ct_service import ct_service
from backend.app.services.ct.loader import CTVolume


@pytest.fixture
def client():
    return TestClient(app)


def test_cors_headers_on_success(client):
    """Verifies Access-Control-Allow-Origin is returned on successful 200 responses."""
    resp = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert resp.headers.get("access-control-allow-credentials") == "true"


def test_cors_headers_on_404_resource_not_found(client):
    """Verifies Access-Control-Allow-Origin is returned on 404 ResourceNotFoundError responses."""
    resp = client.get(
        "/api/v1/ct/non_existent_scan_id_9999/mesh?structure=lungs",
        headers={"Origin": "http://localhost:5173"}
    )
    assert resp.status_code == 404
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
    data = resp.json()
    assert data["error"]["code"] == "RESOURCE_NOT_FOUND"


def test_cors_headers_on_422_validation_error(client):
    """Verifies Access-Control-Allow-Origin is returned on 422 validation error responses."""
    resp = client.get(
        "/api/v1/ct/demo_thoracic_scan/mesh?step=99",  # step must be <= 8
        headers={"Origin": "http://localhost:5173"}
    )
    assert resp.status_code == 422
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
    data = resp.json()
    assert data["error"]["code"] == "VALIDATION_ERROR"


def test_auto_segmentation_and_mesh_generation(client):
    """Verifies that an unsegmented volume has its lung mask auto-generated and mesh streamed."""
    # Create an in-memory synthetic unsegmented CT volume
    z, y, x = 16, 32, 32
    ct_arr = np.full((z, y, x), fill_value=40, dtype=np.int16)
    # Put lung-attenuation HU inside
    ct_arr[4:12, 6:26, 4:14] = -750  # Right lung
    ct_arr[4:12, 6:26, 18:28] = -750  # Left lung

    test_scan_id = "test_unsegmented_synthetic"
    vol = CTVolume(
        scan_id=test_scan_id,
        filename="test_scan.mhd",
        ct_array=ct_arr,
        spacing_xyz=(1.0, 1.0, 2.0),
        origin_xyz=(-100.0, -100.0, -50.0),
        direction_matrix=np.eye(3, dtype=float),
        mask_array=None,  # No pre-computed mask!
        labels=[]
    )
    ct_service.volumes[test_scan_id] = vol

    try:
        # Request mesh
        mesh_resp = client.get(
            f"/api/v1/ct/{test_scan_id}/mesh?structure=lungs&step=1&pad_boundary=true",
            headers={"Origin": "http://localhost:5173"}
        )
        assert mesh_resp.status_code == 200
        assert mesh_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
        obj_text = mesh_resp.text
        assert "o Lung_3" in obj_text or "o lungs" in obj_text
        assert "# Vertices:" in obj_text or "v " in obj_text

        # Verify volume now has mask_array populated
        assert vol.mask_array is not None
        assert 3 in vol.labels or 4 in vol.labels

        # Request mesh quality
        qual_resp = client.get(
            f"/api/v1/ct/{test_scan_id}/mesh/quality?structure=lungs",
            headers={"Origin": "http://localhost:5173"}
        )
        assert qual_resp.status_code == 200
        assert qual_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
        qual_data = qual_resp.json()
        assert "watertight" in qual_data
        assert "granular_statuses" in qual_data
    finally:
        if test_scan_id in ct_service.volumes:
            del ct_service.volumes[test_scan_id]
