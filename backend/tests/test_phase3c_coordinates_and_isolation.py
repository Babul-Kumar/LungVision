import hashlib
from pathlib import Path
import numpy as np
import pytest

from backend.app.services.ct.coordinate_service import CoordinateTransformService
from backend.app.services.ct.loader import create_reference_thoracic_volume, CTVolume
from backend.app.services.ct.mesh_service import CTMeshService
from backend.app.services.ct_service import CTService


class TestCoordinateTransformService:
    def test_voxel_to_physical_roundtrip(self):
        origin = (-198.1, -195.0, -335.21)
        spacing = (0.7617, 0.7617, 2.5)
        direction = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

        voxel_in = (256.0, 180.0, 60.0)
        phys = CoordinateTransformService.index_to_physical(voxel_in, origin, spacing, direction)
        voxel_out = CoordinateTransformService.physical_to_index(phys, origin, spacing, direction)

        np.testing.assert_allclose(voxel_out, voxel_in, atol=1e-5)

    def test_physical_to_render_roundtrip(self):
        phys_in = (34.0095, 82.6752, -288.5)
        mesh_center = (4.06, -3.76, -214.375)

        render_pos = CoordinateTransformService.physical_to_render(phys_in, mesh_center)
        phys_out = CoordinateTransformService.render_to_physical(render_pos, mesh_center)

        np.testing.assert_allclose(phys_out, phys_in, atol=1e-5)

    def test_lps_to_ras_inversion(self):
        lps = (-120.0, 50.0, -200.0)
        ras = CoordinateTransformService.lps_to_ras(lps)
        assert ras[0] == -lps[0]
        assert ras[1] == -lps[1]
        assert ras[2] == lps[2]


class TestOrganIsolationAndMultiStructureMesh:
    def test_reference_volume_annotations_alignment(self):
        vol = create_reference_thoracic_volume()
        assert len(vol.annotations) == 12
        # Verify all nodules have coordinate X within lung boundaries (-150 to +150 mm)
        for ann in vol.annotations:
            assert -150.0 <= ann["coordX_mm"] <= 150.0
            assert ann["inside_volume"] is True

    def test_multi_structure_mesh_format(self):
        vol = create_reference_thoracic_volume()
        service = CTService()
        obj_text, resp = service.generate_surface_mesh("demo_thoracic_scan", structure="lungs")
        assert resp.vertex_count > 0
        assert resp.face_count > 0

        lines = [l for l in obj_text.splitlines() if l.startswith("o ")]
        assert "o Lung_3" in lines
        assert "o Lung_4" in lines
        # Ensure no synthetic nodule points corrupt the geometry objects
        assert "o nodule_annotations" not in lines

    def test_absent_structure_quality_audit_clean_status(self):
        service = CTService()
        # Create a test volume with only lungs (no heart)
        vol = create_reference_thoracic_volume()
        vol.mask_array[vol.mask_array == 2] = 0
        vol.labels = [3, 4]
        service.volumes["nodule_subvolume_test"] = vol

        qual = service.get_mesh_quality("nodule_subvolume_test", structure="heart")
        assert qual.surface_area_mm2 == 0.0
        # Granular status must be UNVERIFIED/NOT_APPLICABLE, not FAILED
        status = qual.granular_statuses["mesh_topology"]["status"]
        assert status == "UNVERIFIED"
        assert qual.granular_statuses["mesh_orientation"]["status"] == "UNVERIFIED"
        assert qual.granular_statuses["volume_agreement"]["status"] == "UNVERIFIED"

class TestModelCheckpointIntegrity:
    def test_densenet_checkpoint_sha256(self):
        expected_sha = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
        ckpt_path = Path("models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth")
        assert ckpt_path.exists(), "Model checkpoint not found"

        h = hashlib.sha256()
        with open(ckpt_path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        assert h.hexdigest() == expected_sha, f"Model checkpoint modified! {h.hexdigest()} != {expected_sha}"
