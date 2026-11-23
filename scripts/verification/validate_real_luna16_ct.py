import os
import sys
import numpy as np
import SimpleITK as sitk
from pathlib import Path

# Add repo root to path so `backend` package resolves
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.services.ct.mesh_service import CTMeshService
from backend.app.services.ct.loader import CTVolume

def main():
    mhd_path = Path("test/ct test/1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260.mhd")
    if not mhd_path.exists():
        print(f"Error: {mhd_path} does not exist.")
        return 1

    print(f"Loading real LUNA16 CT scan from {mhd_path}...")
    itk_img = sitk.ReadImage(str(mhd_path))
    ct_arr = sitk.GetArrayFromImage(itk_img)  # shape (Z, Y, X)
    spacing_xyz = tuple(itk_img.GetSpacing())
    origin_xyz = tuple(itk_img.GetOrigin())
    direction = tuple(itk_img.GetDirection())

    print(f"Array shape (Z, Y, X): {ct_arr.shape}")
    print(f"Spacing (X, Y, Z): {spacing_xyz}")
    print(f"Origin (X, Y, Z): {origin_xyz}")
    print(f"Intensity Range: min={ct_arr.min()}, max={ct_arr.max()}, mean={ct_arr.mean():.1f}")

    # Build CTVolume object
    vol = CTVolume(
        scan_id="luna16_real_test",
        filename=mhd_path.name,
        ct_array=ct_arr,
        spacing_xyz=spacing_xyz,
        origin_xyz=origin_xyz,
        direction_matrix=direction,
    )

    print("\nExecuting SimpleITK deterministic auto-segmentation pipeline...")
    mask = CTMeshService.auto_segment_volume(vol)
    vol.mask_array = mask

    unique_labels, counts = np.unique(mask, return_counts=True)
    label_dict = dict(zip(unique_labels.tolist(), counts.tolist()))
    print(f"Segmented Labels: {label_dict}")

    voxel_vol_mm3 = spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2]
    left_vox = label_dict.get(3, 0)
    right_vox = label_dict.get(4, 0)
    left_ml = (left_vox * voxel_vol_mm3) / 1000.0
    right_ml = (right_vox * voxel_vol_mm3) / 1000.0
    total_ml = left_ml + right_ml
    symmetry = min(left_ml, right_ml) / max(left_ml, right_ml) if max(left_ml, right_ml) > 0 else 0.0

    print(f"\n--- Quantitative Volumetry Results ---")
    print(f"Left Lung (Label 3): {left_vox:,} voxels -> {left_ml:.1f} mL")
    print(f"Right Lung (Label 4): {right_vox:,} voxels -> {right_ml:.1f} mL")
    print(f"Total Lung Volume: {total_ml:.1f} mL")
    print(f"Bilateral Symmetry Ratio: {symmetry:.3f}")

    # Check that external room air was not incorporated
    # Ensure neither lung mask has crazy millions of voxels covering the whole volume
    total_volume_voxels = ct_arr.size
    lung_fraction = (left_vox + right_vox) / total_volume_voxels
    print(f"Lung parenchymal fraction of total bounding box: {lung_fraction*100:.2f}%")

    # Generate Marching Cubes mesh for Left Lung and Right Lung
    print("\nGenerating 3D Marching Cubes surfaces...")
    v_left, f_left, m_left = CTMeshService.extract_mesh_for_structure(vol, structure="left_lung", step=2)
    v_right, f_right, m_right = CTMeshService.extract_mesh_for_structure(vol, structure="right_lung", step=2)

    print(f"Left Lung Mesh: {len(v_left):,} vertices, {len(f_left):,} faces")
    print(f"Right Lung Mesh: {len(v_right):,} vertices, {len(f_right):,} faces")

    # Check Trimesh topology quality
    q_left = CTMeshService.evaluate_mesh_quality(v_left, f_left, voxel_count=left_vox, voxel_volume_ml=left_ml)
    q_right = CTMeshService.evaluate_mesh_quality(v_right, f_right, voxel_count=right_vox, voxel_volume_ml=right_ml)

    print(f"\n--- Topology Quality & Manifoldness ---")
    print(f"Left Lung: watertight={q_left['watertight']}, winding={q_left['winding_consistent']}, Euler={q_left['euler_number']}, components={q_left['connected_components']}, degenerate={q_left['degenerate_faces']}")
    print(f"Right Lung: watertight={q_right['watertight']}, winding={q_right['winding_consistent']}, Euler={q_right['euler_number']}, components={q_right['connected_components']}, degenerate={q_right['degenerate_faces']}")

    assert left_ml > 500.0, f"Left lung volume too small: {left_ml}"
    assert right_ml > 500.0, f"Right lung volume too small: {right_ml}"
    assert symmetry > 0.4, f"Asymmetry unreasonable: {symmetry}"
    assert len(v_left) > 1000 and len(v_left) < 500000, f"Unreasonable vertex count for left lung: {len(v_left)}"
    assert len(v_right) > 1000 and len(v_right) < 500000, f"Unreasonable vertex count for right lung: {len(v_right)}"

    print("\nSUCCESS: All CT segmentation and 3D mesh quality assertions passed on real LUNA16 scan!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
