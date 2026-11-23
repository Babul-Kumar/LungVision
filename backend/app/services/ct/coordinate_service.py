"""
LungVision AI — Canonical Coordinate Transformation Service
File: backend/app/services/ct/coordinate_service.py

Provides mathematically verified coordinate transformations across:
1. Voxel Index Space: (X, Y, Z) continuous and discrete indices
2. Array Space: (dim0=Z, dim1=Y, dim2=X)
3. Physical Anatomical Space: (X, Y, Z) millimeters in DICOM LPS (Left, Posterior, Superior)
4. Neurological Space: (X, Y, Z) millimeters in RAS (Right, Anterior, Superior)
5. Three.js Rendering Space: Centered local coordinates (X_r, Y_r, Z_r) relative to bounding box center
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


class CoordinateTransformService:
    """Canonical service for spatial transformations and anatomical correspondence."""

    @staticmethod
    def index_to_physical(
        index_xyz: Union[Tuple[float, float, float], np.ndarray],
        origin: Union[Tuple[float, float, float], np.ndarray],
        spacing: Union[Tuple[float, float, float], np.ndarray],
        direction: Union[Tuple[float, ...], np.ndarray]
    ) -> np.ndarray:
        """Converts continuous voxel index (x, y, z) to physical anatomical LPS coordinates (X, Y, Z in mm).
        
        Formula:
            P_physical = origin + Direction @ (index_xyz * spacing)
        """
        idx = np.asarray(index_xyz, dtype=float).reshape(3)
        orig = np.asarray(origin, dtype=float).reshape(3)
        spc = np.asarray(spacing, dtype=float).reshape(3)
        dir_mat = np.asarray(direction, dtype=float).reshape((3, 3))

        scaled = idx * spc
        physical = orig + dir_mat @ scaled
        return physical

    @staticmethod
    def physical_to_index(
        physical_xyz: Union[Tuple[float, float, float], np.ndarray],
        origin: Union[Tuple[float, float, float], np.ndarray],
        spacing: Union[Tuple[float, float, float], np.ndarray],
        direction: Union[Tuple[float, ...], np.ndarray]
    ) -> np.ndarray:
        """Converts physical anatomical LPS coordinates (X, Y, Z in mm) to continuous voxel index (x, y, z).
        
        Formula:
            index_xyz = Direction^(-1) @ (P_physical - origin) / spacing
        """
        pt = np.asarray(physical_xyz, dtype=float).reshape(3)
        orig = np.asarray(origin, dtype=float).reshape(3)
        spc = np.asarray(spacing, dtype=float).reshape(3)
        dir_mat = np.asarray(direction, dtype=float).reshape((3, 3))

        diff = pt - orig
        scaled_voxel = np.linalg.solve(dir_mat, diff)
        continuous_idx = scaled_voxel / spc
        return continuous_idx

    @staticmethod
    def physical_to_render(
        physical_xyz: Union[Tuple[float, float, float], np.ndarray],
        center_physical: Union[Tuple[float, float, float], np.ndarray]
    ) -> np.ndarray:
        """Converts physical coordinates (mm) to Three.js centered rendering coordinates.
        
        Formula:
            P_render = P_physical - Center_physical
        """
        pt = np.asarray(physical_xyz, dtype=float).reshape(3)
        c = np.asarray(center_physical, dtype=float).reshape(3)
        return pt - c

    @staticmethod
    def render_to_physical(
        render_xyz: Union[Tuple[float, float, float], np.ndarray],
        center_physical: Union[Tuple[float, float, float], np.ndarray]
    ) -> np.ndarray:
        """Converts Three.js centered rendering coordinates back to physical coordinates (mm).
        
        Formula:
            P_physical = P_render + Center_physical
        """
        r = np.asarray(render_xyz, dtype=float).reshape(3)
        c = np.asarray(center_physical, dtype=float).reshape(3)
        return r + c

    @staticmethod
    def lps_to_ras(point_lps: Union[Tuple[float, float, float], np.ndarray]) -> np.ndarray:
        """Converts DICOM LPS coordinates to NIfTI/Neuroimaging RAS coordinates.
        
        In LPS: +X = Left,  +Y = Posterior, +Z = Superior
        In RAS: +X = Right, +Y = Anterior,  +Z = Superior
        Transformation: X_ras = -X_lps, Y_ras = -Y_lps, Z_ras = +Z_lps
        """
        pt = np.asarray(point_lps, dtype=float).reshape(3)
        return np.array([-pt[0], -pt[1], pt[2]], dtype=float)

    @staticmethod
    def ras_to_lps(point_ras: Union[Tuple[float, float, float], np.ndarray]) -> np.ndarray:
        """Converts NIfTI/Neuroimaging RAS coordinates to DICOM LPS coordinates."""
        pt = np.asarray(point_ras, dtype=float).reshape(3)
        return np.array([-pt[0], -pt[1], pt[2]], dtype=float)

    @classmethod
    def validate_annotation_in_volume(
        cls,
        physical_point: Tuple[float, float, float],
        volume_shape_zyx: Tuple[int, int, int],
        origin: Tuple[float, float, float],
        spacing: Tuple[float, float, float],
        direction: Tuple[float, ...],
        mask_array: Optional[np.ndarray] = None,
        boundary_tolerance_voxels: float = 2.0
    ) -> Dict[str, Any]:
        """Validates whether a physical annotation point corresponds to the CT volume anatomy."""
        cont_idx = cls.physical_to_index(physical_point, origin, spacing, direction)
        vx, vy, vz = [int(round(v)) for v in cont_idx]

        z_dim, y_dim, x_dim = volume_shape_zyx
        is_strictly_inside = (
            (0 <= vx < x_dim) and
            (0 <= vy < y_dim) and
            (0 <= vz < z_dim)
        )

        is_near_boundary = (
            (-boundary_tolerance_voxels <= vx < x_dim + boundary_tolerance_voxels) and
            (-boundary_tolerance_voxels <= vy < y_dim + boundary_tolerance_voxels) and
            (-boundary_tolerance_voxels <= vz < z_dim + boundary_tolerance_voxels)
        )

        center_label = None
        if is_strictly_inside and mask_array is not None:
            center_label = int(mask_array[vz, vy, vx])

        return {
            "physical_point": [round(float(p), 2) for p in physical_point],
            "continuous_voxel": [round(float(v), 3) for v in cont_idx],
            "discrete_voxel": [vx, vy, vz],
            "is_inside_volume": is_strictly_inside,
            "is_near_boundary": is_near_boundary,
            "center_label": center_label,
            "is_verified": is_strictly_inside or is_near_boundary
        }


coordinate_service = CoordinateTransformService()
