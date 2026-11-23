import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from skimage.measure import marching_cubes
import trimesh
from backend.app.core.errors import LungVisionException
from backend.app.core.logging import logger
from backend.app.services.ct.geometry import voxel_zyx_to_physical
from backend.app.services.ct.loader import CTVolume


class CTMeshService:
    """Extracts, transforms, validates, and exports 3D anatomical surface meshes."""

    @classmethod
    def auto_segment_volume(cls, volume: CTVolume) -> np.ndarray:
        """Automatically generates multi-label lung segmentation mask when none is supplied with CT upload."""
        if volume.mask_array is not None:
            return volume.mask_array

        if volume.ct_array is None or volume.ct_array.size == 0:
            raise LungVisionException(
                f"CT volume '{volume.scan_id}' has no voxel data.",
                error_code="EMPTY_VOLUME_DATA",
                status_code=400
            )

        ct = volume.ct_array
        z_dim, y_dim, x_dim = ct.shape
        mask = np.zeros_like(ct, dtype=np.uint8)

        # 1. Primary: SimpleITK air-lung thresholding and connected component labeling
        try:
            import SimpleITK as sitk
            img = sitk.GetImageFromArray(ct)
            img.SetSpacing(volume.spacing_xyz)
            img.SetOrigin(volume.origin_xyz)
            img.SetDirection(volume.direction_matrix.flatten())

            # Binary threshold for lung parenchymal attenuation (-1024 HU to -380 HU)
            air = sitk.BinaryThreshold(img, lowerThreshold=-1024, upperThreshold=-380, insideValue=1, outsideValue=0)
            cc = sitk.ConnectedComponent(air)
            relabeled = sitk.RelabelComponent(cc)

            stats = sitk.LabelShapeStatisticsImageFilter()
            stats.Execute(relabeled)
            labels = stats.GetLabels()
            arr = sitk.GetArrayFromImage(relabeled)

            # Label 1 is ambient air outside body.
            # Candidate lung components have > 2,000 voxels inside body
            candidates = [l for l in labels if l > 1 and stats.GetNumberOfPixels(l) > 2000]

            if candidates:
                mid_x = volume.origin_xyz[0] + (x_dim / 2.0) * volume.spacing_xyz[0]
                for l in candidates:
                    c = stats.GetCentroid(l)
                    # Label 4 = Right Lung (anatomical right, typically x < mid_x)
                    # Label 3 = Left Lung (anatomical left, typically x >= mid_x)
                    lbl = 4 if c[0] < mid_x else 3
                    mask[arr == l] = lbl

                volume.mask_array = mask
                volume.labels = sorted([int(v) for v in np.unique(mask) if v > 0])
                logger.info(f"Auto-segmented lungs for scan '{volume.scan_id}': labels={volume.labels}")
                return mask
        except Exception as sitk_err:
            logger.warning(f"SimpleITK auto-segmentation failed for {volume.scan_id}: {sitk_err}. Falling back to NumPy.")

        # 2. Fallback: Fast NumPy-based lung thresholding
        lung_hu = (ct >= -1000) & (ct <= -380)
        margin_y = max(int(y_dim * 0.06), 1)
        margin_x = max(int(x_dim * 0.06), 1)
        interior = np.zeros_like(lung_hu, dtype=bool)
        interior[:, margin_y:y_dim - margin_y, margin_x:x_dim - margin_x] = True

        candidate_voxels = lung_hu & interior
        mid_x_idx = x_dim // 2
        mask[candidate_voxels & (np.arange(x_dim)[None, None, :] < mid_x_idx)] = 4
        mask[candidate_voxels & (np.arange(x_dim)[None, None, :] >= mid_x_idx)] = 3

        volume.mask_array = mask
        volume.labels = sorted([int(v) for v in np.unique(mask) if v > 0])
        logger.info(f"NumPy fallback segmented lungs for scan '{volume.scan_id}': labels={volume.labels}")
        return mask

    @classmethod
    def extract_mesh_for_structure(
        cls,
        volume: CTVolume,
        structure: str = "lungs",
        step: int = 1,
        pad_boundary: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Extracts 3D mesh vertices in physical mm and triangular faces using Marching Cubes.
        
        Implements boundary padding (Cell 44) to prevent open boundary non-manifold edges.
        """
        if volume.mask_array is None:
            try:
                cls.auto_segment_volume(volume)
            except Exception as e:
                logger.warning(f"Could not auto-segment CT volume '{volume.scan_id}': {e}")

        if volume.mask_array is None:
            raise LungVisionException(
                f"CT volume '{volume.scan_id}' has no segmentation mask available for mesh extraction.",
                error_code="SEGMENTATION_NOT_AVAILABLE",
                status_code=400
            )

        mask = volume.mask_array
        structure_lower = structure.lower()

        # Select binary region based on requested anatomical structure
        if structure_lower in ("left_lung", "lung_3", "label_3"):
            binary = (mask == 3).astype(np.uint8)
        elif structure_lower in ("right_lung", "lung_4", "label_4"):
            binary = (mask == 4).astype(np.uint8)
        elif structure_lower in ("heart", "cardiac", "label_2"):
            binary = (mask == 2).astype(np.uint8)
        elif structure_lower in ("airways", "trachea", "label_5"):
            binary = (mask == 5).astype(np.uint8)
        elif structure_lower in ("lungs", "both_lungs"):
            binary = np.isin(mask, [3, 4]).astype(np.uint8)
        elif structure_lower in ("all", "all_organs", "lungs_heart"):
            binary = np.isin(mask, [2, 3, 4, 5]).astype(np.uint8)
        else:
            binary = (mask > 0).astype(np.uint8)

        if np.count_nonzero(binary) == 0:
            logger.warning(f"No voxels found for structure '{structure}' in scan {volume.scan_id}")
            return np.empty((0, 3)), np.empty((0, 3)), {"empty": True}

        # Optional 1-voxel padding to ensure watertight surfaces at dataset borders (Notebook Cell 44)
        pad_offset = 1 if pad_boundary else 0
        if pad_boundary:
            padded_binary = np.pad(binary, 1, mode="constant", constant_values=0)
        else:
            padded_binary = binary

        # Marching cubes with step size
        vertices_zyx, faces, normals, _ = marching_cubes(
            padded_binary,
            level=0.5,
            step_size=step,
            allow_degenerate=False,
            method="lewiner"
        )

        # Convert ZYX vertices to anatomical physical coordinates (mm)
        origin = np.asarray(volume.origin_xyz, dtype=float)
        spacing = np.asarray(volume.spacing_xyz, dtype=float)
        dir_mat = volume.direction_matrix

        physical_vertices = voxel_zyx_to_physical(
            vertices_zyx=vertices_zyx,
            origin=origin,
            spacing_xyz=spacing,
            direction_3x3=dir_mat,
            step=step,
            pad_offset=pad_offset
        )

        # Feature-preserving Taubin smoothing to remove marching cubes staircase terracing
        if len(physical_vertices) > 0 and len(faces) > 0:
            try:
                raw_mesh = trimesh.Trimesh(vertices=physical_vertices, faces=faces, process=False)
                if raw_mesh.is_watertight:
                    smoothed_mesh = trimesh.smoothing.filter_taubin(raw_mesh, lamb=0.5, nu=-0.53, iterations=10)
                    physical_vertices = np.asarray(smoothed_mesh.vertices, dtype=float)
            except Exception as e:
                logger.warning(f"Taubin smoothing skipped for mesh: {e}")

        meta = {
            "structure": structure,
            "vertex_count": len(physical_vertices),
            "face_count": len(faces),
            "step": step,
            "padded": pad_boundary
        }

        return physical_vertices, faces, meta

    @classmethod
    def evaluate_mesh_quality(
        cls,
        vertices: np.ndarray,
        faces: np.ndarray,
        voxel_count: int,
        voxel_volume_ml: float
    ) -> Dict[str, Any]:
        """Computes topological and volumetric quality metrics via Trimesh (Notebook Cell 22 & 44)."""
        if len(vertices) == 0 or len(faces) == 0:
            return {"valid": False, "error": "Empty mesh"}

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

        is_watertight = bool(mesh.is_watertight)
        mesh_volume_ml = (abs(float(mesh.volume)) / 1000.0) if is_watertight else float("nan")

        vol_diff_pct = float("nan")
        if math.isfinite(mesh_volume_ml) and voxel_volume_ml > 0:
            vol_diff_pct = (abs(mesh_volume_ml - voxel_volume_ml) / voxel_volume_ml) * 100.0

        components = mesh.split(only_watertight=False)
        degenerate = int(np.count_nonzero(mesh.area_faces < 1e-10))

        # Mathematical edge and signed volume audit (Cell 44 & 45)
        signed_vol = float(mesh.volume)
        signed_vol_ml = (signed_vol / 1000.0) if math.isfinite(signed_vol) else None

        edges_unique = mesh.edges_unique
        edges_unique_inverse = mesh.edges_unique_inverse
        edge_counts = np.bincount(edges_unique_inverse, minlength=len(edges_unique))
        boundary_edges = int(np.sum(edge_counts == 1))
        non_manifold_edges = int(np.sum(edge_counts > 2))

        return {
            "watertight": is_watertight,
            "winding_consistent": bool(mesh.is_winding_consistent),
            "is_winding_consistent": bool(mesh.is_winding_consistent),
            "euler_number": int(mesh.euler_number),
            "connected_components": len(components),
            "degenerate_faces": degenerate,
            "degenerate_face_count": degenerate,
            "boundary_edges": boundary_edges,
            "non_manifold_edges": non_manifold_edges,
            "signed_volume_ml": round(signed_vol_ml, 3) if signed_vol_ml is not None else None,
            "signed_volume_positive": bool(signed_vol > 0) if math.isfinite(signed_vol) else False,
            "surface_area_mm2": round(float(mesh.area), 2),
            "bounding_box_volume_mm3": round(float(mesh.bounding_box.volume), 2),
            "mesh_volume_ml": round(mesh_volume_ml, 2) if math.isfinite(mesh_volume_ml) else None,
            "voxel_volume_ml": round(voxel_volume_ml, 2),
            "volume_difference_pct": round(vol_diff_pct, 2) if math.isfinite(vol_diff_pct) else None,
            "volume_discrepancy_percent": round(vol_diff_pct, 2) if math.isfinite(vol_diff_pct) else None
        }

    @classmethod
    def audit_mesh_topology(
        cls,
        vertices: np.ndarray,
        faces: np.ndarray,
        expected_components: Optional[int] = 1,
    ) -> Dict[str, Any]:
        """
        Adversarially validates 3D mesh topology against the 6 canonical failure modes:
        1. Non-finite / NaN coordinates
        2. Degenerate triangles (zero area, repeated vertex indices)
        3. Duplicate faces
        4. Open boundaries (edges with exactly 1 adjacent face)
        5. Non-manifold edges (edges with > 2 adjacent faces)
        6. Component count mismatch or non-manifold vertices
        """
        if len(vertices) == 0 or len(faces) == 0:
            return {
                "status": "INVALID_MESH",
                "is_watertight": False,
                "is_manifold": False,
                "is_winding_consistent": False,
                "boundary_edge_count": 0,
                "non_manifold_edge_count": 0,
                "degenerate_face_count": 0,
                "duplicate_face_count": 0,
                "connected_component_count": 0,
                "euler_number": 0,
                "has_finite_coordinates": False,
                "details": "Empty mesh coordinates or face indices.",
            }

        # 1. Finite coordinates
        if not np.all(np.isfinite(vertices)):
            return {
                "status": "INVALID_MESH",
                "is_watertight": False,
                "is_manifold": False,
                "is_winding_consistent": False,
                "boundary_edge_count": 0,
                "non_manifold_edge_count": 0,
                "degenerate_face_count": 0,
                "duplicate_face_count": 0,
                "connected_component_count": 0,
                "euler_number": 0,
                "has_finite_coordinates": False,
                "details": "Non-finite or NaN coordinates detected in vertex array.",
            }

        # 2. Face indices out of bounds or degenerate faces
        f_arr = np.asarray(faces, dtype=np.int64)
        if len(f_arr) > 0 and (f_arr.min() < 0 or f_arr.max() >= len(vertices)):
            return {
                "status": "INVALID_MESH",
                "is_watertight": False,
                "is_manifold": False,
                "is_winding_consistent": False,
                "boundary_edge_count": 0,
                "non_manifold_edge_count": 0,
                "degenerate_face_count": 0,
                "duplicate_face_count": 0,
                "connected_component_count": 0,
                "euler_number": 0,
                "has_finite_coordinates": True,
                "details": f"Face index out of bounds [0, {len(vertices)-1}].",
            }

        # Degenerate faces (e.g. vertices repeating in same triangle)
        repeated_verts = (f_arr[:, 0] == f_arr[:, 1]) | (f_arr[:, 1] == f_arr[:, 2]) | (f_arr[:, 0] == f_arr[:, 2])
        degenerate_count = int(np.count_nonzero(repeated_verts))

        # Duplicate faces
        sorted_faces = np.sort(f_arr, axis=1)
        unique_faces = np.unique(sorted_faces, axis=0)
        duplicate_face_count = int(len(f_arr) - len(unique_faces))

        try:
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            is_watertight = bool(mesh.is_watertight)

            # Edge manifold checks
            edges_unique = mesh.edges_unique
            edges_unique_inverse = mesh.edges_unique_inverse
            edge_counts = np.bincount(edges_unique_inverse, minlength=len(edges_unique))
            boundary_edges = int(np.sum(edge_counts == 1))
            non_manifold_edges = int(np.sum(edge_counts > 2))

            is_manifold = bool(non_manifold_edges == 0)
            is_winding_consistent = bool(mesh.is_winding_consistent)
            euler_number = int(mesh.euler_number)
            components = mesh.split(only_watertight=False)
            component_count = len(components)

            # Zero-area check
            if degenerate_count == 0:
                zero_area = int(np.count_nonzero(mesh.area_faces < 1e-12))
                degenerate_count = zero_area

            # Decision logic
            if degenerate_count > 0 or duplicate_face_count > 0:
                status = "INVALID_MESH"
                details = f"Degenerate faces ({degenerate_count}) or duplicates ({duplicate_face_count}) present."
            elif not is_watertight or boundary_edges > 0 or non_manifold_edges > 0:
                status = "NOT_WATERTIGHT"
                details = f"Open boundary ({boundary_edges} edges) or non-manifold ({non_manifold_edges} edges) detected."
            elif expected_components is not None and component_count != expected_components:
                status = "INVALID_MESH"
                details = f"Component count mismatch: expected {expected_components}, found {component_count}."
            else:
                status = "VERIFIED"
                details = f"Watertight 2-manifold confirmed. Boundary edges: 0, Euler: {euler_number}."

            return {
                "status": status,
                "is_watertight": is_watertight,
                "is_manifold": is_manifold,
                "is_winding_consistent": is_winding_consistent,
                "boundary_edge_count": boundary_edges,
                "non_manifold_edge_count": non_manifold_edges,
                "degenerate_face_count": degenerate_count,
                "duplicate_face_count": duplicate_face_count,
                "connected_component_count": component_count,
                "euler_number": euler_number,
                "has_finite_coordinates": True,
                "details": details,
            }
        except Exception as e:
            return {
                "status": "VERIFICATION_FAILED",
                "is_watertight": False,
                "is_manifold": False,
                "is_winding_consistent": False,
                "boundary_edge_count": 0,
                "non_manifold_edge_count": 0,
                "degenerate_face_count": degenerate_count,
                "duplicate_face_count": duplicate_face_count,
                "connected_component_count": 0,
                "euler_number": 0,
                "has_finite_coordinates": True,
                "details": f"Mesh topological audit raised exception: {e}",
            }

    @classmethod
    def format_as_obj(
        cls,
        vertices: np.ndarray,
        faces: np.ndarray,
        structure_name: str = "lung_surface",
        annotations: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """Serializes 3D mesh vertices and triangle faces into standard Wavefront OBJ format."""
        if len(vertices) == 0:
            lines = [
                f"# LungVision AI 3D Mesh Export",
                f"# Structure: {structure_name}",
                f"# Vertices: 0 | Faces: 0",
                f"o {structure_name}"
            ]
            return "\n".join(lines)

        lines = [
            f"# LungVision AI 3D Mesh Export",
            f"# Structure: {structure_name}",
            f"# Vertices: {len(vertices)} | Faces: {len(faces)}",
            f"o {structure_name}"
        ]

        # Vertices (1-based index in OBJ standard)
        for v in vertices:
            lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")

        # Triangular faces
        for f in faces:
            lines.append(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}")

        # Optional 3D nodule marker annotations as points
        if annotations:
            lines.append(f"o nodule_annotations")
            for ann in annotations:
                if ann.get("inside_volume", False):
                    x = ann.get("coordX_mm", 0.0)
                    y = ann.get("coordY_mm", 0.0)
                    z = ann.get("coordZ_mm", 0.0)
                    lines.append(f"v {x:.4f} {y:.4f} {z:.4f}  # Nodule: {ann.get('nodule_id', '')}")

        return "\n".join(lines)


    @classmethod
    def format_multi_structure_obj(
        cls,
        structures: List[Tuple[str, np.ndarray, np.ndarray]],
        annotations: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """Serializes multiple anatomical structures (e.g. Lung_3, Lung_4) into a unified multi-object OBJ."""
        lines = [
            "# LungVision AI Multi-Structure 3D Mesh Export",
            f"# Structures: {', '.join(s[0] for s in structures)}"
        ]
        vertex_offset = 0

        for name, verts, faces in structures:
            if len(verts) == 0 or len(faces) == 0:
                continue
            lines.append(f"o {name}")
            for v in verts:
                lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")
            for f in faces:
                lines.append(f"f {int(f[0] + 1 + vertex_offset)} {int(f[1] + 1 + vertex_offset)} {int(f[2] + 1 + vertex_offset)}")
            vertex_offset += len(verts)

        # Optional 3D nodule marker annotations as points
        if annotations:
            lines.append("o nodule_annotations")
            for ann in annotations:
                if ann.get("inside_volume", False):
                    x = ann.get("coordX_mm", 0.0)
                    y = ann.get("coordY_mm", 0.0)
                    z = ann.get("coordZ_mm", 0.0)
                    lines.append(f"v {x:.4f} {y:.4f} {z:.4f}  # Nodule: {ann.get('nodule_id', '')}")

        return "\n".join(lines)


mesh_service = CTMeshService()

