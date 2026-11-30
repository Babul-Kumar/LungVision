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
            from scipy import ndimage

            img = sitk.GetImageFromArray(ct)
            img.SetSpacing(volume.spacing_xyz)
            img.SetOrigin(volume.origin_xyz)
            img.SetDirection(tuple(np.asarray(volume.direction_matrix, dtype=float).flatten()))

            # Binary threshold for lung parenchymal attenuation (-1024 HU to -380 HU)
            air = sitk.BinaryThreshold(img, lowerThreshold=-1024, upperThreshold=-380, insideValue=1, outsideValue=0)
            cc = sitk.ConnectedComponent(air)
            relabeled = sitk.RelabelComponent(cc)

            stats = sitk.LabelShapeStatisticsImageFilter()
            stats.Execute(relabeled)
            labels = stats.GetLabels()
            arr = sitk.GetArrayFromImage(relabeled)

            # Map voxel columns to physical X coordinates to respect anatomical direction matrix
            origin = np.asarray(volume.origin_xyz, dtype=float)
            spacing = np.asarray(volume.spacing_xyz, dtype=float)
            dir_mat = np.asarray(volume.direction_matrix, dtype=float).reshape((3, 3))
            mid_x_phys = origin[0] + (dir_mat[0, 0] * (x_dim / 2.0) * spacing[0])
            col_indices = np.arange(x_dim, dtype=float)
            phys_x_cols = origin[0] + (dir_mat[0, 0] * col_indices * spacing[0])
            if dir_mat[0, 0] >= 0:
                is_right_col = phys_x_cols < mid_x_phys
                is_left_col = phys_x_cols >= mid_x_phys
            else:
                is_right_col = phys_x_cols > mid_x_phys
                is_left_col = phys_x_cols <= mid_x_phys

            # Robust Background & Scanner Air Exclusion:
            # Ambient room air, scanner bore boundary, and scanner table air touch the outer perimeter of the axial FOV.
            # Lungs are fully enclosed within the thoracic cage (ribs + chest wall) and NEVER touch the axial borders.
            border_rim = np.zeros((y_dim, x_dim), dtype=bool)
            border_margin = max(4, int(min(x_dim, y_dim) * 0.015))
            border_rim[:border_margin, :] = True       # Anterior border
            border_rim[-border_margin:, :] = True      # Posterior border
            border_rim[:, :border_margin] = True       # Left border
            border_rim[:, -border_margin:] = True      # Right border

            border_voxels = arr[:, border_rim]
            border_labels = set(np.unique(border_voxels))
            border_labels.discard(0)  # Ignore background non-air

            # Filter candidates: must be internal air (not touching axial perimeter) and large enough to be lung
            candidates = []
            for l in labels:
                if l in border_labels:
                    continue
                npix = stats.GetNumberOfPixels(l)
                if npix < 1500:
                    continue
                x_min, y_min, z_min, x_sz, y_sz, z_sz = stats.GetBoundingBox(l)
                x_max = x_min + x_sz
                y_max = y_min + y_sz

                # Exclude scanner bed / couch zone (posterior margin & slab-like table cushions)
                c_y = stats.GetCentroid(l)[1]
                if y_min > y_dim * 0.68 or c_y > y_dim * 0.70:
                    continue
                if (x_sz / max(y_sz, 1) > 2.8) and (c_y > y_dim * 0.55):
                    continue

                # Ensure component does not touch axial boundaries
                if x_min <= border_margin or x_max >= x_dim - border_margin or y_min <= border_margin:
                    continue

                candidates.append((l, npix, stats.GetCentroid(l)))

            # Sort internal candidates by voxel count descending (lungs are the dominant internal air organs)
            candidates.sort(key=lambda item: item[1], reverse=True)

            if candidates:
                # Check if the single largest component is bilateral (spans across both left and right hemithoraces)
                l_dom, npix_dom, c_dom = candidates[0]
                comp_dom = (arr == l_dom)
                n_right_dom = np.count_nonzero(comp_dom & is_right_col[None, None, :])
                n_left_dom = np.count_nonzero(comp_dom & is_left_col[None, None, :])
                n_total_dom = n_right_dom + n_left_dom

                is_bilateral_dom = (n_total_dom > 10000 and 
                                    n_right_dom > 0.15 * n_total_dom and 
                                    n_left_dom > 0.15 * n_total_dom)

                if is_bilateral_dom:
                    # Single merged bilateral component: partition into Right Lung (4) and Left Lung (3)
                    mask[comp_dom & is_right_col[None, None, :]] = 4
                    mask[comp_dom & is_left_col[None, None, :]] = 3
                elif len(candidates) >= 2:
                    # Two distinct lung components: rank by physical X centroid
                    # In DICOM LPS convention: Patient Right is negative X, Patient Left is positive X (c_right < c_left)
                    c1_item = candidates[0]
                    c2_item = candidates[1]
                    if c1_item[2][0] < c2_item[2][0]:
                        right_cand, left_cand = c1_item, c2_item
                    else:
                        right_cand, left_cand = c2_item, c1_item

                    mask[arr == right_cand[0]] = 4
                    mask[arr == left_cand[0]] = 3

                    # Optional secondary accessory components (3rd and 4th candidates)
                    for l_extra, npix_extra, c_extra in candidates[2:4]:
                        if npix_extra > 2000:
                            # Attach to closest hemithorax
                            dist_to_r = abs(c_extra[0] - right_cand[2][0])
                            dist_to_l = abs(c_extra[0] - left_cand[2][0])
                            tgt_lbl = 4 if dist_to_r < dist_to_l else 3
                            mask[arr == l_extra] = tgt_lbl
                else:
                    # Single unilateral component
                    lbl = 4 if c_dom[0] < mid_x_phys else 3
                    mask[comp_dom] = lbl

                # Morphological hole-filling & closing on both lungs (3 and 4)
                # Removes internal bronchovascular cavities to produce clean, watertight surfaces
                for target_lbl in (3, 4):
                    lung_bin = (mask == target_lbl)
                    if np.count_nonzero(lung_bin) > 0:
                        lung_filled = ndimage.binary_fill_holes(lung_bin)
                        struct = ndimage.generate_binary_structure(3, 1)
                        lung_closed = ndimage.binary_closing(lung_filled, structure=struct, iterations=1)
                        mask[mask == target_lbl] = 0
                        mask[lung_closed] = target_lbl

                # 1b. Trachea & Airway Extraction (Label 5) from superior slices
                try:
                    trachea_mask = np.zeros_like(ct, dtype=bool)
                    cx, cy = x_dim // 2, y_dim // 2

                    for z in range(z_dim - 1, 0, -1):
                        slice_air = (ct[z] < -600)
                        lbls, num = ndimage.label(slice_air)
                        found = False
                        for i in range(1, num + 1):
                            comp = (lbls == i)
                            y_idx, x_idx = np.where(comp)
                            if len(x_idx) < 25 or len(x_idx) > 2500:
                                continue
                            c_x = np.mean(x_idx)
                            c_y = np.mean(y_idx)
                            if abs(c_x - cx) < 35 and abs(c_y - (cy - 5)) < 45:
                                width = x_idx.max() - x_idx.min()
                                height = y_idx.max() - y_idx.min()
                                if 0.4 < width / max(height, 1) < 2.5 and width < 50 and height < 50:
                                    trachea_mask[z, comp] = True
                                    found = True
                                    break
                        if not found and z < z_dim - 30:
                            break

                    if np.count_nonzero(trachea_mask) > 1000:
                        mask[trachea_mask] = 5
                except Exception as trach_err:
                    logger.debug(f"Trachea refinement skipped: {trach_err}")

                volume.mask_array = mask
                volume.labels = sorted([int(v) for v in np.unique(mask) if v > 0])
                logger.info(f"Auto-segmented lungs for scan '{volume.scan_id}': labels={volume.labels}")
                return mask
        except Exception as sitk_err:
            logger.warning(f"SimpleITK auto-segmentation failed for {volume.scan_id}: {sitk_err}. Falling back to NumPy.")

        # 2. Fallback: Fast NumPy-based lung thresholding with boundary exclusion
        from scipy import ndimage
        lung_hu = (ct >= -1024) & (ct <= -380)
        margin_x = max(int(x_dim * 0.08), 3)
        margin_y_top = max(int(y_dim * 0.08), 3)
        margin_y_bottom = max(int(y_dim * 0.22), 3)  # Exclude couch pad at posterior margin
        interior = np.zeros_like(lung_hu, dtype=bool)
        interior[:, margin_y_top:y_dim - margin_y_bottom, margin_x:x_dim - margin_x] = True

        candidate_voxels = lung_hu & interior
        mid_x_idx = x_dim // 2
        right_bin = candidate_voxels & (np.arange(x_dim)[None, None, :] < mid_x_idx)
        left_bin = candidate_voxels & (np.arange(x_dim)[None, None, :] >= mid_x_idx)

        # Fill holes
        struct = ndimage.generate_binary_structure(3, 1)
        if np.count_nonzero(right_bin) > 0:
            right_bin = ndimage.binary_fill_holes(right_bin)
            right_bin = ndimage.binary_closing(right_bin, structure=struct, iterations=1)
            mask[right_bin] = 4

        if np.count_nonzero(left_bin) > 0:
            left_bin = ndimage.binary_fill_holes(left_bin)
            left_bin = ndimage.binary_closing(left_bin, structure=struct, iterations=1)
            mask[left_bin] = 3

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
        elif structure_lower in ("pathology_foci", "dense_foci", "opacities"):
            lung_env = np.isin(mask, [3, 4])
            binary = (lung_env & (volume.ct_array > -350.0)).astype(np.uint8)
            if np.count_nonzero(binary) < 20:
                return np.empty((0, 3)), np.empty((0, 3)), {"empty": True}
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
        try:
            vertices_zyx, faces, normals, _ = marching_cubes(
                padded_binary,
                level=0.5,
                step_size=step,
                allow_degenerate=False,
                method="lewiner"
            )
            # If step > 1, check whether Lewiner generated non-manifold edges and fallback to Lorensen if needed
            if step > 1:
                test_m = trimesh.Trimesh(vertices=vertices_zyx, faces=faces, process=False)
                if not test_m.is_watertight:
                    v_lor, f_lor, _, _ = marching_cubes(
                        padded_binary,
                        level=0.5,
                        step_size=step,
                        allow_degenerate=False,
                        method="lorensen"
                    )
                    test_lor = trimesh.Trimesh(vertices=v_lor, faces=f_lor, process=False)
                    if test_lor.is_watertight:
                        vertices_zyx, faces = v_lor, f_lor
        except Exception:
            vertices_zyx, faces, normals, _ = marching_cubes(
                padded_binary,
                level=0.5,
                step_size=step,
                allow_degenerate=False,
                method="lorensen"
            )

        # Convert ZYX vertices to anatomical physical coordinates (mm)
        # marching_cubes output vertices are already in the array's full voxel index space
        origin = np.asarray(volume.origin_xyz, dtype=float)
        spacing = np.asarray(volume.spacing_xyz, dtype=float)
        dir_mat = volume.direction_matrix

        physical_vertices = voxel_zyx_to_physical(
            vertices_zyx=vertices_zyx,
            origin=origin,
            spacing_xyz=spacing,
            direction_3x3=dir_mat,
            step=1,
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

        return "\n".join(lines)


    @classmethod
    def format_multi_structure_obj(
        cls,
        structures: List[Tuple[str, np.ndarray, np.ndarray]],
        annotations: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """Serializes multiple anatomical structures (e.g. Lung_3, Lung_4) into a unified multi-object OBJ."""
        lines = [
            "# LungVision AI 3D Mesh Export (Multi-Structure)",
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

        return "\n".join(lines)

    @classmethod
    def compute_regional_hu_profile(
        cls,
        volume: CTVolume,
        virtual_pathology: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Computes six-zone (Upper/Mid/Lower x Left/Right) parenchymal HU statistics inside lung masks."""
        from backend.app.services.ct.drr_service import apply_virtual_pathology_preset

        if volume.mask_array is None:
            cls.auto_segment_volume(volume)

        sim_ct, _ = apply_virtual_pathology_preset(
            volume.ct_array, volume.mask_array, virtual_pathology
        )
        mask = volume.mask_array
        if mask is None:
            return {
                "total_lung_voxels": 0,
                "mean_lung_hu": -850.0,
                "high_attenuation_pct": 0.0,
                "emphysema_pct": 0.0,
                "zones": [],
            }

        zones: List[Dict[str, Any]] = []
        lung_specs = [
            (4, "right", "Right Lung"),
            (3, "left", "Left Lung"),
        ]
        region_specs = [
            ("upper", "Upper", 2.0 / 3.0, 1.01),
            ("middle", "Middle", 1.0 / 3.0, 2.0 / 3.0),
            ("lower", "Lower", -0.01, 1.0 / 3.0),
        ]

        z_indices = np.arange(sim_ct.shape[0], dtype=float)[:, None, None]

        for lbl, lung_key, lung_label in lung_specs:
            lung_mask = mask == lbl
            if not np.any(lung_mask):
                for reg_key, reg_label, _, _ in region_specs:
                    zones.append({
                        "zone_id": f"{lung_key}_{reg_key}",
                        "label": f"{lung_label} — {reg_label}",
                        "lung": lung_key,
                        "region": reg_key,
                        "voxel_count": 0,
                        "mean_hu": 0.0,
                        "std_hu": 0.0,
                        "p90_hu": 0.0,
                        "high_attenuation_pct": 0.0,
                        "emphysema_pct": 0.0,
                    })
                continue

            z_vals = np.where(lung_mask)[0]
            z_min, z_max = int(z_vals.min()), int(z_vals.max())
            z_span = max(float(z_max - z_min), 1.0)
            z_frac = (z_indices - z_min) / z_span

            for reg_key, reg_label, f_lo, f_hi in region_specs:
                zone_mask = lung_mask & (z_frac >= f_lo) & (z_frac < f_hi)
                vox_cnt = int(np.count_nonzero(zone_mask))
                if vox_cnt == 0:
                    zones.append({
                        "zone_id": f"{lung_key}_{reg_key}",
                        "label": f"{lung_label} — {reg_label}",
                        "lung": lung_key,
                        "region": reg_key,
                        "voxel_count": 0,
                        "mean_hu": 0.0,
                        "std_hu": 0.0,
                        "p90_hu": 0.0,
                        "high_attenuation_pct": 0.0,
                        "emphysema_pct": 0.0,
                    })
                    continue
                hu_vals = sim_ct[zone_mask].astype(np.float32)
                zones.append({
                    "zone_id": f"{lung_key}_{reg_key}",
                    "label": f"{lung_label} — {reg_label}",
                    "lung": lung_key,
                    "region": reg_key,
                    "voxel_count": vox_cnt,
                    "mean_hu": round(float(np.mean(hu_vals)), 1),
                    "std_hu": round(float(np.std(hu_vals)), 1),
                    "p90_hu": round(float(np.percentile(hu_vals, 90)), 1),
                    "high_attenuation_pct": round(float(np.mean(hu_vals > -350.0) * 100.0), 2),
                    "emphysema_pct": round(float(np.mean(hu_vals < -950.0) * 100.0), 2),
                })

        all_lung = np.isin(mask, [3, 4])
        total_vox = int(np.count_nonzero(all_lung))
        if total_vox > 0:
            all_hu = sim_ct[all_lung].astype(np.float32)
            mean_hu = round(float(np.mean(all_hu)), 1)
            high_pct = round(float(np.mean(all_hu > -350.0) * 100.0), 2)
            emp_pct = round(float(np.mean(all_hu < -950.0) * 100.0), 2)
        else:
            mean_hu, high_pct, emp_pct = -850.0, 0.0, 0.0

        return {
            "total_lung_voxels": total_vox,
            "mean_lung_hu": mean_hu,
            "high_attenuation_pct": high_pct,
            "emphysema_pct": emp_pct,
            "zones": zones,
        }


mesh_service = CTMeshService()

