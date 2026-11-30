"""
LungVision AI — Digitally Reconstructed Radiograph (DRR) Service
Service: backend/app/services/ct/drr_service.py
Version: 1.0.0

Generates physically verified Frontal (PA) and Lateral (LL) Digitally Reconstructed
Radiographs (DRRs) from 3D thoracic CT volumes using Beer-Lambert ray attenuation physics
and DICOM LPS coordinate calibration.
"""

import base64
import io
import math
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from backend.app.core.errors import LungVisionException, ResourceNotFoundError
from backend.app.core.logging import logger
from backend.app.services.ct.loader import CTVolume

VALID_VIRTUAL_PATHOLOGIES = ("focal_consolidation", "pleural_effusion", "pneumothorax_apex")


def apply_virtual_pathology_preset(
    ct_arr: np.ndarray,
    mask_arr: Optional[np.ndarray],
    virtual_pathology: Optional[str],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Returns an isolated simulated copy of CT HU array and an optional binary lesion mask
    for educational pathology simulation and synthetic DRR augmentation without mutating source CTVolume.
    """
    if not virtual_pathology:
        return ct_arr, None

    preset = virtual_pathology.strip().lower()
    if preset not in VALID_VIRTUAL_PATHOLOGIES:
        raise LungVisionException(
            f"Unsupported virtual pathology preset '{virtual_pathology}'. "
            f"Expected one of: {', '.join(VALID_VIRTUAL_PATHOLOGIES)}.",
            error_code="INVALID_VIRTUAL_PATHOLOGY",
            status_code=400,
        )

    sim_ct = np.array(ct_arr, dtype=np.float32, copy=True)
    z_dim, y_dim, x_dim = sim_ct.shape
    zz, yy, xx = np.ogrid[:z_dim, :y_dim, :x_dim]

    if mask_arr is not None:
        right_lung = mask_arr == 4
        left_lung = mask_arr == 3
        any_lung = right_lung | left_lung
    else:
        any_lung = np.ones_like(sim_ct, dtype=bool)
        right_lung = xx >= (x_dim // 2)

    target_region = right_lung if np.any(right_lung) else any_lung
    lesion_mask = np.zeros_like(sim_ct, dtype=np.float32)

    if preset == "focal_consolidation":
        # Place localized air-space opacity (~ +25 HU core) in right mid-lower lung
        zs, ys, xs = np.where(target_region)
        cz = float(np.percentile(zs, 38)) if len(zs) else z_dim * 0.4
        cy = float(np.mean(ys)) if len(ys) else y_dim * 0.5
        cx = float(np.mean(xs)) if len(xs) else x_dim * 0.68
        rz = max(z_dim * 0.16, 4.0)
        ry = max(y_dim * 0.13, 6.0)
        rx = max(x_dim * 0.11, 6.0)
        dist2 = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        blend = np.exp(-1.4 * np.clip(dist2, 0.0, 8.0)) * target_region.astype(np.float32)
        sim_ct = sim_ct + blend * 900.0  # raises -850 HU toward +50 HU consolidation
        lesion_mask = (blend > 0.35).astype(np.float32)
    elif preset == "pleural_effusion":
        # Dependent subpulmonic/posterior fluid meniscus (~ 0 HU) in lower third of right hemithorax
        zs, ys, _ = np.where(target_region)
        z_cut = float(np.percentile(zs, 30)) if len(zs) else z_dim * 0.3
        y_mid = float(np.percentile(ys, 42)) if len(ys) else y_dim * 0.45
        eff_region = target_region & (zz <= z_cut) & (yy >= y_mid)
        soft_mask = ndi.gaussian_filter(eff_region.astype(np.float32), sigma=1.2)
        sim_ct = sim_ct * (1.0 - soft_mask) + 15.0 * soft_mask
        lesion_mask = (soft_mask > 0.3).astype(np.float32)
    elif preset == "pneumothorax_apex":
        # Hyperlucent apical air pocket (-1000 HU) + collapsed medial lung rim edge
        zs, ys, xs = np.where(target_region)
        z_apex = float(np.percentile(zs, 76)) if len(zs) else z_dim * 0.78
        x_lat = float(np.percentile(xs, 62)) if len(xs) else x_dim * 0.75
        pneumo = target_region & (zz >= z_apex) & (xx >= x_lat)
        soft_air = ndi.gaussian_filter(pneumo.astype(np.float32), sigma=1.0)
        sim_ct = sim_ct * (1.0 - soft_air) + (-1000.0) * soft_air
        lesion_mask = (soft_air > 0.3).astype(np.float32)

    return sim_ct, lesion_mask


class CTDRRService:
    """
    Simulates radiographic projection physics through a 3D CT volume.
    Preserves DICOM LPS spatial coordinates, millimeter spacing, and attenuation coefficients.
    """

    # Physical linear attenuation constant for water at ~70 keV effective diagnostic energy
    MU_WATER_PER_MM: float = 0.0193  # 0.193 cm^-1

    @staticmethod
    def hu_to_linear_attenuation(ct_hu: np.ndarray) -> np.ndarray:
        """
        Converts Hounsfield Units (-1024 to +3071) to linear attenuation coefficients (mm^-1).
        mu = mu_water * max(0, 1 + HU / 1000)
        """
        clamped_hu = np.maximum(ct_hu.astype(np.float32), -1000.0)
        mu = CTDRRService.MU_WATER_PER_MM * (1.0 + clamped_hu / 1000.0)
        return np.maximum(mu, 0.0)

    @staticmethod
    def _normalize_radiograph(line_integral: np.ndarray) -> np.ndarray:
        """
        Normalizes line integrals into radiographic display values [0, 255] uint8.
        Beer-Lambert transmission I = I0 * exp(-P).
        In X-ray imaging, high attenuation (bone, heart) appears bright/white,
        low attenuation (air) appears dark/black.
        """
        p_min = float(np.percentile(line_integral, 1.0))
        p_max = float(np.percentile(line_integral, 99.0))
        if p_max <= p_min:
            p_max = p_min + 1e-4

        norm = (line_integral - p_min) / (p_max - p_min)
        norm = np.clip(norm, 0.0, 1.0)
        return (norm * 255.0).astype(np.uint8)

    @staticmethod
    def _simulate_poisson_noise(line_integral: np.ndarray, photon_count_n0: float = 1e5) -> np.ndarray:
        """Simulates Poisson quantum photon noise: N ~ Poisson(N0 * exp(-P))."""
        trans = photon_count_n0 * np.exp(-line_integral)
        noisy_trans = np.random.poisson(trans)
        noisy_trans = np.maximum(noisy_trans, 1.0)
        return -np.log(noisy_trans / photon_count_n0)

    @staticmethod
    def _rotate_3d_arrays(
        ct_arr: np.ndarray,
        lung_bin: Optional[np.ndarray],
        lesion_arr: Optional[np.ndarray],
        rotation_deg: float,
        tilt_deg: float,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Rotates CT HU and binary/lesion masks in 3D when yaw or tilt are non-zero."""
        rot_ct = ct_arr
        rot_lung = lung_bin
        rot_lesion = lesion_arr

        if abs(rotation_deg) > 1e-3:
            rot_ct = ndi.rotate(rot_ct, angle=rotation_deg, axes=(1, 2), reshape=False, order=1, mode="constant", cval=-1000.0)
            if rot_lung is not None:
                rot_lung = ndi.rotate(rot_lung, angle=rotation_deg, axes=(1, 2), reshape=False, order=0, mode="constant", cval=0.0)
            if rot_lesion is not None:
                rot_lesion = ndi.rotate(rot_lesion, angle=rotation_deg, axes=(1, 2), reshape=False, order=1, mode="constant", cval=0.0)

        if abs(tilt_deg) > 1e-3:
            rot_ct = ndi.rotate(rot_ct, angle=tilt_deg, axes=(0, 1), reshape=False, order=1, mode="constant", cval=-1000.0)
            if rot_lung is not None:
                rot_lung = ndi.rotate(rot_lung, angle=tilt_deg, axes=(0, 1), reshape=False, order=0, mode="constant", cval=0.0)
            if rot_lesion is not None:
                rot_lesion = ndi.rotate(rot_lesion, angle=tilt_deg, axes=(0, 1), reshape=False, order=1, mode="constant", cval=0.0)

        return rot_ct, rot_lung, rot_lesion

    @staticmethod
    def _slab_bounds(dim_len: int, slab_thickness_pct: float, slab_center_pct: float) -> Tuple[int, int]:
        """Computes clamped ray-integration slice range along the projection axis."""
        if slab_thickness_pct >= 99.9:
            return 0, dim_len
        half_span = max(1.0, (dim_len * (slab_thickness_pct / 100.0)) / 2.0)
        center = (dim_len - 1) * (slab_center_pct / 100.0)
        start = max(0, int(math.floor(center - half_span)))
        end = min(dim_len, int(math.ceil(center + half_span)))
        if end <= start:
            end = min(dim_len, start + 1)
        return start, end

    @staticmethod
    def _rotate_point_zyx(
        pt_zyx: Tuple[float, float, float],
        shape_zyx: Tuple[int, int, int],
        rotation_deg: float,
        tilt_deg: float,
    ) -> Tuple[float, float, float]:
        """Applies exact matching yaw (axes Y,X) and tilt (axes Z,Y) center-relative rotations to a 3D voxel point."""
        z, y, x = pt_zyx
        cz = (shape_zyx[0] - 1) / 2.0
        cy = (shape_zyx[1] - 1) / 2.0
        cx = (shape_zyx[2] - 1) / 2.0
        dz, dy, dx = z - cz, y - cy, x - cx

        if abs(rotation_deg) > 1e-3:
            th = math.radians(rotation_deg)
            ny = dy * math.cos(th) - dx * math.sin(th)
            nx = dy * math.sin(th) + dx * math.cos(th)
            dy, dx = ny, nx

        if abs(tilt_deg) > 1e-3:
            ph = math.radians(tilt_deg)
            nz = dz * math.cos(ph) - dy * math.sin(ph)
            ny = dz * math.sin(ph) + dy * math.cos(ph)
            dz, dy = nz, ny

        return dz + cz, dy + cy, dx + cx

    @classmethod
    def _project_nodules_and_target_grid(
        cls,
        volume: CTVolume,
        lesion_proj: Optional[np.ndarray],
        is_lateral: bool,
        rotation_deg: float,
        tilt_deg: float,
        fov_width_mm: float,
        grid_size: int = 32,
    ) -> Tuple[List[Dict[str, Any]], List[List[float]]]:
        """Projects 3D LUNA16 nodule centers + any virtual pathology focus into normalized 2D DRR space and a 32x32 target grid."""
        z_dim, y_dim, x_dim = volume.ct_array.shape
        projected: List[Dict[str, Any]] = []
        heatmap = np.zeros((grid_size, grid_size), dtype=np.float32)

        anns = volume.annotations or []
        out_of_grid = any(
            float(a.get("continuous_x", a.get("voxel_x", 0))) < 0
            or float(a.get("continuous_x", a.get("voxel_x", 0))) >= x_dim
            or float(a.get("continuous_y", a.get("voxel_y", 0))) < 0
            or float(a.get("continuous_y", a.get("voxel_y", 0))) >= y_dim
            or float(a.get("continuous_z", a.get("voxel_z", 0))) < 0
            or float(a.get("continuous_z", a.get("voxel_z", 0))) >= z_dim
            for a in anns
        )

        # If reference annotations come from full-FOV parent coordinates larger than synthetic subvolume dims,
        # normalize proportionally into the segmented lung bounding box so 2D DRR targets align with lung parenchyma.
        if out_of_grid and anns:
            cxs = [float(a.get("continuous_x", a.get("voxel_x", x_dim / 2.0))) for a in anns]
            cys = [float(a.get("continuous_y", a.get("voxel_y", y_dim / 2.0))) for a in anns]
            czs = [float(a.get("continuous_z", a.get("voxel_z", z_dim / 2.0))) for a in anns]
            ax_min, ax_max = min(cxs), max(cxs)
            ay_min, ay_max = min(cys), max(cys)
            az_min, az_max = min(czs), max(czs)
            if volume.mask_array is not None and np.any(np.isin(volume.mask_array, [3, 4])):
                lz, ly, lx = np.where(np.isin(volume.mask_array, [3, 4]))
                tz0, tz1 = float(lz.min()) + 2.0, float(lz.max()) - 2.0
                ty0, ty1 = float(ly.min()) + 4.0, float(ly.max()) - 4.0
                tx0, tx1 = float(lx.min()) + 4.0, float(lx.max()) - 4.0
            else:
                tz0, tz1 = z_dim * 0.18, z_dim * 0.85
                ty0, ty1 = y_dim * 0.25, y_dim * 0.75
                tx0, tx1 = x_dim * 0.18, x_dim * 0.82

        for ann in anns:
            raw_vz = float(ann.get("continuous_z", ann.get("voxel_z", z_dim / 2.0)))
            raw_vy = float(ann.get("continuous_y", ann.get("voxel_y", y_dim / 2.0)))
            raw_vx = float(ann.get("continuous_x", ann.get("voxel_x", x_dim / 2.0)))
            if out_of_grid:
                vz = tz0 + ((raw_vz - az_min) / max(az_max - az_min, 1.0)) * (tz1 - tz0)
                vy = ty0 + ((raw_vy - ay_min) / max(ay_max - ay_min, 1.0)) * (ty1 - ty0)
                vx = tx0 + ((raw_vx - ax_min) / max(ax_max - ax_min, 1.0)) * (tx1 - tx0)
            else:
                vz, vy, vx = raw_vz, raw_vy, raw_vx

            rz, ry, rx = cls._rotate_point_zyx((vz, vy, vx), (z_dim, y_dim, x_dim), rotation_deg, tilt_deg)

            # DRR row is reversed Z (superior at row 0); col is reversed X for PA and regular Y for LL
            y_norm = float(np.clip((z_dim - 1 - rz) / max(z_dim - 1, 1), 0.0, 1.0))
            if not is_lateral:
                x_norm = float(np.clip((x_dim - 1 - rx) / max(x_dim - 1, 1), 0.0, 1.0))
            else:
                x_norm = float(np.clip(ry / max(y_dim - 1, 1), 0.0, 1.0))

            diam_mm = float(ann.get("diameter_mm", 6.0))
            radius_norm = float(max(0.02, min(0.15, (diam_mm / 2.0) / max(fov_width_mm, 1.0))))
            projected.append({
                "nodule_id": ann.get("nodule_id"),
                "x_norm": round(x_norm, 4),
                "y_norm": round(y_norm, 4),
                "radius_norm": round(radius_norm, 4),
                "diameter_mm": round(diam_mm, 2),
                "depth_voxel": round(ry if not is_lateral else rx, 2),
            })

            gy, gx = np.ogrid[:grid_size, :grid_size]
            cy_g = y_norm * (grid_size - 1)
            cx_g = x_norm * (grid_size - 1)
            sigma = max(1.0, radius_norm * grid_size * 1.4)
            gauss = np.exp(-((gy - cy_g) ** 2 + (gx - cx_g) ** 2) / (2.0 * sigma ** 2))
            heatmap = np.maximum(heatmap, gauss)

        if lesion_proj is not None and float(np.max(lesion_proj)) > 0.0:
            norm_lesion = lesion_proj / float(np.max(lesion_proj))
            lesion_img = Image.fromarray((np.clip(norm_lesion, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
            lesion_small = np.asarray(lesion_img.resize((grid_size, grid_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            heatmap = np.maximum(heatmap, lesion_small)

        grid_list = [[round(float(v), 4) for v in row] for row in np.clip(heatmap, 0.0, 1.0)]
        return projected, grid_list

    def generate_drr(
        self,
        volume: CTVolume,
        view: str = "frontal",
        sdd_mm: float = 1800.0,
        sod_mm: float = 1450.0,
        overlay_silhouette: bool = False,
        add_noise: bool = False,
        rotation_deg: float = 0.0,
        tilt_deg: float = 0.0,
        slab_thickness_pct: float = 100.0,
        slab_center_pct: float = 50.0,
        virtual_pathology: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Synthesizes a calibrated DRR radiograph from the 3D CT volume.
        Supports optional 3D camera yaw/tilt, thick-slab CT morphing, and isolated virtual pathology simulation.
        """
        start_time = time.time()
        sim_ct, lesion_mask_3d = apply_virtual_pathology_preset(
            volume.ct_array, volume.mask_array, virtual_pathology
        )
        lung_bin_base = (
            np.isin(volume.mask_array, [3, 4]).astype(np.float32)
            if volume.mask_array is not None
            else None
        )

        ct_arr, lung_bin, lesion_arr = self._rotate_3d_arrays(
            sim_ct, lung_bin_base, lesion_mask_3d, rotation_deg, tilt_deg
        )
        z_dim, y_dim, x_dim = ct_arr.shape
        sx, sy, sz = volume.spacing_xyz
        spacing_zyx = (sz, sy, sx)

        # 1. Convert CT HU to linear attenuation mu (mm^-1)
        mu_vol = self.hu_to_linear_attenuation(ct_arr)

        norm_view = view.strip().lower()
        is_lateral = norm_view in ("lateral", "lat", "ll", "lateral_ll")

        if not is_lateral:
            # Frontal (PA) Projection: Ray integrates along Y-axis (Posterior -> Anterior)
            step_size_mm = spacing_zyx[1]  # sy
            y0, y1 = self._slab_bounds(y_dim, slab_thickness_pct, slab_center_pct)
            line_integral_raw = np.sum(mu_vol[:, y0:y1, :], axis=1, dtype=np.float32) * step_size_mm
            # Flip Z so superior is at row 0 (top), flip X so patient right is on viewer's left
            line_integral = line_integral_raw[::-1, ::-1]
            view_code = "frontal_pa"
            view_name = "Frontal Posteroanterior (PA)"
            fov_width_mm = float(x_dim * sx)
            fov_height_mm = float(z_dim * sz)
            axis_integrated = "Y (Posterior -> Anterior)"

            mask_proj = None
            if lung_bin is not None:
                pa_mask_int = np.sum(lung_bin[:, y0:y1, :], axis=1)[::-1, ::-1]
                mask_proj = (pa_mask_int > 0.5).astype(np.uint8) * 255

            lesion_proj = (
                np.sum(lesion_arr[:, y0:y1, :], axis=1)[::-1, ::-1]
                if lesion_arr is not None
                else None
            )
        else:
            # Lateral (LL) Projection: Ray integrates along X-axis (Right -> Left)
            step_size_mm = spacing_zyx[2]  # sx
            x0, x1 = self._slab_bounds(x_dim, slab_thickness_pct, slab_center_pct)
            line_integral_raw = np.sum(mu_vol[:, :, x0:x1], axis=2, dtype=np.float32) * step_size_mm
            # Flip Z vertically so superior is at row 0 (top)
            line_integral = line_integral_raw[::-1, :]
            view_code = "lateral_ll"
            view_name = "Lateral Left-to-Right (LL)"
            fov_width_mm = float(y_dim * sy)
            fov_height_mm = float(z_dim * sz)
            axis_integrated = "X (Right -> Left)"

            mask_proj = None
            if lung_bin is not None:
                lat_mask_int = np.sum(lung_bin[:, :, x0:x1], axis=2)[::-1, :]
                mask_proj = (lat_mask_int > 0.5).astype(np.uint8) * 255

            lesion_proj = (
                np.sum(lesion_arr[:, :, x0:x1], axis=2)[::-1, :]
                if lesion_arr is not None
                else None
            )

        # 2. Add Poisson quantum noise if enabled
        if add_noise:
            disp_integral = self._simulate_poisson_noise(line_integral)
        else:
            disp_integral = line_integral

        # 3. Radiographic contrast normalization
        norm_img_arr = self._normalize_radiograph(disp_integral)
        h, w = norm_img_arr.shape

        # 4. Generate PNG Base64
        pil_img = Image.fromarray(norm_img_arr, mode="L")
        
        # Optional overlay of cyan silhouette boundary
        mask_base64 = None
        if overlay_silhouette and mask_proj is not None:
            # Create RGB overlay
            rgb_img = pil_img.convert("RGBA")
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            overlay_data = np.zeros((h, w, 4), dtype=np.uint8)
            eroded = ndi.binary_erosion(mask_proj > 0)
            boundary = (mask_proj > 0) & (~eroded)
            overlay_data[boundary] = [0, 242, 254, 220]  # Medical cyan boundary
            overlay_data[(mask_proj > 0) & eroded] = [0, 242, 254, 30]  # Subtle transparent wash
            overlay = Image.fromarray(overlay_data, mode="RGBA")
            blended = Image.alpha_composite(rgb_img, overlay)
            buf = io.BytesIO()
            blended.save(buf, format="PNG")
            img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        else:
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        if mask_proj is not None:
            mask_buf = io.BytesIO()
            Image.fromarray(mask_proj, mode="L").save(mask_buf, format="PNG")
            mask_base64 = base64.b64encode(mask_buf.getvalue()).decode("utf-8")

        projected_nodules, target_heatmap_grid = self._project_nodules_and_target_grid(
            volume=volume,
            lesion_proj=lesion_proj,
            is_lateral=is_lateral,
            rotation_deg=rotation_deg,
            tilt_deg=tilt_deg,
            fov_width_mm=fov_width_mm,
            grid_size=32,
        )

        # 5. Radiographic geometry computation
        magnification = sdd_mm / max(sod_mm, 100.0)
        elapsed_ms = (time.time() - start_time) * 1000.0

        return {
            "success": True,
            "scan_id": volume.scan_id,
            "view": view_code,
            "view_name": view_name,
            "image_base64": f"data:image/png;base64,{img_base64}",
            "mask_overlay_base64": f"data:image/png;base64,{mask_base64}" if mask_base64 else None,
            "dimensions": {
                "width": w,
                "height": h,
            },
            "physical_fov_mm": {
                "width_mm": round(fov_width_mm, 2),
                "height_mm": round(fov_height_mm, 2),
            },
            "geometry": {
                "sdd_mm": float(sdd_mm),
                "sod_mm": float(sod_mm),
                "magnification_factor": round(magnification, 3),
                "axis_integrated": axis_integrated,
                "detector_pixel_pitch_mm": round(max(fov_width_mm / max(w, 1), 0.1), 3),
            },
            "attenuation_stats": {
                "min_line_integral": round(float(np.min(line_integral)), 4),
                "max_line_integral": round(float(np.max(line_integral)), 4),
                "mean_line_integral": round(float(np.mean(line_integral)), 4),
            },
            "rotation_deg": float(rotation_deg),
            "tilt_deg": float(tilt_deg),
            "slab_thickness_pct": float(slab_thickness_pct),
            "slab_center_pct": float(slab_center_pct),
            "virtual_pathology": virtual_pathology.strip().lower() if virtual_pathology else None,
            "projected_nodules": projected_nodules,
            "target_heatmap_grid": target_heatmap_grid,
            "computation_latency_ms": round(elapsed_ms, 2),
            "disclaimer": (
                "Synthesized Digitally Reconstructed Radiograph (DRR) simulated from CT volume "
                "via Beer-Lambert linear attenuation integration for research exploration."
            )
        }

    def generate_training_bundle(
        self,
        volume: CTVolume,
        rotation_deg: float = 0.0,
        tilt_deg: float = 0.0,
        add_noise: bool = True,
        virtual_pathology: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generates a synchronized paired PA/LL training bundle with projected targets and 3D lung/HU labels."""
        from backend.app.services.ct.mesh_service import mesh_service

        t0 = time.time()
        frontal = self.generate_drr(
            volume=volume,
            view="frontal",
            rotation_deg=rotation_deg,
            tilt_deg=tilt_deg,
            add_noise=add_noise,
            virtual_pathology=virtual_pathology,
        )
        lateral = self.generate_drr(
            volume=volume,
            view="lateral",
            rotation_deg=rotation_deg,
            tilt_deg=tilt_deg,
            add_noise=add_noise,
            virtual_pathology=virtual_pathology,
        )
        hu_profile = mesh_service.compute_regional_hu_profile(volume, virtual_pathology=virtual_pathology)

        voxel_ml = volume.voxel_volume_ml
        left_ml = round(float(np.count_nonzero(volume.mask_array == 3) * voxel_ml), 2) if volume.mask_array is not None else 0.0
        right_ml = round(float(np.count_nonzero(volume.mask_array == 4) * voxel_ml), 2) if volume.mask_array is not None else 0.0

        return {
            "success": True,
            "scan_id": volume.scan_id,
            "sample_id": f"{volume.scan_id}_{uuid.uuid4().hex[:8]}",
            "transform": {
                "rotation_deg": float(rotation_deg),
                "tilt_deg": float(tilt_deg),
                "add_noise": bool(add_noise),
                "virtual_pathology": frontal.get("virtual_pathology"),
            },
            "frontal_drr_base64": frontal["image_base64"],
            "lateral_drr_base64": lateral["image_base64"],
            "frontal_mask_base64": frontal.get("mask_overlay_base64"),
            "lateral_mask_base64": lateral.get("mask_overlay_base64"),
            "projected_nodules": frontal.get("projected_nodules", []),
            "target_heatmap_grid": frontal.get("target_heatmap_grid", []),
            "volumetric_targets": {
                "left_lung_ml": left_ml,
                "right_lung_ml": right_ml,
                "total_lung_volume_ml": round(left_ml + right_ml, 2),
                "mean_lung_hu": hu_profile["mean_lung_hu"],
                "high_attenuation_pct": hu_profile["high_attenuation_pct"],
                "emphysema_pct": hu_profile["emphysema_pct"],
            },
            "regional_hu_targets": hu_profile["zones"],
            "generation_latency_ms": round((time.time() - t0) * 1000.0, 2),
        }


drr_service = CTDRRService()

