from typing import Optional
from pathlib import Path
from fastapi import APIRouter, File, Query, Response, UploadFile, status
from fastapi.responses import HTMLResponse, PlainTextResponse
from starlette.concurrency import run_in_threadpool
from backend.app.config import settings
from backend.app.core.security import validate_ct_archive
from backend.app.schemas.ct import (
    CTAnnotationsResponse,
    CTDRRScreenRequest,
    CTDRRScreenResponse,
    CTHUProfileResponse,
    CTMeshQualityResponse,
    CTMeshResponse,
    CTMeasurementResponse,
    CTMetadataResponse,
    CTSliceResponse,
    CTTrainingSampleRequest,
    CTTrainingSampleResponse,
    CTUploadResponse,
    DRRProjectionResponse
)
from backend.app.services.ct.drr_service import drr_service
from backend.app.services.ct_service import ct_service


router = APIRouter(prefix="/ct", tags=["3D Computed Tomography (CT) Exploration"])


@router.post(
    "/upload",
    response_model=CTUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload CT Scan Volume"
)
async def upload_ct_scan(
    file: UploadFile = File(..., description="CT archive (.zip, .nii.gz, .nii, .dcm, .mhd)")
) -> CTUploadResponse:
    """Ingests a 3D CT volume or archive for structural visualization and analysis."""
    content = await file.read()
    validate_ct_archive(file, content, settings.MAX_CT_SIZE_BYTES)
    filename = file.filename or "ct_upload.zip"
    return await run_in_threadpool(ct_service.register_upload, filename, content)


@router.get(
    "/reference/mesh",
    summary="Stream Authoritative Reference 3D Surface Mesh (OBJ)"
)
async def get_reference_mesh(
    structure: str = Query("lungs", description="Anatomical structure: 'lungs', 'left_lung', 'right_lung'"),
    download: bool = Query(False, description="If true, sets attachment header for file download")
):
    """Streams the verified authoritative Wavefront OBJ mesh directly from Viewer Result."""
    obj_data = await run_in_threadpool(ct_service.get_reference_mesh_obj, structure=structure)
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="lungvision_reference_{structure}.obj"'
    return PlainTextResponse(content=obj_data, media_type="text/plain", headers=headers)


@router.get(
    "/reference/model-data",
    summary="Get Reference 3D Model Data JSON"
)
async def get_reference_model_data():
    """Returns the verified reference 3D model data with vertex coordinates, face indices, colors, and 12 LUNA16 nodules."""
    return await run_in_threadpool(ct_service.get_reference_model_data)


@router.get(
    "/reference/metrics",
    summary="Get Reference Volumetry & Topology Quality Metrics"
)
async def get_reference_metrics():
    """Returns certified volumetric and mesh quality validation metrics from notebook audits."""
    return await run_in_threadpool(ct_service.get_reference_metrics)


@router.get(
    "/{scan_id}",
    response_model=CTMetadataResponse,
    summary="Get CT Scan Summary"
)
async def get_ct_scan_summary(scan_id: str) -> CTMetadataResponse:
    """Retrieves spatial properties and configuration for a registered CT scan."""
    return ct_service.get_metadata(scan_id)


@router.get(
    "/{scan_id}/metadata",
    response_model=CTMetadataResponse,
    summary="Get Detailed Volume Metadata"
)
async def get_ct_metadata(scan_id: str) -> CTMetadataResponse:
    """Retrieves dimensional bounds, spacing, origin, direction matrix, labels, and window presets."""
    return ct_service.get_metadata(scan_id)


@router.get(
    "/{scan_id}/slice",
    response_model=CTSliceResponse,
    summary="Extract Orthogonal 2D Slice"
)
async def get_ct_slice(
    scan_id: str,
    view: str = Query("axial", description="Orthogonal view: 'axial', 'coronal', 'sagittal'"),
    slice_index: int = Query(32, ge=0, description="Slice depth index"),
    window: str = Query("lung", description="Window preset: 'lung', 'mediastinum', 'bone', 'abdomen'"),
    window_center: Optional[float] = Query(None, description="Custom HU window center"),
    window_width: Optional[float] = Query(None, description="Custom HU window width"),
    overlay_mask: bool = Query(True, description="Whether to alpha-blend segmentation mask contour"),
    show_nodules: bool = Query(True, description="Whether to render intersecting nodule markers")
) -> CTSliceResponse:
    """Extracts a windowed cross-sectional slice image encoded as base64 PNG."""
    return await run_in_threadpool(
        ct_service.get_slice,
        scan_id=scan_id,
        view=view,
        slice_index=slice_index,
        window=window,
        window_center=window_center,
        window_width=window_width,
        overlay_mask=overlay_mask,
        show_nodules=show_nodules
    )


@router.get(
    "/{scan_id}/annotations",
    response_model=CTAnnotationsResponse,
    summary="Get LUNA16 Nodule Annotations"
)
async def get_ct_annotations(scan_id: str) -> CTAnnotationsResponse:
    """Retrieves all mapped LUNA16 nodule annotations with physical mm and discrete voxel coordinates."""
    return ct_service.get_annotations(scan_id)


@router.get(
    "/{scan_id}/mesh",
    summary="Stream 3D Surface Mesh (OBJ)"
)
async def get_ct_mesh(
    scan_id: str,
    structure: str = Query("lungs", description="Anatomical structure: 'lungs', 'left_lung', 'right_lung', 'airways'"),
    step: int = Query(1, ge=1, le=8, description="Marching cubes downsampling step (1=full, 2=lightweight)"),
    pad_boundary: bool = Query(True, description="Apply 1-voxel padding to ensure watertight closed surfaces"),
    download: bool = Query(False, description="If true, sets attachment header for file download")
):
    """Generates and streams a 3D Wavefront OBJ mesh with physical coordinates for Three.js rendering."""
    obj_data, metadata = await run_in_threadpool(
        ct_service.generate_surface_mesh,
        scan_id=scan_id,
        structure=structure,
        step=step,
        pad_boundary=pad_boundary
    )

    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{scan_id}_{structure}.obj"'

    return PlainTextResponse(content=obj_data, media_type="text/plain", headers=headers)


@router.get(
    "/{scan_id}/mesh/quality",
    response_model=CTMeshQualityResponse,
    summary="Get 3D Mesh Quality Audit Metrics"
)
async def get_mesh_quality(
    scan_id: str,
    structure: str = Query("lungs", description="Target structure to audit")
) -> CTMeshQualityResponse:
    """Evaluates mesh watertightness, Euler number, winding consistency, and mesh vs voxel volume discrepancy."""
    return await run_in_threadpool(ct_service.get_mesh_quality, scan_id=scan_id, structure=structure)


@router.get(
    "/{scan_id}/measurements",
    response_model=CTMeasurementResponse,
    summary="Quantitative Lung Volume Analysis"
)
async def get_ct_measurements(scan_id: str) -> CTMeasurementResponse:
    """Computes exact physical lung volumes in mL, symmetry ratios, and full label distribution audit."""
    return await run_in_threadpool(ct_service.get_measurements, scan_id)


@router.get(
    "/{scan_id}/segmentation",
    summary="Get Structural Segmentation Metadata"
)
async def get_ct_segmentation(scan_id: str):
    """Returns segmentation structural boundaries and available label channels."""
    metadata = ct_service.get_metadata(scan_id)
    return {
        "scan_id": scan_id,
        "segmentation_type": "anatomical_compartment",
        "available_structures": metadata.anatomical_structures,
        "labels_present": metadata.labels_present,
        "status": "exploratory_structural_only",
        "disclaimer": (
            "CT segmentation is structural for 3D exploration. "
            "Not validated for nodule malignancy or clinical staging."
        )
    }


@router.get(
    "/{scan_id}/drr",
    response_model=DRRProjectionResponse,
    summary="Synthesize Digitally Reconstructed Radiograph (DRR)",
    description="Generates a calibrated Frontal (PA) or Lateral (LL) DRR projection using Beer-Lambert ray attenuation physics."
)
async def get_ct_drr(
    scan_id: str,
    view: str = Query("frontal", description="Projection view: 'frontal' (PA) or 'lateral' (LL)"),
    sdd_mm: float = Query(1800.0, ge=500.0, le=3000.0, description="Source-to-Detector Distance in mm"),
    sod_mm: float = Query(1450.0, ge=400.0, le=2500.0, description="Source-to-Object Distance in mm"),
    overlay_silhouette: bool = Query(False, description="Whether to overlay projected 2D lung boundary silhouette"),
    add_noise: bool = Query(False, description="Simulate Poisson quantum photon noise"),
    rotation_deg: float = Query(0.0, ge=-25.0, le=25.0, description="Yaw angle in degrees around superior-inferior axis"),
    tilt_deg: float = Query(0.0, ge=-20.0, le=20.0, description="Cranial-caudal pitch tilt angle in degrees"),
    slab_thickness_pct: float = Query(100.0, ge=5.0, le=100.0, description="Integrated CT slab thickness percentage (100=full volume)"),
    slab_center_pct: float = Query(50.0, ge=5.0, le=95.0, description="Center depth along projection axis (0-100%)"),
    virtual_pathology: Optional[str] = Query(None, description="Optional research simulator preset: focal_consolidation, pleural_effusion, pneumothorax_apex"),
) -> DRRProjectionResponse:
    """Synthesizes a 2D radiograph directly from 3D CT volume attenuation line integrals."""
    volume = ct_service.get_volume(scan_id)
    return await run_in_threadpool(
        drr_service.generate_drr,
        volume=volume,
        view=view,
        sdd_mm=sdd_mm,
        sod_mm=sod_mm,
        overlay_silhouette=overlay_silhouette,
        add_noise=add_noise,
        rotation_deg=rotation_deg,
        tilt_deg=tilt_deg,
        slab_thickness_pct=slab_thickness_pct,
        slab_center_pct=slab_center_pct,
        virtual_pathology=virtual_pathology,
    )


@router.get(
    "/{scan_id}/hu-profile",
    response_model=CTHUProfileResponse,
    summary="Get Six-Zone Lung HU Density Profile",
)
async def get_ct_hu_profile(
    scan_id: str,
    virtual_pathology: Optional[str] = Query(None, description="Optional simulation preset to inspect expected HU shift"),
) -> CTHUProfileResponse:
    """Computes Upper/Middle/Lower Left & Right lung parenchymal HU density metrics."""
    return await run_in_threadpool(ct_service.get_hu_profile, scan_id=scan_id, virtual_pathology=virtual_pathology)


@router.post(
    "/{scan_id}/drr/screen",
    response_model=CTDRRScreenResponse,
    summary="Screen Synthesized CT-DRR with Multi-Model Ensemble & 3D Grad-CAM Bridge",
)
async def screen_ct_drr(
    scan_id: str,
    payload: CTDRRScreenRequest,
) -> CTDRRScreenResponse:
    """Projects the 3D CT scan into a 2D radiograph, runs multi-model AI inference + Grad-CAM, and returns 3D-mappable heatmaps + regional HU stats."""
    return await run_in_threadpool(
        ct_service.screen_drr_with_ai,
        scan_id=scan_id,
        sdd_mm=payload.sdd_mm,
        sod_mm=payload.sod_mm,
        rotation_deg=payload.rotation_deg,
        tilt_deg=payload.tilt_deg,
        slab_thickness_pct=payload.slab_thickness_pct,
        slab_center_pct=payload.slab_center_pct,
        add_noise=payload.add_noise,
        virtual_pathology=payload.virtual_pathology,
        operating_point=payload.operating_point,
        cam_target_disease=payload.cam_target_disease,
    )


@router.post(
    "/{scan_id}/training-sample",
    response_model=CTTrainingSampleResponse,
    summary="Generate Paired 2D/3D ML Training Sample Bundle from CT",
)
async def generate_ct_training_sample(
    scan_id: str,
    payload: CTTrainingSampleRequest,
) -> CTTrainingSampleResponse:
    """Exports rotated paired PA/LL DRRs, segmentation masks, projected LUNA16/lesion targets, and 3D volumetry/HU labels."""
    volume = ct_service.get_volume(scan_id)
    return await run_in_threadpool(
        drr_service.generate_training_bundle,
        volume=volume,
        rotation_deg=payload.rotation_deg,
        tilt_deg=payload.tilt_deg,
        add_noise=payload.add_noise,
        virtual_pathology=payload.virtual_pathology,
    )


@router.get(
    "/{scan_id}/interactive-viewer",
    response_class=HTMLResponse,
    summary="Get Synchronized Interactive 3D Workstation HTML"
)
async def get_interactive_viewer(scan_id: str):
    """Serves the rich interactive 3D thoracic workstation with synchronized MPR cut planes and nodule explorer."""
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    candidate_paths = [
        project_root / "Viewer Result" / "lungvision_3d_lungs_interactive.html",
        project_root / "Viewer Result" / "lungvision_3d_lungs.html",
        Path("Viewer Result/lungvision_3d_lungs_interactive.html").resolve(),
    ]

    for p in candidate_paths:
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())

    return HTMLResponse(
        content=(
            "<div style='font-family:sans-serif;padding:3rem;text-align:center;color:#475569;'>"
            "<h2>Interactive 3D Viewer Asset Not Found</h2>"
            "<p>Run <code>python scripts/3d_reconstruction/visualize_3d_lungs.py</code> to regenerate.</p>"
            "</div>"
        ),
        status_code=404
    )

