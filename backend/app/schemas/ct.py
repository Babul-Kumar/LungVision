from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from backend.app.schemas.common import StandardResponse


class CTUploadResponse(StandardResponse):
    """Returned upon successful CT volume registration."""
    scan_id: str
    filename: str
    size_bytes: int
    status: str = "ready"
    message: str = "CT volume uploaded and registered for exploratory visualization"


class WindowPreset(BaseModel):
    center: float
    width: float


class CTDimensions(BaseModel):
    x: int
    y: int
    z: int


class CTMetadataResponse(StandardResponse):
    """Metadata describing volumetric properties of a registered CT scan."""
    scan_id: str
    filename: str
    dimensions: CTDimensions
    spacing_mm: List[float]
    origin_mm: List[float]
    direction_matrix: List[List[float]]
    supported_views: List[str] = ["axial", "coronal", "sagittal"]
    window_presets: Dict[str, WindowPreset] = {
        "lung": WindowPreset(center=-600, width=1500),
        "mediastinum": WindowPreset(center=50, width=350),
        "bone": WindowPreset(center=400, width=1800),
        "abdomen": WindowPreset(center=40, width=400)
    }
    anatomical_structures: List[str] = ["lungs", "left_lung", "right_lung", "heart", "airways"]
    labels_present: List[int] = []
    annotation_count: int = 0
    geometry_validation: Dict[str, Any] = {}


class CTSliceResponse(StandardResponse):
    """Slice extraction response for orthogonal plane viewing."""
    scan_id: str
    view: str
    slice_index: int
    total_slices: int
    physical_coordinate_mm: Optional[float] = None
    dimensions_2d: List[int]
    image_base64: str
    window_center: float
    window_width: float
    aspect_ratio: float
    nodules_on_slice: List[Dict[str, Any]] = []


class CTMeshResponse(StandardResponse):
    """Descriptor for extracted 3D surface mesh."""
    scan_id: str
    structure: str
    format: str = "obj"
    vertex_count: int
    face_count: int
    mesh_url: str


class CTAnnotationItem(BaseModel):
    nodule_id: str
    seriesuid: str
    coordX_mm: float
    coordY_mm: float
    coordZ_mm: float
    continuous_x: float
    continuous_y: float
    continuous_z: float
    voxel_x: int
    voxel_y: int
    voxel_z: int
    diameter_mm: float
    inside_volume: bool
    center_label: Optional[int] = None


class CTAnnotationsResponse(StandardResponse):
    """List of LUNA16 mapped nodule annotations for a CT scan."""
    scan_id: str
    total_annotations: int
    inside_volume_count: int
    annotations: List[CTAnnotationItem]


class CTMeshQualityResponse(StandardResponse):
    """Topological and volumetric mesh quality audit metrics via Trimesh."""
    scan_id: str
    structure: str
    watertight: bool
    winding_consistent: bool
    is_winding_consistent: Optional[bool] = None
    euler_number: int
    connected_components: int
    degenerate_faces: int
    degenerate_face_count: Optional[int] = None
    surface_area_mm2: float
    bounding_box_volume_mm3: float
    mesh_volume_ml: Optional[float] = None
    voxel_volume_ml: float
    volume_difference_pct: Optional[float] = None
    volume_discrepancy_percent: Optional[float] = None
    boundary_edges: Optional[int] = 0
    non_manifold_edges: Optional[int] = 0
    signed_volume_ml: Optional[float] = None
    signed_volume_positive: Optional[bool] = None
    granular_statuses: Optional[Dict[str, Dict[str, Any]]] = None


class CTMeasurementResponse(StandardResponse):
    """Full-resolution quantitative anatomical lung volume analysis."""
    scan_id: str
    has_segmentation: bool
    geometry_validation_status: str
    geometry_mismatches: List[str]
    voxel_spacing_mm: List[float]
    physical_voxel_volume_mm3: float
    voxel_volume_mm3: Optional[float] = None
    lungs: Dict[str, Any]
    airway: Dict[str, Any]
    heart: Optional[Dict[str, Any]] = None
    label_audit: List[Dict[str, Any]]


class DRRProjectionResponse(StandardResponse):
    """Calibrated Digitally Reconstructed Radiograph (DRR) projection."""
    scan_id: str
    view: str
    view_name: str
    image_base64: str
    mask_overlay_base64: Optional[str] = None
    dimensions: Dict[str, int]
    physical_fov_mm: Dict[str, float]
    geometry: Dict[str, Any]
    attenuation_stats: Dict[str, float]
    rotation_deg: float = 0.0
    tilt_deg: float = 0.0
    slab_thickness_pct: float = 100.0
    slab_center_pct: float = 50.0
    virtual_pathology: Optional[str] = None
    projected_nodules: List[Dict[str, Any]] = Field(default_factory=list)
    target_heatmap_grid: Optional[List[List[float]]] = None
    computation_latency_ms: float


class CTZoneHUStats(BaseModel):
    """Regional parenchymal Hounsfield Unit density metrics for a lung zone."""
    zone_id: str
    label: str
    lung: str
    region: str
    voxel_count: int
    mean_hu: float
    std_hu: float
    p90_hu: float
    high_attenuation_pct: float
    emphysema_pct: float


class CTHUProfileResponse(StandardResponse):
    """Six-zone regional CT Hounsfield Unit profile inside segmented lung parenchyma."""
    scan_id: str
    virtual_pathology: Optional[str] = None
    total_lung_voxels: int
    mean_lung_hu: float
    high_attenuation_pct: float
    emphysema_pct: float
    zones: List[CTZoneHUStats] = Field(default_factory=list)


class CTDRRScreenRequest(BaseModel):
    """Parameters for synthesizing a CT-derived DRR and screening it with the multi-model ensemble."""
    sdd_mm: float = Field(default=1800.0, ge=500.0, le=3000.0)
    sod_mm: float = Field(default=1450.0, ge=400.0, le=2500.0)
    rotation_deg: float = Field(default=0.0, ge=-25.0, le=25.0)
    tilt_deg: float = Field(default=0.0, ge=-20.0, le=20.0)
    slab_thickness_pct: float = Field(default=100.0, ge=5.0, le=100.0)
    slab_center_pct: float = Field(default=50.0, ge=5.0, le=95.0)
    add_noise: bool = Field(default=False)
    virtual_pathology: Optional[str] = Field(default=None)
    operating_point: Optional[str] = Field(default=None)
    cam_target_disease: Optional[str] = Field(default=None)


class CTDRRScreenResponse(StandardResponse):
    """Combined 3D CT DRR + multi-model 2D AI consensus + 3D Grad-CAM attention bridge."""
    scan_id: str
    drr: DRRProjectionResponse
    screening_status: str
    screening_headline: str
    screening_supporting_text: str
    evaluated_findings: List[Dict[str, Any]] = Field(default_factory=list)
    active_gradcam: Optional[Dict[str, Any]] = None
    model_gradcams: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    consensus_matrix: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    regional_hu: Optional[CTHUProfileResponse] = None
    total_latency_ms: float


class CTTrainingSampleRequest(BaseModel):
    """Parameters for generating paired 2D/3D ML training samples from a 3D CT volume."""
    rotation_deg: float = Field(default=0.0, ge=-25.0, le=25.0)
    tilt_deg: float = Field(default=0.0, ge=-20.0, le=20.0)
    add_noise: bool = Field(default=True)
    virtual_pathology: Optional[str] = Field(default=None)


class CTTrainingSampleResponse(StandardResponse):
    """Paired dual-view DRRs, segmentation silhouettes, spatial target heatmap, and 3D volumetry/HU labels."""
    scan_id: str
    sample_id: str
    transform: Dict[str, Any]
    frontal_drr_base64: str
    lateral_drr_base64: str
    frontal_mask_base64: Optional[str] = None
    lateral_mask_base64: Optional[str] = None
    projected_nodules: List[Dict[str, Any]] = Field(default_factory=list)
    target_heatmap_grid: List[List[float]] = Field(default_factory=list)
    volumetric_targets: Dict[str, Any] = Field(default_factory=dict)
    regional_hu_targets: List[CTZoneHUStats] = Field(default_factory=list)
    generation_latency_ms: float

