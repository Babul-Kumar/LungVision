"""
LungVision AI — Statistical Shape Model 3D Reconstruction Schemas
Schema: backend/app/schemas/reconstruction.py
Version: 5.0.0
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from backend.app.schemas.common import StandardResponse


class ReconstructionState(str, Enum):
    """Authoritative state model for 3D thoracic reconstruction workflows (Phase 8.3)."""
    REFERENCE_CT = "REFERENCE_CT"
    ANATOMICAL_BASELINE = "ANATOMICAL_BASELINE"
    PATIENT_SPECIFIC = "PATIENT_SPECIFIC"
    LEGACY_SSM = "LEGACY_SSM"
    RECONSTRUCTION_PENDING = "RECONSTRUCTION_PENDING"
    RECONSTRUCTION_FAILED = "RECONSTRUCTION_FAILED"


class ReconstructionProvenance(BaseModel):
    """Rigorous scientific geometry provenance tracking contract (Phase 8.3)."""
    reconstruction_mode: ReconstructionState = Field(..., description="Active reconstruction state")
    geometry_source: str = Field(..., description="Origin of 3D geometry")
    template_identifier: str = Field(default="lungvision_canonical_ct_v1", description="Identifier of base template")
    template_version: str = Field(default="1.0.0", description="Version of template mesh")
    template_hash_sha256: str = Field(default="704e2dad249c71a7377ccbf8cb71b3d4b7fddddda85ab1f3ba2a4fb2aaf9d28a", description="SHA-256 of combined canonical mesh")
    reconstruction_method: str = Field(..., description="Method used to produce mesh")
    patient_id: Optional[str] = Field(default=None, description="Anonymized patient identifier")
    shape_coefficients: List[float] = Field(default_factory=list, description="Deformation mode coefficients applied to template")
    optimization_status: str = Field(default="CONVERGED", description="Optimizer status")
    mesh_topology_status: str = Field(default="VERIFIED", description="Topological status from MeshTopologyAudit")
    volume_calculation_method: str = Field(default="DISCRETE_GAUSS_DIVERGENCE_SURFACE_INTEGRATION", description="Method used for volumetry")
    uncertainty_metadata: Dict[str, Any] = Field(default_factory=dict, description="Uncertainty bounds and confidence metrics")
    timestamp_utc: str = Field(..., description="ISO 8601 UTC timestamp of synthesis")


class ModeDescriptor(BaseModel):
    mode_index: int
    explained_variance_pct: float
    standard_deviation_mm: float
    description: str


class LandmarkDescriptor(BaseModel):
    landmark_index: int
    name: str
    vertex_index: int


class SSMModelInfoResponse(StandardResponse):
    """Metadata specifications describing the calibrated SSM Point Distribution Model."""
    loaded: bool
    architecture: str
    num_vertices: int
    num_faces: int
    num_modes: int
    total_explained_variance_pct: float
    modes: List[ModeDescriptor]
    landmarks: List[LandmarkDescriptor]
    reference_volume_ml: float


class SSMReconstructionRequest(BaseModel):
    """Parameters for biplanar radiographic surface reconstruction."""
    frontal_aspect_ratio: float = Field(default=1.0, ge=0.5, le=2.5, description="Height-to-width aspect ratio of frontal radiograph")
    lateral_aspect_ratio: Optional[float] = Field(default=None, ge=0.5, le=2.5, description="Height-to-width aspect ratio of lateral radiograph")
    estimated_inspiratory_effort: float = Field(default=0.0, ge=-2.5, le=2.5, description="Normalized inspiratory effort [-2.5 to +2.5]")
    silhouette_scale: float = Field(default=1.0, ge=0.5, le=2.0, description="Global anatomical scale adjustment factor")
    n_iterations: int = Field(default=40, ge=5, le=100, description="Maximum L-BFGS-B optimization iterations")
    target_landmarks_2d: Optional[Dict[str, List[float]]] = Field(default=None, description="Optional 2D radiographic landmark constraints")
    include_mesh_geometry: bool = Field(default=False, description="Whether to include full vertex and face coordinate arrays")


class ExportOBJRequest(BaseModel):
    """Parameters for exporting a reconstructed 3D OBJ mesh."""
    shape_coefficients: List[float] = Field(default_factory=list, description="SSM PCA deformation coefficients")


class ReconstructionMetrics(BaseModel):
    estimated_dice_score: float
    estimated_assd_mm: float
    mean_vertex_uncertainty_mm: float
    max_vertex_uncertainty_mm: float
    confidence_margin_pct: float = 95.0
    landmark_residual_mm: Optional[float] = None


class OrganVolumetry(BaseModel):
    total_lung_volume_ml: float
    left_lung_ml: float
    right_lung_ml: float
    symmetry_ratio: float
    cardiac_volume_ml: Optional[float] = None
    cardiothoracic_ratio: Optional[float] = None
    cardiac_notch_depth_mm: Optional[float] = None


class CardiacMeshDescriptor(BaseModel):
    vertex_count: int
    face_count: int
    volume_ml: float
    cardiothoracic_ratio: float
    vertices: Optional[List[List[float]]] = None
    faces: Optional[List[List[int]]] = None


class MeshTopologyAudit(BaseModel):
    """Rigorous mathematical and topological audit descriptor for 3D surfaces."""
    status: str = Field(..., description="'VERIFIED', 'NOT_WATERTIGHT', 'INVALID_MESH', 'NOT_CHECKED', 'VERIFICATION_FAILED'")
    is_watertight: bool = Field(..., description="Whether surface forms a closed 2-manifold with zero boundary edges")
    is_manifold: bool = Field(..., description="Whether every edge is shared by exactly 2 faces and vertex neighborhoods are homeomorphic to discs")
    is_winding_consistent: bool = Field(..., description="Whether triangle vertex normals point consistently outwards")
    boundary_edge_count: int = Field(default=0, description="Count of open boundary edges (must be 0 for watertight)")
    non_manifold_edge_count: int = Field(default=0, description="Count of edges incident to > 2 triangles")
    degenerate_face_count: int = Field(default=0, description="Count of zero-area or duplicate-vertex triangles")
    duplicate_face_count: int = Field(default=0, description="Count of identical triangle face definitions")
    connected_component_count: int = Field(default=1, description="Number of disconnected mesh subcomponents")
    euler_number: int = Field(default=2, description="Euler characteristic V - E + F (2 for sphere/single closed component)")
    has_finite_coordinates: bool = Field(default=True, description="Whether all vertex coordinates are non-NaN and finite")
    details: Optional[str] = Field(default=None, description="Diagnostic notes or failure explanation")


class MeshDescriptor(BaseModel):
    vertex_count: int
    face_count: int
    landmarks: Dict[str, List[float]] = {}
    vertices: Optional[List[List[float]]] = None
    faces: Optional[List[List[int]]] = None
    uncertainties_mm: Optional[List[float]] = None
    topology_audit: Optional[MeshTopologyAudit] = None


class SSMReconstructionResponse(StandardResponse):
    """Patient-specific 3D lung surface reconstruction result."""
    status: str
    optimization_latency_ms: float
    iterations_computed: int
    optimal_coefficients: List[float]
    metrics: ReconstructionMetrics
    volumetry: OrganVolumetry
    surface_mesh: MeshDescriptor
    cardiac_mesh: Optional[CardiacMeshDescriptor] = None
    provenance: Optional[ReconstructionProvenance] = None


class SSMDeformRequest(BaseModel):
    """Parameters for interactive SSM shape deformation and structure filtering."""
    shape_coefficients: List[float] = Field(default_factory=list, description="PCA mode coefficients")
    structure: str = Field(default="bilateral", description="'bilateral', 'left_lung', or 'right_lung'")


class SSMDeformMetrics(BaseModel):
    assd_mm: float
    hd95_mm: float
    volume_error_pct: float
    surface_dice: float
    mahalanobis_distance: float
    total_modes_used: int
    explained_variance_pct: float


class SSMDeformResponse(StandardResponse):
    """Results of interactive SSM shape deformation."""
    num_vertices: int
    num_faces: int
    structure: str
    coefficients: List[float]
    volumetry: OrganVolumetry
    metrics: SSMDeformMetrics
    landmarks: Dict[str, List[float]]
    vertices: List[List[float]]
    faces: List[List[int]]


# Phase 5 Dual-View Specific Schemas

class ComparisonMetrics(BaseModel):
    """Quantitative surface metrics comparing estimated 3D shape against ground truth reference CT."""
    surface_dice: float = Field(..., description="Surface Dice overlap (2mm tolerance)")
    assd_mm: float = Field(..., description="Average Symmetric Surface Distance in millimeters")
    hd95_mm: float = Field(..., description="95th percentile Hausdorff Distance in millimeters")
    volume_error_pct: float = Field(..., description="Relative volume error percentage")
    mean_landmark_error_mm: Optional[float] = Field(default=None, description="Euclidean landmark error across 16 points")
    left_lung_dice: Optional[float] = Field(default=None, description="Left lung surface Dice overlap")
    right_lung_dice: Optional[float] = Field(default=None, description="Right lung surface Dice overlap")
    reference_volume_ml: Optional[float] = Field(default=None, description="Ground truth CT lung volume in mL")
    predicted_volume_ml: Optional[float] = Field(default=None, description="Predicted 3D mesh volume in mL")
    vertex_errors: Optional[List[float]] = Field(default=None, description="Per-vertex Euclidean error distances in mm for heatmap visualization")


class DualViewReconstructionRequest(BaseModel):
    """Request payload for patient-specific dual-view 3D shape reconstruction."""
    patient_id: Optional[str] = Field(default=None, description="Patient identifier for pair verification")
    frontal_image_base64: Optional[str] = Field(default=None, description="Base64-encoded Frontal PA/AP radiograph")
    lateral_image_base64: Optional[str] = Field(default=None, description="Base64-encoded Lateral LL radiograph")
    fusion_model: str = Field(default="dual_view_heteroscedastic", description="'dual_view_heteroscedastic', 'dual_view_attention', 'dual_view_concat', 'frontal_only', 'lateral_only'")
    allow_single_view: bool = Field(default=False, description="Whether to permit single-view fallback when lateral is missing")
    include_mesh_geometry: bool = Field(default=True, description="Whether to include vertex coordinate arrays")
    compare_with_reference_ct: bool = Field(default=True, description="Whether to compute ground-truth CT comparison if available")


class DualViewReconstructionResponse(StandardResponse):
    """Response payload for patient-specific dual-view 3D shape reconstruction."""
    status: str
    patient_id: str
    pairing_status: str
    fusion_model_used: str
    latency_ms: float
    predicted_coefficients: List[float]
    volumetry: OrganVolumetry
    surface_mesh: MeshDescriptor
    left_lung_mesh: Optional[MeshDescriptor] = None
    right_lung_mesh: Optional[MeshDescriptor] = None
    reference_ct_mesh: Optional[MeshDescriptor] = None
    comparison_metrics: Optional[ComparisonMetrics] = None
    uncertainty: Dict[str, float]
    mesh_verification_status: str = Field(default="VERIFIED", description="Overall topological verification status across reconstructed meshes")
    provenance: Optional[ReconstructionProvenance] = None
    disclaimer: str
