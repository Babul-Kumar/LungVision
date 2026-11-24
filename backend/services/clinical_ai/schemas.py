"""Schemas for clinical secondary AI provider requests, responses, and provenance."""

from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

SecondaryQualitativeState = Literal[
    "SUPPORTS",
    "DOES_NOT_SUPPORT",
    "UNCERTAIN",
    "NOT_MENTIONED",
    "UNABLE_TO_ASSESS",
]

ALLOWED_SECONDARY_STATES: Tuple[str, ...] = (
    "SUPPORTS",
    "DOES_NOT_SUPPORT",
    "UNCERTAIN",
    "NOT_MENTIONED",
    "UNABLE_TO_ASSESS",
)


class ExaminationContext(BaseModel):
    """Scoped, PHI-minimized examination metadata passed to a clinical AI adapter."""

    examination_id: str = Field(..., min_length=1, max_length=128)
    patient_ref_hash: Optional[str] = Field(
        None,
        description="One-way HMAC-SHA256 pseudonymous reference; never raw PHI.",
    )
    modality: str = Field(default="DX_CHEST")
    view_position: Optional[str] = Field(default="FRONTAL")
    image_sha256: str = Field(..., min_length=16, max_length=128)
    image_format: Optional[str] = None
    image_dimensions: Optional[List[int]] = None
    clinical_mode: bool = Field(
        default=True,
        description="When True, simulated providers and non-clinical LLMs are strictly blocked.",
    )
    allow_simulated: bool = Field(
        default=False,
        description="Explicit opt-in permitted only in non-clinical automated tests or sandbox previews.",
    )
    correlation_id: Optional[str] = None
    scenario_hint: Optional[str] = Field(
        default=None,
        description="Test-only mock scenario selector ignored by approved providers.",
    )


class ClinicalAIFindingObservation(BaseModel):
    """Single qualitative observation returned by a secondary clinical imaging AI service."""

    raw_label: str = Field(..., min_length=1)
    status: SecondaryQualitativeState
    uncertainty: str = Field(default="RECORDED")
    anatomical_location: Optional[str] = None
    provenance: Dict[str, Any] = Field(default_factory=dict)


class ClinicalAIProviderMetadata(BaseModel):
    """Sanitized public capability & regulatory metadata for a registered provider (no secrets)."""

    provider_id: str
    display_name: str
    provider_type: Literal["APPROVED_CLINICAL_SAMD", "SIMULATED_MOCK", "DISABLED"]
    regulatory_status: str
    intended_use: str
    is_clinical_approved: bool = False
    is_simulated: bool = False
    model_version: str = "unconfigured"
    data_residency: str = "local_workstation"
    supported_findings: List[str] = Field(default_factory=list)


class ClinicalAIAnalysisResult(BaseModel):
    """Structured outcome from secondary clinical imaging AI evaluation."""

    examination_id: str
    assessment_id: str
    provider_id: str
    provider_type: Literal["APPROVED_CLINICAL_SAMD", "SIMULATED_MOCK", "DISABLED"]
    model_version: str
    status: Literal["SUCCESS", "DISABLED", "FAILED", "TIMEOUT", "POLICY_BLOCKED"]
    is_simulated: bool = False
    findings: List[ClinicalAIFindingObservation] = Field(default_factory=list)
    evaluated_finding_labels: List[str] = Field(default_factory=list)
    uncertainty: str = Field(default="UNAVAILABLE")
    latency_ms: float = 0.0
    attempts: int = 0
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    provenance: Dict[str, Any] = Field(default_factory=dict)
