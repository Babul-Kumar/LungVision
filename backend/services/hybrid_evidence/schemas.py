"""Structured schemas for ML evidence, secondary AI evidence, and hybrid comparison."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

HYBRID_POLICY_VERSION = "hybrid_rules_v1"

HybridComparisonOutcome = Literal[
    "AGREEMENT",
    "AGREEMENT_NEGATIVE",
    "DISAGREEMENT_ML_POSITIVE",
    "DISAGREEMENT_AI_POSITIVE",
    "ML_POSITIVE_AI_UNCERTAIN",
    "ML_NEGATIVE_AI_UNCERTAIN",
    "SECONDARY_AI_UNAVAILABLE_FOR_FINDING",
    "ML_EVIDENCE_INCOMPLETE",
    "BOTH_UNAVAILABLE",
    "UNMAPPED_FINDING",
]

BranchExecutionStatus = Literal[
    "ML_COMPLETE_AI_COMPLETE",
    "ML_COMPLETE_AI_FAILED",
    "ML_FAILED_AI_COMPLETE",
    "BOTH_FAILED",
]

ComparisonCompletionStatus = Literal[
    "COMPARISON_COMPLETE",
    "COMPARISON_INCOMPLETE",
]

HybridReviewStatus = Literal[
    "REVIEW_PENDING",
    "REVIEW_COMPLETED",
]


class CanonicalFindingTaxonomyEntry(BaseModel):
    """Canonical finding metadata joining ML capabilities and secondary AI support provenance."""

    finding_id: str
    display_name: str
    ml_support_status: Literal["SUPPORTED", "UNSUPPORTED_EXTERNAL_ONLY"]
    secondary_ai_support_status: Literal[
        "SUPPORTED",
        "UNAVAILABLE_DISABLED",
        "UNAVAILABLE_FAILED",
        "UNREPORTED_BY_PROVIDER",
    ]
    mapping_provenance: str
    evidence_availability: Literal[
        "BOTH_AVAILABLE",
        "ML_ONLY",
        "SECONDARY_AI_ONLY",
        "NONE_AVAILABLE",
    ]
    uncertainty_status: str = "RECORDED"


class MLEvidenceRecord(BaseModel):
    """Preserves unmodified ML model probabilities, thresholds, hashes, and eligibility per finding."""

    finding: str
    display_name: str
    status: Literal["POSITIVE", "NEGATIVE", "INCOMPLETE"]
    eligible_models: List[str] = Field(default_factory=list)
    positive_models: List[str] = Field(default_factory=list)
    negative_models: List[str] = Field(default_factory=list)
    excluded_models: Dict[str, str] = Field(default_factory=dict)
    raw_probabilities: Dict[str, float] = Field(default_factory=dict)
    applied_thresholds: Dict[str, float] = Field(default_factory=dict)
    threshold_profile_ids: Dict[str, str] = Field(default_factory=dict)
    threshold_policy_version: str = "threshold_profiles_v1"
    checkpoint_hashes: Dict[str, str] = Field(default_factory=dict)
    calibration_status: Dict[str, str] = Field(default_factory=dict)
    source_validation_status: Dict[str, str] = Field(default_factory=dict)


class SecondaryAIEvidenceRecord(BaseModel):
    """Preserves qualitative secondary AI evidence without inventing numeric percentages."""

    finding: str
    display_name: str
    status: Literal[
        "SUPPORTS",
        "DOES_NOT_SUPPORT",
        "UNCERTAIN",
        "NOT_MENTIONED",
        "UNABLE_TO_ASSESS",
        "UNAVAILABLE",
    ]
    provider_id: str
    provider_type: Literal["APPROVED_CLINICAL_SAMD", "SIMULATED_MOCK", "DISABLED"]
    model_version: str
    assessment_id: Optional[str] = None
    uncertainty: str = "UNAVAILABLE"
    is_simulated: bool = False
    provenance: Dict[str, Any] = Field(default_factory=dict)


class HybridComparisonItem(BaseModel):
    """Side-by-side non-diagnostic hybrid evidence comparison for a supported finding."""

    examination_id: str
    finding: str
    display_name: str
    taxonomy: CanonicalFindingTaxonomyEntry
    ml_evidence: MLEvidenceRecord
    secondary_ai_evidence: SecondaryAIEvidenceRecord
    comparison: HybridComparisonOutcome
    clinical_status: Literal["NOT_CONFIRMED"] = "NOT_CONFIRMED"
    review_status: Literal["PENDING", "COMPLETED"] = "PENDING"
    interpretation_summary: str
    policy_version: str = HYBRID_POLICY_VERSION


class SecondaryExternalObservation(BaseModel):
    """Secondary AI observation outside the 6-disease verified ML taxonomy."""

    examination_id: str
    finding_id: str
    display_name: str
    raw_label: str
    status: str
    provider_id: str
    provider_type: Literal["APPROVED_CLINICAL_SAMD", "SIMULATED_MOCK", "DISABLED"]
    model_version: str
    assessment_id: Optional[str] = None
    uncertainty: str
    is_simulated: bool = False
    anatomical_location: Optional[str] = None
    comparison: Literal["UNMAPPED_FINDING"] = "UNMAPPED_FINDING"
    clinical_status: Literal["NOT_CONFIRMED"] = "NOT_CONFIRMED"
    note: str
    provenance: Dict[str, Any] = Field(default_factory=dict)


class HybridEvidenceSynthesis(BaseModel):
    """Complete examination-level Hybrid Evidence & Verification output."""

    examination_id: str
    policy_version: str = HYBRID_POLICY_VERSION
    execution_status: BranchExecutionStatus
    comparison_status: ComparisonCompletionStatus
    review_status: HybridReviewStatus = "REVIEW_PENDING"
    clinical_status: Literal["NOT_CONFIRMED"] = "NOT_CONFIRMED"
    provider_status: Dict[str, Any] = Field(default_factory=dict)
    overall_screening_status: Literal["abnormal", "no_abnormal_pattern", "inconclusive"]
    overall_screening_headline: str
    overall_screening_basis: str
    ml_binary_screening: Dict[str, Any] = Field(default_factory=dict)
    comparisons: Dict[str, HybridComparisonItem] = Field(default_factory=dict)
    external_observations: List[SecondaryExternalObservation] = Field(default_factory=list)
    capability_audit: Dict[str, Any] = Field(default_factory=dict)
    non_negotiable_invariants_enforced: List[str] = Field(default_factory=list)
