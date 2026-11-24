from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from backend.app.schemas.common import StandardResponse


class DiseasePrediction(BaseModel):
    """Prediction values and calibration flags for an individual pathology."""
    probability: float = Field(..., ge=0.0, le=1.0, description="Sigmoid probability score")
    threshold: float = Field(..., description="Calibrated NIH validation threshold")
    experimental_flag: bool = Field(..., description="True if probability >= threshold and source is validated")
    classification_status: Optional[str] = Field(None, description="Classification status: 'POSITIVE', 'NEGATIVE', or 'UNVALIDATED_THRESHOLD_REFERENCE'")
    is_above_threshold: Optional[bool] = Field(None, description="Mathematical inequality flag (probability >= threshold)")
    confidence_level: Optional[str] = Field(None, description="Qualitative decision margin tier ('HIGH', 'MODERATE', 'LOW', 'BORDERLINE') - legacy alias")
    margin: Optional[float] = Field(None, description="Absolute distance from calibrated decision boundary |p - tau| - legacy alias")
    decision_margin: Optional[float] = Field(None, description="Absolute geometric distance from decision boundary |p - tau|")
    threshold_separation: Optional[float] = Field(None, description="Absolute separation from decision threshold |p - tau|")
    decision_margin_level: Optional[str] = Field(None, description="Decision margin tier ('HIGH', 'MODERATE', 'LOW', 'BORDERLINE')")
    clinical_note: Optional[str] = Field(None, description="Operational decision-support recommendation")


class ModelInfo(BaseModel):
    """Metadata describing the neural network executing inference."""
    id: str
    architecture: str
    task: str
    training_dataset: str
    checkpoint_epoch: int
    input_dimensions: List[int] = Field(default=[224, 224, 3])
    checkpoint_filename: Optional[str] = Field(None, description="Exact filename of loaded PyTorch checkpoint")
    checkpoint_sha256: Optional[str] = Field(None, description="Cryptographic SHA-256 digest of loaded weights")


class PredictionSummary(BaseModel):
    """Aggregate findings from multi-label screening."""
    flagged_conditions_count: int
    highest_probability_disease: str
    highest_probability_value: float


class XRayMultiLabelResponse(StandardResponse):
    """Full response schema for 6-disease DenseNet121 inference with Phase 9.7.2 governance transparency."""
    # Phase 9.7.2 Section 5 Transparency Contract
    request_id: Optional[str] = Field(None, description="Unique inference execution UUID")
    model_id: Optional[str] = Field(None, description="Actual executing model identifier")
    checkpoint_hash: Optional[str] = Field(None, description="Cryptographic SHA-256 digest of loaded weights")
    operating_point_id: Optional[str] = Field(None, description="Active decision threshold operating point profile")
    preprocessing_id: Optional[str] = Field(None, description="Exact preprocessing pipeline identifier")
    calibration_id: Optional[str] = Field(None, description="Calibration methodology identifier")
    class_names: Optional[List[str]] = Field(None, description="Ordered class labels emitted by the model")
    raw_logits: Optional[Dict[str, float]] = Field(None, description="Pre-sigmoid logit activations per disease")
    raw_probabilities: Optional[Dict[str, float]] = Field(None, description="Independent sigmoid probabilities per disease")
    calibrated_probabilities: Optional[Dict[str, float]] = Field(
        None,
        description=(
            "Per-class temperature-scaled probabilities (Phase 9.6 calibration transfer parameters "
            "fitted on NIH validation cohort). Distinct from raw_probabilities; preserves ranking "
            "invariance while mitigating empirical overconfidence."
        )
    )
    thresholds: Optional[Dict[str, float]] = Field(None, description="Applied decision cutoffs per disease")
    predicted_labels: Optional[Dict[str, bool]] = Field(None, description="Binary classification flags (p >= threshold)")

    # Core response payload
    model: ModelInfo
    predictions: Dict[str, DiseasePrediction]
    summary: PredictionSummary
    inference_time_ms: float
    telemetry: Optional[Dict[str, Any]] = Field(None, description="Detailed sub-stage microsecond inference latency and execution provenance")
    uncertainty: Optional[Dict[str, Any]] = Field(None, description="Decision-boundary uncertainty quantification and abstention")
    quality_report: Optional[Dict[str, Any]] = Field(None, description="Pre-inference image quality and plausibility screening")
    gradcam: Optional[Dict[str, Any]] = Field(None, description="High-resolution visual explainability heatmap overlay")
    provenance: Optional[Dict[str, Any]] = Field(None, description="Immutable model provenance and audit configuration")

    # Centralized Threshold Management Metadata
    threshold_profile_id: Optional[str] = Field(None, description="Active threshold profile identifier")
    dataset_validation_context: Optional[str] = Field(None, description="Dataset cohort where thresholds were validated")
    target_specificity: Optional[str] = Field(None, description="Target specificity / optimization criterion")
    validation_status: Optional[str] = Field(None, description="Validation status of the threshold profile")
    is_source_validated: Optional[bool] = Field(None, description="Whether the image source matches the validation cohort")
    threshold_notice: Optional[str] = Field(None, description="Notice regarding threshold validation for this image source")


class ModelComparisonBundle(BaseModel):
    """Encapsulates a single model's complete predictions for side-by-side comparison."""
    model_id: str
    display_name: str
    architecture: str
    checkpoint_sha256: str
    parameters: int
    validation_macro_auroc: float
    training_dataset: str
    threshold_profile_id: str
    dataset_validation_context: str
    target_specificity: str
    validation_status: str
    is_source_validated: bool
    threshold_notice: str
    predictions: Dict[str, DiseasePrediction]
    probabilities: Optional[Dict[str, float]] = None
    thresholds: Optional[Dict[str, float]] = None
    summary: PredictionSummary
    inference_time_ms: float


class XRayComparisonResponse(StandardResponse):
    """Response schema for side-by-side comparison between Phase 7 and Phase 10A (never averaged)."""
    comparison_mode: str = "independent_dual_inference"
    image_source: str = "unknown"
    is_source_validated: bool = False
    phase7_baseline: ModelComparisonBundle
    phase10a_comparison: ModelComparisonBundle
    primary_baseline_model: Optional[ModelComparisonBundle] = None
    fine_tuned_candidate_model: Optional[ModelComparisonBundle] = None
    delta_probabilities: Dict[str, float] = Field(
        ...,
        description="Probability difference (Phase 10A - Phase 7) per disease. Positive indicates higher activation in Phase 10A."
    )
    comparison_summary: str
    disclaimer: str
    inference_time_ms: float


class BinaryPrediction(BaseModel):
    """Prediction detail for binary Normal/Abnormal screening."""
    abnormal_probability: float = Field(..., ge=0.0, le=1.0)
    calibrated_threshold: float
    classification: str = Field(..., description="'Normal' or 'Abnormal'")
    experimental_flag: bool


class XRayBinaryResponse(StandardResponse):
    """Full response schema for binary ResNet18 inference."""
    model: ModelInfo
    prediction: BinaryPrediction
    inference_time_ms: float


class OrchestratedModelResult(BaseModel):
    """Results from an individual neural network within an orchestrated multi-model inference pass."""
    model_id: str
    display_name: str
    architecture: str
    parameters: int
    checkpoint_sha256: Optional[str] = None
    status: str = Field(..., description="'SUCCESS' or 'FAILED'")
    latency_ms: float
    model_type: str = Field(default="MULTILABEL_DISEASE_CLASSIFIER", description="'MULTILABEL_DISEASE_CLASSIFIER' or 'BINARY_NORMAL_ABNORMAL_CLASSIFIER'")
    is_consensus_eligible: bool = Field(default=True, description="True if eligible for disease-level consensus denominator")
    supported_diseases: List[str] = Field(default_factory=list, description="List of pathologies genuinely evaluated by this model")
    operating_point_id: Optional[str] = None
    threshold_profile_id: Optional[str] = None
    dataset_validation_context: Optional[str] = None
    validation_status: Optional[str] = None
    is_source_validated: Optional[bool] = None
    threshold_notice: Optional[str] = None
    calibration_id: Optional[str] = None
    calibration_status: Optional[str] = None
    calibrated_probabilities: Optional[Dict[str, float]] = None
    validation_metrics: Optional[Dict[str, Any]] = None
    model_limitations: Optional[str] = None
    predictions: Dict[str, DiseasePrediction] = Field(default_factory=dict)
    raw_probabilities: Dict[str, float] = Field(default_factory=dict)
    thresholds: Dict[str, float] = Field(default_factory=dict)
    binary_classification: Optional[str] = None
    binary_probability: Optional[float] = None
    error: Optional[str] = None
    gradcam: Optional[Dict[str, Any]] = None


class EvaluatedFindingItem(BaseModel):
    """Positive evaluated pathology item for the clinical screening findings section."""
    disease: str
    decision: str = Field(default="positive", description="Threshold classification decision")
    finding_tier: str = Field(..., description="'multi_model_agreement' or 'single_model_flag'")
    status_label: str = Field(..., description="UI status tag ('AI Finding' or 'Model-positive')")
    positive_votes: int
    eligible_successful_models: int
    agreement_ratio: float = Field(..., ge=0.0, le=1.0)
    agreement_text: str
    explanation_key: str
    contributing_models: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class BinaryScreeningSummary(BaseModel):
    """Summary of independent binary Normal/Abnormal screening classifiers."""
    models_executed: int = 0
    models_succeeded: int = 0
    models_failed: int = 0
    abnormal_votes: int = 0
    normal_votes: int = 0
    has_abnormal_signal: bool = False
    model_decisions: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class DiseaseConsensusItem(BaseModel):
    """Multi-model consensus evaluation for a specific thoracic disease."""
    disease: str
    eligible_models_count: int
    positive_models_count: int
    agreement_score: float = Field(..., ge=0.0, le=1.0)
    mean_probability: float = Field(..., ge=0.0, le=1.0)
    consensus_status: str = Field(
        ...,
        description="'PRIMARY_CONSENSUS', 'ADDITIONAL_FINDINGS', 'DISAGREEMENT', or 'CONCURRENCE_NEGATIVE'"
    )
    contributing_models: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    clinical_significance: str = Field(..., description="'HIGH', 'MODERATE', 'LOW', or 'NONE'")
    narrative_summary: str


class StudyConsensusSummary(BaseModel):
    """High-level summary of multi-model consensus and overall screening state across evaluated pathologies."""
    screening_status: str = Field(
        default="inconclusive",
        description="'abnormal', 'no_abnormal_pattern', or 'inconclusive'"
    )
    screening_headline: str = "Screening result inconclusive"
    screening_supporting_text: str = (
        "The available model outputs were insufficient to produce a reliable screening summary."
    )
    screening_decision_source: str = "insufficient_model_outputs"
    screening_decision_basis: str = ""
    findings_notice: Optional[str] = None
    binary_abnormal_without_disease_match: bool = False
    binary_screening_summary: Optional[BinaryScreeningSummary] = None
    primary_consensus_findings: List[str]
    additional_findings: List[str]
    disagreements: List[str]
    concurrence_negatives: List[str]
    normal_study_probability: Optional[float] = Field(
        default=None,
        description="Deprecated arbitrary heuristic omitted from active screening determinations"
    )
    overall_clinical_status: str
    patient_friendly_summary: str
    doctor_technical_summary: str


class XRayOrchestrationResponse(StandardResponse):
    """Complete response payload for multi-model orchestrator inference."""
    request_id: str
    total_latency_ms: float
    models_executed: int
    models_succeeded: int
    models_failed: int
    screening_status: str = Field(
        default="inconclusive",
        description="'abnormal', 'no_abnormal_pattern', or 'inconclusive'"
    )
    screening_headline: str = "Screening result inconclusive"
    screening_supporting_text: str = (
        "The available model outputs were insufficient to produce a reliable screening summary."
    )
    screening_decision_source: str = "insufficient_model_outputs"
    screening_decision_basis: str = ""
    findings_notice: Optional[str] = None
    binary_abnormal_without_disease_match: bool = False
    evaluated_findings: List[EvaluatedFindingItem] = Field(default_factory=list)
    binary_screening_summary: Optional[BinaryScreeningSummary] = None
    model_results: Dict[str, OrchestratedModelResult]
    consensus_matrix: Dict[str, DiseaseConsensusItem]
    evaluated_diseases: List[str] = Field(default_factory=list, description="Ordered list of pathologies genuinely evaluated by active eligible models")
    excluded_capabilities: List[Dict[str, str]] = Field(default_factory=list, description="Pathologies excluded from screening due to absence of verified model heads")
    model_summary: Optional[Dict[str, Any]] = Field(None, description="Summary counts of executed, succeeded, and eligible models")
    explanation_catalog: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="Centralized medically reviewed explanations keyed by canonical disease name"
    )
    provenance: Dict[str, Any] = Field(
        default_factory=dict,
        description="Examination, threshold, calibration, and decision-policy provenance"
    )
    source_image_preview_base64: Optional[str] = Field(
        default=None,
        description="Lightweight preview of the analyzed image for side-by-side Grad-CAM and report consistency"
    )
    image_provenance: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Traceable input image SHA-256, dimensions, orientation, and preprocessing metadata"
    )
    hybrid_evidence: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Hybrid Evidence & Verification synthesis combining ML pipeline with secondary clinical AI policy status"
    )
    summary: StudyConsensusSummary
    image_quality: Optional[Dict[str, Any]] = None
    disclaimer: str = (
        "This AI system is an experimental research prototype. Its outputs are not a medical diagnosis "
        "and must not be used independently for clinical decisions."
    )


