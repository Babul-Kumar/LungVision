/**
 * 2D Chest X-Ray inference schemas matching backend/app/schemas/xray.py
 */

export const EXPECTED_6_DISEASES = [
  'Cardiomegaly',
  'Edema',
  'Consolidation',
  'Pneumonia',
  'Atelectasis',
  'Pneumothorax',
] as const;

export type DiseaseName = (typeof EXPECTED_6_DISEASES)[number];

export interface ModelDescriptor {
  id: string;
  name?: string;
  architecture: string;
  task: string;
  training_dataset: string;
  checkpoint_epoch: number;
  input_dimensions?: number[];
  checkpoint_filename?: string;
  checkpoint_sha256?: string;
}

export interface DiseasePrediction {
  probability: number;
  threshold: number;
  experimental_flag: boolean;
  classification_status?: 'POSITIVE' | 'NEGATIVE' | 'UNVALIDATED_THRESHOLD_REFERENCE' | string;
  is_above_threshold?: boolean;
  confidence_level?: string;
  margin?: number;
  decision_margin?: number;
  threshold_separation?: number;
  decision_margin_level?: string;
  clinical_note?: string;
}

export interface PredictionSummary {
  flagged_conditions_count: number;
  highest_probability_disease: string;
  highest_probability_value: number;
}

export interface XRayPredictionResponse {
  success: boolean;
  request_id?: string;
  model_id?: string;
  checkpoint_hash?: string;
  operating_point_id?: string;
  operating_point?: string;
  image_source?: string;
  threshold_profile_id?: string;
  dataset_validation_context?: string;
  target_specificity?: number;
  validation_status?: string;
  is_source_validated?: boolean;
  threshold_notice?: string;
  preprocessing_id?: string;
  calibration_id?: string;
  class_names?: DiseaseName[];
  raw_logits?: Record<DiseaseName, number>;
  raw_probabilities?: Record<DiseaseName, number>;
  calibrated_probabilities?: Record<DiseaseName, number>;
  thresholds?: Record<DiseaseName, number>;
  predicted_labels?: Record<DiseaseName, boolean>;
  model: ModelDescriptor;
  predictions: Record<DiseaseName, DiseasePrediction>;
  summary: PredictionSummary;
  inference_time_ms: number;
  disclaimer: string;
  timestamp: string;
  uncertainty?: {
    mean_entropy?: number;
    epistemic_uncertainty?: number;
    confidence_interval?: [number, number];
    pass_threshold_reliability?: boolean;
  };
  quality_report?: {
    is_acceptable?: boolean;
    mean_intensity?: number;
    contrast_std?: number;
    snr_db?: number;
    warnings?: string[];
  };
  gradcam?: {
    disease?: string;
    target_idx?: number;
    model_id?: string;
    target_layer?: string;
    limitation_notice?: string;
    heatmap_grid?: number[][];
    overlay_base64?: string;
    heatmap_base64?: string;
  };
  provenance?: Record<string, any>;
  telemetry?: Record<string, any>;
}

export interface ModelComparisonBundle {
  model_id: string;
  model_name: string;
  checkpoint_sha256: string;
  operating_point: string;
  threshold_profile_id: string;
  dataset_validation_context: string;
  validation_status: string;
  is_source_validated: boolean;
  threshold_notice: string;
  predictions: Record<DiseaseName, DiseasePrediction>;
  probabilities: Record<DiseaseName, number>;
  thresholds: Record<DiseaseName, number>;
  inference_time_ms: number;
}

export interface XRayComparisonResponse {
  success: boolean;
  comparison_mode: string;
  image_source: string;
  is_source_validated: boolean;
  primary_baseline_model: ModelComparisonBundle;
  fine_tuned_candidate_model: ModelComparisonBundle;
  delta_probabilities: Record<DiseaseName, number>;
  quality_report?: Record<string, any>;
  disclaimer: string;
  timestamp: string;
}

export interface BinaryPrediction {
  abnormal_probability: number;
  calibrated_threshold: number;
  classification: 'Normal' | 'Abnormal';
  experimental_flag: boolean;
}

export interface XRayBinaryResponse {
  success: boolean;
  model: ModelDescriptor;
  prediction: BinaryPrediction;
  inference_time_ms: number;
  disclaimer: string;
  timestamp: string;
}

export const CANONICAL_14_DISEASES = [
  'Cardiomegaly',
  'Edema',
  'Consolidation',
  'Pneumonia',
  'Atelectasis',
  'Pneumothorax',
  'Infiltration',
  'Effusion',
  'Nodule',
  'Mass',
  'Emphysema',
  'Fibrosis',
  'Pleural_Thickening',
  'Hernia',
] as const;

export type Canonical14DiseaseName = (typeof CANONICAL_14_DISEASES)[number];

export type ScreeningStatus = 'abnormal' | 'no_abnormal_pattern' | 'inconclusive';

export interface OrchestratedModelResult {
  model_id: string;
  display_name: string;
  architecture: string;
  parameters: number;
  checkpoint_sha256?: string;
  status: 'SUCCESS' | 'FAILED';
  latency_ms: number;
  model_type?: 'MULTILABEL_DISEASE_CLASSIFIER' | 'BINARY_NORMAL_ABNORMAL_CLASSIFIER' | string;
  is_consensus_eligible?: boolean;
  supported_diseases?: string[];
  operating_point_id?: string;
  threshold_profile_id?: string;
  dataset_validation_context?: string;
  validation_status?: string;
  is_source_validated?: boolean;
  threshold_notice?: string;
  calibration_id?: string;
  calibration_status?: string;
  calibrated_probabilities?: Record<string, number>;
  validation_metrics?: Record<string, any>;
  model_limitations?: string;
  predictions?: Record<string, DiseasePrediction>;
  raw_probabilities?: Record<string, number>;
  thresholds?: Record<string, number>;
  binary_classification?: string;
  binary_probability?: number;
  error?: string;
  gradcam?: {
    overlay_base64?: string;
    heatmap_base64?: string;
    heatmap_grid?: number[][];
    target_idx?: number;
    disease?: string;
    model_id?: string;
    target_layer?: string;
    limitation_notice?: string;
  };
}

export interface EvaluatedFindingItem {
  disease: string;
  decision: 'positive' | string;
  finding_tier: 'multi_model_agreement' | 'single_model_flag' | string;
  status_label: string;
  positive_votes: number;
  eligible_successful_models: number;
  agreement_ratio: number;
  agreement_text: string;
  explanation_key: string;
  contributing_models: Record<
    string,
    {
      model_id?: string;
      model_name: string;
      short_name?: string;
      architecture: string;
      probability: number;
      threshold: number;
      is_positive: boolean;
      margin: number;
      validation_status?: string;
      is_source_validated?: boolean;
      threshold_profile_id?: string;
    }
  >;
}

export interface BinaryScreeningSummary {
  models_executed: number;
  models_succeeded: number;
  models_failed: number;
  abnormal_votes: number;
  normal_votes: number;
  has_abnormal_signal: boolean;
  model_decisions: Record<
    string,
    {
      model_id?: string;
      display_name?: string;
      short_name?: string;
      architecture?: string;
      status: 'SUCCESS' | 'FAILED' | string;
      classification?: 'Normal' | 'Abnormal' | string;
      abnormal_probability?: number | null;
      threshold?: number | null;
      validation_context?: string;
      error?: string;
    }
  >;
}

export interface DiseaseConsensusItem {
  disease: string;
  eligible_models_count: number;
  positive_models_count: number;
  agreement_score: number;
  mean_probability: number;
  consensus_status:
    | 'PRIMARY_CONSENSUS'
    | 'ADDITIONAL_FINDINGS'
    | 'DISAGREEMENT'
    | 'CONCURRENCE_NEGATIVE'
    | 'NOT_EVALUATED';
  contributing_models: Record<
    string,
    {
      model_id?: string;
      model_name: string;
      short_name?: string;
      architecture: string;
      probability: number;
      threshold: number;
      is_positive: boolean;
      margin: number;
      validation_status?: string;
      is_source_validated?: boolean;
      threshold_profile_id?: string;
    }
  >;
  clinical_significance: 'HIGH' | 'MODERATE' | 'LOW' | 'NONE';
  narrative_summary: string;
}

export interface StudyConsensusSummary {
  screening_status?: ScreeningStatus;
  screening_headline?: string;
  screening_supporting_text?: string;
  screening_decision_source?: string;
  screening_decision_basis?: string;
  findings_notice?: string | null;
  binary_abnormal_without_disease_match?: boolean;
  binary_screening_summary?: BinaryScreeningSummary | null;
  primary_consensus_findings: string[];
  additional_findings: string[];
  disagreements: string[];
  concurrence_negatives: string[];
  normal_study_probability?: number | null;
  overall_clinical_status: string;
  patient_friendly_summary: string;
  doctor_technical_summary: string;
}

export interface ExcludedCapability {
  disease: string;
  status: string;
  reason: string;
}

export interface ModelExecutionSummary {
  registered_models?: number;
  models_executed: number;
  models_succeeded: number;
  models_failed: number;
  successful_models?: number;
  failed_models?: number;
  consensus_eligible_models_count: number;
  evaluated_pathologies_count: number;
  excluded_pathologies_count: number;
}

export type HybridComparisonOutcome =
  | 'AGREEMENT'
  | 'AGREEMENT_NEGATIVE'
  | 'DISAGREEMENT_ML_POSITIVE'
  | 'DISAGREEMENT_AI_POSITIVE'
  | 'ML_POSITIVE_AI_UNCERTAIN'
  | 'ML_NEGATIVE_AI_UNCERTAIN'
  | 'SECONDARY_AI_UNAVAILABLE_FOR_FINDING'
  | 'ML_EVIDENCE_INCOMPLETE'
  | 'BOTH_UNAVAILABLE'
  | 'UNMAPPED_FINDING';

export interface HybridComparisonItem {
  examination_id: string;
  finding: string;
  display_name: string;
  taxonomy?: {
    finding_id: string;
    display_name: string;
    ml_support_status: string;
    secondary_ai_support_status: string;
    mapping_provenance: string;
    evidence_availability: string;
    uncertainty_status: string;
  };
  ml_evidence: {
    finding: string;
    display_name: string;
    status: 'POSITIVE' | 'NEGATIVE' | 'INCOMPLETE';
    eligible_models: string[];
    positive_models: string[];
    negative_models: string[];
    excluded_models: Record<string, string>;
    raw_probabilities: Record<string, number>;
    applied_thresholds: Record<string, number>;
    threshold_profile_ids?: Record<string, string>;
    checkpoint_hashes?: Record<string, string>;
    calibration_status?: Record<string, string>;
  };
  secondary_ai_evidence: {
    finding: string;
    display_name: string;
    status:
      | 'SUPPORTS'
      | 'DOES_NOT_SUPPORT'
      | 'UNCERTAIN'
      | 'NOT_MENTIONED'
      | 'UNABLE_TO_ASSESS'
      | 'UNAVAILABLE';
    provider_id: string;
    provider_type: 'APPROVED_CLINICAL_SAMD' | 'SIMULATED_MOCK' | 'DISABLED';
    model_version: string;
    assessment_id?: string | null;
    uncertainty: string;
    is_simulated: boolean;
    provenance?: Record<string, any>;
  };
  comparison: HybridComparisonOutcome;
  clinical_status: 'NOT_CONFIRMED';
  review_status: 'PENDING' | 'COMPLETED';
  interpretation_summary: string;
  policy_version: string;
}

export interface SecondaryExternalObservation {
  examination_id: string;
  finding_id: string;
  display_name: string;
  raw_label: string;
  status: string;
  provider_id: string;
  provider_type: 'APPROVED_CLINICAL_SAMD' | 'SIMULATED_MOCK' | 'DISABLED';
  model_version: string;
  uncertainty: string;
  is_simulated: boolean;
  anatomical_location?: string | null;
  comparison: 'UNMAPPED_FINDING';
  clinical_status: 'NOT_CONFIRMED';
  note: string;
}

export interface HybridEvidenceSynthesis {
  examination_id: string;
  policy_version: string;
  execution_status:
    | 'ML_COMPLETE_AI_COMPLETE'
    | 'ML_COMPLETE_AI_FAILED'
    | 'ML_FAILED_AI_COMPLETE'
    | 'BOTH_FAILED';
  comparison_status: 'COMPARISON_COMPLETE' | 'COMPARISON_INCOMPLETE';
  review_status: 'REVIEW_PENDING' | 'REVIEW_COMPLETED';
  clinical_status: 'NOT_CONFIRMED';
  provider_status: {
    provider_id: string;
    provider_type: 'APPROVED_CLINICAL_SAMD' | 'SIMULATED_MOCK' | 'DISABLED' | string;
    status: string;
    is_simulated?: boolean;
    error_code?: string | null;
    error_message?: string | null;
  };
  overall_screening_status: ScreeningStatus;
  overall_screening_headline: string;
  overall_screening_basis: string;
  ml_binary_screening?: Record<string, any>;
  comparisons: Record<string, HybridComparisonItem>;
  external_observations: SecondaryExternalObservation[];
  capability_audit?: Record<string, any>;
  non_negotiable_invariants_enforced?: string[];
}

export interface XRayOrchestrationResponse {
  success: boolean;
  request_id: string;
  total_latency_ms: number;
  models_executed: number;
  models_succeeded: number;
  models_failed: number;
  screening_status?: ScreeningStatus;
  screening_headline?: string;
  screening_supporting_text?: string;
  screening_decision_source?: string;
  screening_decision_basis?: string;
  findings_notice?: string | null;
  binary_abnormal_without_disease_match?: boolean;
  evaluated_findings?: EvaluatedFindingItem[];
  binary_screening_summary?: BinaryScreeningSummary | null;
  model_results: Record<string, OrchestratedModelResult>;
  consensus_matrix: Record<string, DiseaseConsensusItem>;
  evaluated_diseases?: string[];
  excluded_capabilities?: ExcludedCapability[];
  model_summary?: ModelExecutionSummary;
  explanation_catalog?: Record<string, any>;
  provenance?: Record<string, any>;
  source_image_preview_base64?: string | null;
  image_provenance?: Record<string, any> | null;
  hybrid_evidence?: HybridEvidenceSynthesis | null;
  summary: StudyConsensusSummary;
  image_quality?: Record<string, any>;
  disclaimer: string;
}


