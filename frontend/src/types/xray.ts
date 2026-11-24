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
  summary: StudyConsensusSummary;
  image_quality?: Record<string, any>;
  disclaimer: string;
}


