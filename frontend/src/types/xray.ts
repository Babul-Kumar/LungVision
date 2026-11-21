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

