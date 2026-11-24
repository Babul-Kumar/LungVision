/**
 * Canonical Examination and Provenance Data Types for LungVision AI 3.1.1
 */

export type ExaminationProvenance = 
  | 'NEW_EXAMINATION'
  | 'RESTORED_EXAMINATION'
  | 'DEMO_EXAMINATION'
  | 'REFERENCE_ANATOMY';

export type ExaminationProcessingStatus = 
  | 'EMPTY'
  | 'UPLOADING'
  | 'VALIDATING'
  | 'PROCESSING'
  | 'COMPLETED'
  | 'FAILED'
  | 'CANCELLED';

export type ExaminationModality = 
  | 'xray_multilabel'
  | 'xray_binary'
  | 'ct_session'
  | 'dual_view_ssm';

export interface ActiveExaminationContext {
  id: string | null;
  modality: ExaminationModality;
  provenance: ExaminationProvenance;
  status: ExaminationProcessingStatus;
  patientId?: string;
  sourceFilename?: string;
  timestamp: string;
  isDemo: boolean;
}
