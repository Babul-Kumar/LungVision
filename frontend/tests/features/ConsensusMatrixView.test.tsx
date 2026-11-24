import { render, screen, fireEvent, act } from '@testing-library/react';
import { describe, it, expect, beforeEach } from 'vitest';
import { ConsensusMatrixView } from '@/features/xray/components/ConsensusMatrixView';
import { XRayOrchestrationResponse } from '@/types/xray';
import { useAppStore } from '@/store/useAppStore';

const mockResult: XRayOrchestrationResponse = {
  success: true,
  request_id: 'test-req-312',
  total_latency_ms: 124.5,
  models_executed: 5,
  models_succeeded: 5,
  models_failed: 0,
  model_results: {},
  consensus_matrix: {
    Cardiomegaly: {
      disease: 'Cardiomegaly',
      eligible_models_count: 3,
      positive_models_count: 3,
      agreement_score: 1.0,
      mean_probability: 0.88,
      consensus_status: 'PRIMARY_CONSENSUS',
      contributing_models: {
        phase10a: {
          model_name: 'Phase 10A MultiScale',
          architecture: 'MultiScaleDenseNet121',
          probability: 0.92,
          threshold: 0.5,
          is_positive: true,
          margin: 0.42,
        },
        phase7: {
          model_name: 'Phase 7 MultiScale',
          architecture: 'MultiScaleDenseNet121',
          probability: 0.86,
          threshold: 0.5,
          is_positive: true,
          margin: 0.36,
        },
        densenet: {
          model_name: 'DenseNet121 NIH',
          architecture: 'DenseNet121',
          probability: 0.86,
          threshold: 0.5,
          is_positive: true,
          margin: 0.36,
        },
      },
      clinical_significance: 'HIGH',
      narrative_summary: 'Consensus Positive (3/3 models agree): Cardiomegaly detected above operating threshold.',
    },
    Edema: {
      disease: 'Edema',
      eligible_models_count: 3,
      positive_models_count: 0,
      agreement_score: 0.0,
      mean_probability: 0.05,
      consensus_status: 'CONCURRENCE_NEGATIVE',
      contributing_models: {},
      clinical_significance: 'NONE',
      narrative_summary: 'Unanimous Negative (0/3 models): No evidence of Edema detected.',
    },
    Consolidation: {
      disease: 'Consolidation',
      eligible_models_count: 3,
      positive_models_count: 0,
      agreement_score: 0.0,
      mean_probability: 0.08,
      consensus_status: 'CONCURRENCE_NEGATIVE',
      contributing_models: {},
      clinical_significance: 'NONE',
      narrative_summary: 'Unanimous Negative (0/3 models): No evidence of Consolidation detected.',
    },
    Pneumonia: {
      disease: 'Pneumonia',
      eligible_models_count: 3,
      positive_models_count: 0,
      agreement_score: 0.0,
      mean_probability: 0.04,
      consensus_status: 'CONCURRENCE_NEGATIVE',
      contributing_models: {},
      clinical_significance: 'NONE',
      narrative_summary: 'Unanimous Negative (0/3 models): No evidence of Pneumonia detected.',
    },
    Atelectasis: {
      disease: 'Atelectasis',
      eligible_models_count: 3,
      positive_models_count: 0,
      agreement_score: 0.0,
      mean_probability: 0.07,
      consensus_status: 'CONCURRENCE_NEGATIVE',
      contributing_models: {},
      clinical_significance: 'NONE',
      narrative_summary: 'Unanimous Negative (0/3 models): No evidence of Atelectasis detected.',
    },
    Pneumothorax: {
      disease: 'Pneumothorax',
      eligible_models_count: 3,
      positive_models_count: 0,
      agreement_score: 0.0,
      mean_probability: 0.02,
      consensus_status: 'CONCURRENCE_NEGATIVE',
      contributing_models: {},
      clinical_significance: 'NONE',
      narrative_summary: 'Unanimous Negative (0/3 models): No evidence of Pneumothorax detected.',
    },
  },
  evaluated_diseases: [
    'Cardiomegaly',
    'Edema',
    'Consolidation',
    'Pneumonia',
    'Atelectasis',
    'Pneumothorax',
  ],
  excluded_capabilities: [
    { disease: 'Infiltration', status: 'EXCLUDED_FROM_PANEL', reason: 'No classification head' },
    { disease: 'Effusion', status: 'EXCLUDED_FROM_PANEL', reason: 'No classification head' },
    { disease: 'Nodule', status: 'EXCLUDED_FROM_PANEL', reason: 'No classification head' },
    { disease: 'Mass', status: 'EXCLUDED_FROM_PANEL', reason: 'No classification head' },
    { disease: 'Emphysema', status: 'EXCLUDED_FROM_PANEL', reason: 'No classification head' },
    { disease: 'Fibrosis', status: 'EXCLUDED_FROM_PANEL', reason: 'No classification head' },
    { disease: 'Pleural_Thickening', status: 'EXCLUDED_FROM_PANEL', reason: 'No classification head' },
    { disease: 'Hernia', status: 'EXCLUDED_FROM_PANEL', reason: 'No classification head' },
  ],
  summary: {
    primary_consensus_findings: ['Cardiomegaly'],
    additional_findings: [],
    disagreements: [],
    concurrence_negatives: ['Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax'],
    normal_study_probability: 0.12,
    overall_clinical_status: 'ALERT: 1 Primary Consensus Pathology Detected',
    patient_friendly_summary: 'The AI analysis identified 1 condition: Cardiomegaly.',
    doctor_technical_summary: 'MULTI-MODEL SYNTHESIS REPORT\nPrimary Consensus: Cardiomegaly',
  },
  disclaimer: 'For research use only.',
};

describe('ConsensusMatrixView Component', () => {
  beforeEach(() => {
    act(() => {
      useAppStore.getState().setUserExperienceMode('doctor');
    });
  });

  it('renders Multi-Model Chest X-ray Screening Results header and exact 6 evaluated pathologies in Doctor View', () => {
    render(<ConsensusMatrixView result={mockResult} fileName="patient_test.png" />);

    // Header verification in Doctor Mode
    expect(screen.getByText('Multi-Model Chest X-ray Screening Results')).toBeInTheDocument();
    expect(screen.getByText('Evaluated Thoracic Pathology Results')).toBeInTheDocument();
    expect(screen.getByText('Showing 6 evaluated pathologies')).toBeInTheDocument();

    // Verify evaluated pathologies are rendered
    expect(screen.getByText('Cardiomegaly')).toBeInTheDocument();
    expect(screen.getByText('Edema')).toBeInTheDocument();
    expect(screen.getByText('Consolidation')).toBeInTheDocument();
    expect(screen.getByText('Pneumonia')).toBeInTheDocument();
    expect(screen.getByText('Atelectasis')).toBeInTheDocument();
    expect(screen.getByText('Pneumothorax')).toBeInTheDocument();

    // Verify unsupported pathologies are NOT rendered as rows
    expect(screen.queryByText('Infiltration')).not.toBeInTheDocument();
    expect(screen.queryByText('Effusion')).not.toBeInTheDocument();
    expect(screen.queryByText('Nodule')).not.toBeInTheDocument();
    expect(screen.queryByText('Mass')).not.toBeInTheDocument();
    expect(screen.queryByText('Hernia')).not.toBeInTheDocument();

    // Verify zero 'Not Evaluated' badges
    expect(screen.queryByText('Not Evaluated')).not.toBeInTheDocument();
    expect(screen.queryByText('Requires extended 14-disease classifier')).not.toBeInTheDocument();
  });

  it('renders clean health summary and 6 evaluated pathologies in Patient View', () => {
    act(() => {
      useAppStore.getState().setUserExperienceMode('patient');
    });

    render(<ConsensusMatrixView result={mockResult} fileName="patient_test.png" />);

    expect(screen.getByText('Chest Radiograph Health Summary')).toBeInTheDocument();
    expect(screen.getByText('Showing 6 evaluated pathologies')).toBeInTheDocument();
    expect(screen.getByText('Cardiomegaly')).toBeInTheDocument();
    expect(screen.queryByText('Not Evaluated')).not.toBeInTheDocument();
  });
});
