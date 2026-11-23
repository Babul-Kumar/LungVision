import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi } from 'vitest';
import { BrowserRouter } from 'react-router-dom';
import { XrayPage } from '@/features/xray/XrayPage';
import { xrayApi } from '@/services/api/xrayApi';
import { XRayComparisonResponse, XRayPredictionResponse } from '@/types/xray';

vi.mock('@/services/api/xrayApi', () => ({
  xrayApi: {
    predictMultiLabel: vi.fn(),
    predictBinary: vi.fn(),
    compareModels: vi.fn(),
  },
}));

describe('Phase 10D Presentation Readiness & Threshold Management Verification', () => {
  const mockUnvalidatedResponse: XRayPredictionResponse = {
    success: true,
    model_id: 'lungvision_phase7_msd121_224_direct',
    threshold_profile_id: 'phase7_unvalidated_unknown_source',
    dataset_validation_context: 'unknown_arbitrary_upload',
    validation_status: 'UNVALIDATED_FOR_SOURCE',
    is_source_validated: false,
    threshold_notice: 'Thresholds are unvalidated research reference values.',
    model: {
      id: 'lungvision_phase7_msd121_224_direct',
      name: 'LungVision Phase 7 MultiScaleDenseNet121',
      architecture: 'MultiScaleDenseNet121',
      task: 'multilabel',
      training_dataset: 'NIH ChestX-ray14',
      checkpoint_epoch: 10,
    },
    predictions: {
      Cardiomegaly: { probability: 0.7268, threshold: 0.87, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
      Edema: { probability: 0.1234, threshold: 0.94, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
      Consolidation: { probability: 0.2345, threshold: 0.79, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
      Pneumonia: { probability: 0.7995, threshold: 0.55, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
      Atelectasis: { probability: 0.4741, threshold: 0.67, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
      Pneumothorax: { probability: 0.1122, threshold: 0.55, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
    },
    summary: {
      flagged_conditions_count: 0,
      highest_probability_disease: 'Pneumonia',
      highest_probability_value: 0.7995,
    },
    inference_time_ms: 110.0,
    disclaimer: 'This AI system is an experimental research prototype.',
    timestamp: new Date().toISOString(),
  };

  const mockComparisonResponse: XRayComparisonResponse = {
    success: true,
    comparison_mode: 'independent_dual_inference',
    image_source: 'unknown',
    is_source_validated: false,
    primary_baseline_model: {
      model_id: 'lungvision_phase7_msd121_224_direct',
      model_name: 'Phase 7 MultiScale Baseline',
      checkpoint_sha256: '7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23',
      operating_point: 'operating_point_A_f1_optimal',
      threshold_profile_id: 'phase7_unvalidated_unknown_source',
      dataset_validation_context: 'unknown_arbitrary_upload',
      validation_status: 'UNVALIDATED_FOR_SOURCE',
      is_source_validated: false,
      threshold_notice: 'Research cutoffs.',
      predictions: {
        Cardiomegaly: { probability: 0.7268, threshold: 0.87, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
        Edema: { probability: 0.1234, threshold: 0.94, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
        Consolidation: { probability: 0.2345, threshold: 0.79, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
        Pneumonia: { probability: 0.7995, threshold: 0.55, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
        Atelectasis: { probability: 0.4741, threshold: 0.67, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
        Pneumothorax: { probability: 0.1122, threshold: 0.55, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
      },
      probabilities: {
        Cardiomegaly: 0.7268,
        Edema: 0.1234,
        Consolidation: 0.2345,
        Pneumonia: 0.7995,
        Atelectasis: 0.4741,
        Pneumothorax: 0.1122,
      },
      thresholds: {
        Cardiomegaly: 0.87,
        Edema: 0.94,
        Consolidation: 0.79,
        Pneumonia: 0.55,
        Atelectasis: 0.67,
        Pneumothorax: 0.55,
      },
      inference_time_ms: 105.0,
    },
    fine_tuned_candidate_model: {
      model_id: 'lungvision_phase10a_msd121_224_direct',
      model_name: 'Phase 10A MultiScale Fine-Tuned',
      checkpoint_sha256: 'cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e',
      operating_point: 'operating_point_A_f1_optimal',
      threshold_profile_id: 'phase10a_unvalidated_unknown_source',
      dataset_validation_context: 'unknown_arbitrary_upload',
      validation_status: 'UNVALIDATED_FOR_SOURCE',
      is_source_validated: false,
      threshold_notice: 'Research cutoffs.',
      predictions: {
        Cardiomegaly: { probability: 0.7479, threshold: 0.87, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
        Edema: { probability: 0.1450, threshold: 0.94, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
        Consolidation: { probability: 0.2500, threshold: 0.79, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
        Pneumonia: { probability: 0.8785, threshold: 0.55, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
        Atelectasis: { probability: 0.8712, threshold: 0.67, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
        Pneumothorax: { probability: 0.1050, threshold: 0.55, experimental_flag: false, classification_status: 'UNVALIDATED_THRESHOLD_REFERENCE' },
      },
      probabilities: {
        Cardiomegaly: 0.7479,
        Edema: 0.1450,
        Consolidation: 0.2500,
        Pneumonia: 0.8785,
        Atelectasis: 0.8712,
        Pneumothorax: 0.1050,
      },
      thresholds: {
        Cardiomegaly: 0.87,
        Edema: 0.94,
        Consolidation: 0.79,
        Pneumonia: 0.55,
        Atelectasis: 0.67,
        Pneumothorax: 0.55,
      },
      inference_time_ms: 108.0,
    },
    delta_probabilities: {
      Cardiomegaly: 0.0211,
      Edema: 0.0216,
      Consolidation: 0.0155,
      Pneumonia: 0.0790,
      Atelectasis: 0.3971,
      Pneumothorax: -0.0072,
    },
    disclaimer: 'Model outputs are strictly evaluated independently and are never averaged.',
    timestamp: new Date().toISOString(),
  };

  it('defaults to Phase 7 MultiScale with DEFAULT badge and unknown validation context', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    expect(screen.getByText('Phase 7 MultiScale')).toBeInTheDocument();
    expect(screen.getByText('DEFAULT')).toBeInTheDocument();
    expect(screen.getByText('Validation Source Context:')).toBeInTheDocument();
    expect(screen.getByText('Unvalidated Reference')).toBeInTheDocument();
  });

  it('displays unvalidated source notice when arbitrary radiograph is analyzed', async () => {
    (xrayApi.predictMultiLabel as any).mockResolvedValueOnce(mockUnvalidatedResponse);

    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    const file = new File(['synthetic-radiograph'], 'uploaded_cxr.png', { type: 'image/png' });
    const fileInput = screen.getByTestId('xray-file-input');
    fireEvent.change(fileInput, { target: { files: [file] } });

    const analyzeBtn = screen.getByText(/Analyze with Phase 7 MultiScale/i);
    fireEvent.click(analyzeBtn);

    await waitFor(() => {
      expect(screen.getByText('AI Analysis Completed')).toBeInTheDocument();
    });

    expect(screen.getByText(/Unvalidated Source/i)).toBeInTheDocument();
  });

  it('switches to Research Comparison mode and displays non-averaging guarantee', async () => {
    (xrayApi.compareModels as any).mockResolvedValueOnce(mockComparisonResponse);

    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    // Switch to comparison tab
    const compTab = screen.getByText('Research Comparison (Phase 7 vs 10A)');
    fireEvent.click(compTab);

    expect(screen.getByText('Independent Dual Inference')).toBeInTheDocument();

    const file = new File(['synthetic-radiograph'], 'comparison_cxr.png', { type: 'image/png' });
    const fileInput = screen.getByTestId('xray-file-input');
    fireEvent.change(fileInput, { target: { files: [file] } });

    const compareBtn = screen.getByText(/Compare Models \(Phase 7 Baseline vs Phase 10A Fine-Tuned\)/i);
    fireEvent.click(compareBtn);

    await waitFor(() => {
      expect(screen.getByText('Strict Non-Averaging Research Guarantee')).toBeInTheDocument();
    });

    expect(screen.getAllByText(/never averaged/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('Phase 7 MultiScaleDenseNet121')).toBeInTheDocument();
    expect(screen.getByText('Phase 10A MultiScaleDenseNet121')).toBeInTheDocument();
    expect(screen.getByText('+39.71%')).toBeInTheDocument(); // Atelectasis delta
  });
});
