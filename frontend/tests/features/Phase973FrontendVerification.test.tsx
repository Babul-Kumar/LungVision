import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { XrayPage } from '@/features/xray/XrayPage';
import { BrowserRouter } from 'react-router-dom';
import { xrayApi } from '@/services/api/xrayApi';
import { XRayPredictionResponse } from '@/types/xray';

vi.mock('@/services/api/xrayApi', () => ({
  xrayApi: {
    predictMultiLabel: vi.fn(),
    predictBinary: vi.fn(),
  },
}));

describe('Phase 9.7.3 Frontend Production Verification', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  const mockPhase7Response: XRayPredictionResponse = {
    success: true,
    request_id: 'p7-req-001',
    model_id: 'lungvision_phase7_msd121_224_direct',
    checkpoint_hash: '7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23',
    operating_point_id: 'operating_point_A_f1_optimal',
    preprocessing_id: 'phase7_direct_bilinear_224',
    calibration_id: 'validation_ece_operating_points',
    class_names: ['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax'],
    raw_logits: {
      Cardiomegaly: -0.5,
      Edema: -1.2,
      Consolidation: -0.8,
      Pneumonia: -1.5,
      Atelectasis: 0.1,
      Pneumothorax: -2.0,
    },
    raw_probabilities: {
      Cardiomegaly: 0.3775,
      Edema: 0.2315,
      Consolidation: 0.3100,
      Pneumonia: 0.1824,
      Atelectasis: 0.5250,
      Pneumothorax: 0.1192,
    },
    thresholds: {
      Cardiomegaly: 0.87,
      Edema: 0.94,
      Consolidation: 0.79,
      Pneumonia: 0.55,
      Atelectasis: 0.67,
      Pneumothorax: 0.77,
    },
    predicted_labels: {
      Cardiomegaly: false,
      Edema: false,
      Consolidation: false,
      Pneumonia: false,
      Atelectasis: false,
      Pneumothorax: false,
    },
    model: {
      id: 'lungvision_phase7_msd121_224_direct',
      architecture: 'MultiScaleDenseNet121',
      task: 'Multi-label chest X-ray disease classification (Phase 7 Validated)',
      training_dataset: 'NIH ChestX-ray14',
      checkpoint_epoch: 4,
      checkpoint_filename: 'msd121_224_weighted_bce_direct.pth',
      checkpoint_sha256: '7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23',
    },
    predictions: {
      Cardiomegaly: { probability: 0.3775, threshold: 0.87, experimental_flag: false, decision_margin: -0.4925 },
      Edema: { probability: 0.2315, threshold: 0.94, experimental_flag: false, decision_margin: -0.7085 },
      Consolidation: { probability: 0.3100, threshold: 0.79, experimental_flag: false, decision_margin: -0.4800 },
      Pneumonia: { probability: 0.1824, threshold: 0.55, experimental_flag: false, decision_margin: -0.3676 },
      Atelectasis: { probability: 0.5250, threshold: 0.67, experimental_flag: false, decision_margin: -0.1450 },
      Pneumothorax: { probability: 0.1192, threshold: 0.77, experimental_flag: false, decision_margin: -0.6508 },
    },
    summary: {
      flagged_conditions_count: 0,
      highest_probability_disease: 'Atelectasis',
      highest_probability_value: 0.5250,
    },
    inference_time_ms: 88.5,
    disclaimer: 'For investigational and research use only.',
    timestamp: new Date().toISOString(),
  };

  it('selects Phase 7 MultiScale by default with operating_point_A_f1_optimal', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    expect(screen.getByText('Phase 7 MultiScale')).toBeInTheDocument();
    expect(screen.getByText('DenseNet121 NIH')).toBeInTheDocument();
    expect(screen.getByText(/operating_point_A_f1_optimal/i)).toBeInTheDocument();
  });

  it('switches between Phase 7 and DenseNet121 NIH and updates operating points', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    // Switch to DenseNet121 NIH
    const denseNetBtn = screen.getByText('DenseNet121 NIH');
    fireEvent.click(denseNetBtn);

    // Should switch operating point default to legacy_nih_default
    expect(screen.getByText(/legacy_nih_default/i)).toBeInTheDocument();

    // Switch back to Phase 7 MultiScale
    const phase7Btn = screen.getByText('Phase 7 MultiScale');
    fireEvent.click(phase7Btn);

    expect(screen.getByText(/operating_point_A_f1_optimal/i)).toBeInTheDocument();
  });

  it('clears stale results immediately when switching between models', async () => {
    (xrayApi.predictMultiLabel as any).mockResolvedValueOnce(mockPhase7Response);

    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    // Upload dummy file via file input
    const file = new File(['dummy-xray-content'], 'test_cxr.png', { type: 'image/png' });
    const fileInput = screen.getByTestId('xray-file-input');
    fireEvent.change(fileInput, { target: { files: [file] } });

    // Select Phase 7 MultiScale
    const phase7Btn = screen.getByText('Phase 7 MultiScale');
    fireEvent.click(phase7Btn);

    // Click Analyze button
    const analyzeBtn = screen.getByText(/Analyze with Phase 7 MultiScale/i);
    fireEvent.click(analyzeBtn);

    // Verify results appear
    await waitFor(() => {
      expect(screen.getByText('AI Analysis Completed')).toBeInTheDocument();
    });

    // Now switch model to DenseNet121 NIH
    const denseNetBtn = screen.getByText('DenseNet121 NIH');
    fireEvent.click(denseNetBtn);

    // Stale results should be immediately cleared!
    expect(screen.queryByText('AI Analysis Completed')).not.toBeInTheDocument();
    expect(screen.getByText('No Patient Summary Available')).toBeInTheDocument();
  });

  it('prevents concurrent race conditions and out-of-order responses from overwriting user state', async () => {
    let resolveFirstRequest: (value: any) => void;
    const firstRequestPromise = new Promise((resolve) => {
      resolveFirstRequest = resolve;
    });

    (xrayApi.predictMultiLabel as any).mockImplementationOnce(() => firstRequestPromise);

    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    // Upload dummy file
    const file = new File(['dummy-xray-content'], 'test_cxr.png', { type: 'image/png' });
    const fileInput = screen.getByTestId('xray-file-input');
    fireEvent.change(fileInput, { target: { files: [file] } });

    // Select Phase 7 MultiScale
    const phase7Btn = screen.getByText('Phase 7 MultiScale');
    fireEvent.click(phase7Btn);

    // Request 1 fired and is in-flight
    const analyzeBtn = screen.getByText(/Analyze with Phase 7 MultiScale/i);
    fireEvent.click(analyzeBtn);

    // User switches model to DenseNet121 NIH while request 1 is still in-flight
    const denseNetBtn = screen.getByText('DenseNet121 NIH');
    fireEvent.click(denseNetBtn);

    // Now request 1 resolves late
    resolveFirstRequest!(mockPhase7Response);

    // Stale result should NOT be rendered!
    await waitFor(() => {
      expect(screen.queryByText('AI Analysis Completed')).not.toBeInTheDocument();
      expect(screen.getByText('No Patient Summary Available')).toBeInTheDocument();
    });
  });
});
