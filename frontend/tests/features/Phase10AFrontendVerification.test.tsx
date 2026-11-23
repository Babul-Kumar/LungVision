import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi } from 'vitest';
import { BrowserRouter } from 'react-router-dom';
import { XrayPage } from '@/features/xray/XrayPage';
import { xrayApi } from '@/services/api/xrayApi';

vi.mock('@/services/api/xrayApi', () => ({
  xrayApi: {
    predictMultiLabel: vi.fn(),
    predictBinary: vi.fn(),
  },
}));

describe('Phase 10A Frontend Production Verification', () => {
  const mockPhase10AResponse = {
    success: true,
    model: {
      id: 'lungvision_phase10a_msd121_224_direct',
      name: 'LungVision Phase 10A MultiScaleDenseNet121',
      architecture: 'MultiScaleDenseNet121',
      version: '10.1.0',
      checkpoint_epoch: 8,
      parameters: 8071942,
      input_size: [224, 224, 3],
      preprocessing: 'direct',
      active_threshold_set: 'operating_point_A_f1_optimal',
    },
    predictions: {
      Cardiomegaly: { probability: 0.7479, threshold: 0.87, experimental_flag: false },
      Edema: { probability: 0.7185, threshold: 0.94, experimental_flag: false },
      Consolidation: { probability: 0.7738, threshold: 0.79, experimental_flag: false },
      Pneumonia: { probability: 0.7995, threshold: 0.55, experimental_flag: true },
      Atelectasis: { probability: 0.4741, threshold: 0.67, experimental_flag: false },
      Pneumothorax: { probability: 0.2996, threshold: 0.55, experimental_flag: false },
    },
    summary: {
      flagged_conditions_count: 1,
      flagged_conditions: ['Pneumonia'],
      highest_probability_disease: 'Pneumonia',
      highest_probability_value: 0.7995,
    },
    inference_time_ms: 125.0,
    disclaimer: 'This AI system is an experimental research prototype. Its outputs are not a medical diagnosis and must not be used independently for clinical decisions.',
    timestamp: new Date().toISOString(),
  };

  it('selects Phase 7 MultiScale as default baseline model with Phase 10A available', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    expect(screen.getByText('Phase 7 MultiScale')).toBeInTheDocument();
    expect(screen.getByText('DEFAULT')).toBeInTheDocument();
    expect(screen.getByText('Phase 10A MultiScale')).toBeInTheDocument();
    expect(screen.getByText('FINE-TUNED')).toBeInTheDocument();
    expect(screen.getByText('DenseNet121 NIH')).toBeInTheDocument();
    expect(screen.getByText(/operating_point_A_f1_optimal/i)).toBeInTheDocument();
  });

  it('displays the mandatory clinical research disclaimer banner', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    expect(
      screen.getByText(/This AI system is an experimental research prototype/i)
    ).toBeInTheDocument();
  });

  it('switches smoothly between Phase 10A, Phase 7, and DenseNet121 NIH', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    // Switch to Phase 7
    const phase7Btn = screen.getByText('Phase 7 MultiScale');
    fireEvent.click(phase7Btn);
    expect(screen.getByText(/operating_point_A_f1_optimal/i)).toBeInTheDocument();

    // Switch to DenseNet121
    const denseNetBtn = screen.getByText('DenseNet121 NIH');
    fireEvent.click(denseNetBtn);
    expect(screen.getByText(/legacy_nih_default/i)).toBeInTheDocument();

    // Switch back to Phase 10A
    const phase10aBtn = screen.getByText('Phase 10A MultiScale');
    fireEvent.click(phase10aBtn);
    expect(screen.getByText(/operating_point_A_f1_optimal/i)).toBeInTheDocument();
  });

  it('executes inference with Phase 10A and clears results on model switch', async () => {
    (xrayApi.predictMultiLabel as any).mockResolvedValueOnce(mockPhase10AResponse);

    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    const file = new File(['dummy-xray-content'], 'test_cxr.png', { type: 'image/png' });
    const fileInput = screen.getByTestId('xray-file-input');
    fireEvent.change(fileInput, { target: { files: [file] } });

    // Select Phase 10A
    const phase10aBtn = screen.getByText('Phase 10A MultiScale');
    fireEvent.click(phase10aBtn);

    const analyzeBtn = screen.getByText(/Analyze with Phase 10A MultiScale/i);
    fireEvent.click(analyzeBtn);

    await waitFor(() => {
      expect(screen.getByText('AI Analysis Completed')).toBeInTheDocument();
    });

    // Switch to DenseNet121 NIH clears results immediately
    const denseNetBtn = screen.getByText('DenseNet121 NIH');
    fireEvent.click(denseNetBtn);

    expect(screen.queryByText('AI Analysis Completed')).not.toBeInTheDocument();
    expect(screen.getByText('No Patient Summary Available')).toBeInTheDocument();
  });
});
