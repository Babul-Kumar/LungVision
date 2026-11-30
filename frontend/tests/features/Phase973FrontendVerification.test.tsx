import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { XrayPage } from '@/features/xray/XrayPage';
import { BrowserRouter } from 'react-router-dom';
import { xrayApi } from '@/services/api/xrayApi';

vi.mock('@/services/api/xrayApi', () => ({
  xrayApi: {
    orchestrateModels: vi.fn(),
    predictMultiLabel: vi.fn(),
    predictBinary: vi.fn(),
  },
}));

describe('Phase 9.7.3 Frontend Production Verification (LungVision 3.0 Automated)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  const mockOrchestrationResponse = {
    request_id: 'p7-req-001',
    total_latency_ms: 88.5,
    models_executed: 5,
    models_succeeded: 5,
    models_failed: 0,
    model_results: {
      lungvision_phase7_msd121_224_direct: {
        model_id: 'lungvision_phase7_msd121_224_direct',
        display_name: 'Phase 7 MultiScale',
        architecture: 'MultiScaleDenseNet121',
        parameters: 8071942,
        checkpoint_sha256: '7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23',
        status: 'SUCCESS',
        latency_ms: 45.0,
      },
    },
    consensus_matrix: {
      Atelectasis: {
        disease: 'Atelectasis',
        eligible_models_count: 3,
        positive_models_count: 0,
        agreement_score: 0.0,
        mean_probability: 0.12,
        consensus_status: 'CONCURRENCE_NEGATIVE',
        contributing_models: {},
        clinical_significance: 'NONE',
        narrative_summary: 'Unanimous Negative: Atelectasis cleared.',
      },
    },
    summary: {
      primary_consensus_findings: [],
      additional_findings: [],
      disagreements: [],
      concurrence_negatives: ['Atelectasis'],
      normal_study_probability: 0.95,
      overall_clinical_status: 'NORMAL: Unanimous Multi-Model Negative Concurrence',
      patient_friendly_summary: 'All independent AI models concurred that no significant thoracic abnormalities were detected.',
      doctor_technical_summary: 'MULTI-MODEL SYNTHESIS: All evaluated models cleared Atelectasis.',
    },
    disclaimer: 'For investigational and research use only.',
  };

  it('renders automated screening workstation with model-agnostic CTA', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    expect(screen.getByText('2D Chest X-Ray Screening')).toBeInTheDocument();
    expect(screen.getByText('Analyze Chest X-ray')).toBeInTheDocument();
  });

  it('verifies Phase 7 MultiScale lineage is documented in Doctor Mode Advanced Details', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    // Switch to Doctor View
    const doctorBtn = screen.getByTitle('Switch to Doctor / Clinician View');
    fireEvent.click(doctorBtn);

    // Open Advanced Details
    const accordionBtn = screen.getByText('Advanced Model & Inference Details');
    fireEvent.click(accordionBtn);

    expect(screen.getByText('Phase 7 MultiScale')).toBeInTheDocument();
    expect(screen.getByText('AUROC: 0.8197')).toBeInTheDocument();
    expect(screen.getAllByText(/balanced_clinical_screening/i).length).toBeGreaterThan(0);
  });

  it('executes automated inference and clears results on replace image', async () => {
    (xrayApi.orchestrateModels as any).mockResolvedValueOnce(mockOrchestrationResponse);

    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    const file = new File(['dummy-xray-content'], 'test_cxr.png', { type: 'image/png' });
    const fileInput = screen.getByTestId('xray-file-input');
    fireEvent.change(fileInput, { target: { files: [file] } });

    const analyzeBtn = screen.getByText('Analyze Chest X-ray');
    fireEvent.click(analyzeBtn);

    await waitFor(() => {
      expect(xrayApi.orchestrateModels).toHaveBeenCalled();
      expect(screen.getByText('No high-confidence abnormal pattern detected')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId('load-more-details-btn'));
    expect(screen.getAllByText(/Atelectasis/i).length).toBeGreaterThan(0);

    // Clicking replace image resets state
    const replaceBtn = screen.getByText('Replace Image');
    fireEvent.click(replaceBtn);

    expect(screen.getByText(/Click or drag X-ray image here/i)).toBeInTheDocument();
  });
});
