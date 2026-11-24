import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi } from 'vitest';
import { BrowserRouter } from 'react-router-dom';
import { XrayPage } from '@/features/xray/XrayPage';
import { xrayApi } from '@/services/api/xrayApi';

vi.mock('@/services/api/xrayApi', () => ({
  xrayApi: {
    orchestrateModels: vi.fn(),
    predictMultiLabel: vi.fn(),
    predictBinary: vi.fn(),
    compareModels: vi.fn(),
  },
}));

describe('Phase 10D Presentation Readiness & Automated Orchestration Verification', () => {
  const mockOrchestrationResponse = {
    request_id: 'p10d-req-001',
    total_latency_ms: 110.0,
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
        latency_ms: 50.0,
      },
    },
    consensus_matrix: {
      Cardiomegaly: {
        disease: 'Cardiomegaly',
        eligible_models_count: 3,
        positive_models_count: 0,
        agreement_score: 0.0,
        mean_probability: 0.05,
        consensus_status: 'CONCURRENCE_NEGATIVE',
        contributing_models: {},
        clinical_significance: 'NONE',
        narrative_summary: 'Unanimous Negative',
      },
    },
    summary: {
      primary_consensus_findings: [],
      additional_findings: [],
      disagreements: [],
      concurrence_negatives: ['Cardiomegaly'],
      normal_study_probability: 0.95,
      overall_clinical_status: 'NORMAL: Unanimous Multi-Model Negative Concurrence',
      patient_friendly_summary: 'All independent AI models concurred that no significant thoracic abnormalities were detected.',
      doctor_technical_summary: 'MULTI-MODEL SYNTHESIS: All evaluated models cleared Cardiomegaly.',
    },
    disclaimer: 'This AI system is an experimental research prototype.',
  };

  it('renders automated AI screening card and hides manual selection cards', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    expect(screen.getByText('Automated AI Screening System')).toBeInTheDocument();
    expect(screen.queryByText('Select 6-Disease Classifier:')).not.toBeInTheDocument();
    expect(screen.queryByText('Phase 7 MultiScale selection card')).not.toBeInTheDocument();
  });

  it('allows configuring validation context in Doctor Mode Advanced Details', () => {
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

    expect(screen.getByText('Benchmark Validation Context:')).toBeInTheDocument();
    expect(screen.getByText(/NIH ChestX-ray14 Validation Set/i)).toBeInTheDocument();
  });

  it('executes automated multi-model consensus and displays consensus matrix', async () => {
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
      expect(screen.getByText('No high-confidence supported disease finding detected')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId('load-more-details-btn'));
    expect(screen.getAllByText(/Cardiomegaly/i).length).toBeGreaterThan(0);
  });
});
