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
  },
}));

describe('Phase 10A Frontend Production Verification (LungVision 3.0 Automated)', () => {
  const mockOrchestrationResponse = {
    request_id: 'orch-req-001',
    total_latency_ms: 125.0,
    models_executed: 5,
    models_succeeded: 5,
    models_failed: 0,
    model_results: {
      lungvision_phase7_msd121_224_direct: {
        model_id: 'lungvision_phase7_msd121_224_direct',
        display_name: 'Phase 7 MultiScale (Baseline Default)',
        architecture: 'MultiScaleDenseNet121',
        parameters: 8071942,
        checkpoint_sha256: '7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23',
        status: 'SUCCESS',
        latency_ms: 55.0,
      },
      lungvision_phase10a_msd121_224_direct: {
        model_id: 'lungvision_phase10a_msd121_224_direct',
        display_name: 'Phase 10A MultiScale (Fine-Tuned)',
        architecture: 'MultiScaleDenseNet121',
        parameters: 8071942,
        checkpoint_sha256: 'cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e',
        status: 'SUCCESS',
        latency_ms: 58.0,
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
      Pneumonia: {
        disease: 'Pneumonia',
        eligible_models_count: 3,
        positive_models_count: 2,
        agreement_score: 0.67,
        mean_probability: 0.79,
        consensus_status: 'PRIMARY_CONSENSUS',
        contributing_models: {},
        clinical_significance: 'HIGH',
        narrative_summary: 'Consensus Positive: Pneumonia detected',
      },
    },
    summary: {
      primary_consensus_findings: ['Pneumonia'],
      additional_findings: [],
      disagreements: [],
      concurrence_negatives: ['Cardiomegaly'],
      normal_study_probability: 0.21,
      overall_clinical_status: 'ALERT: 1 Primary Consensus Pathology Detected',
      patient_friendly_summary: 'The AI analysis identified 1 condition that multiple independent screening models agreed on: Pneumonia.',
      doctor_technical_summary: 'MULTI-MODEL SYNTHESIS: Primary Consensus: Pneumonia',
    },
    disclaimer: 'This AI system is an experimental research prototype.',
  };

  it('verifies automated screening workflow without manual model selection cards in standard view', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    // Standard view renders automated AI screening card, NOT individual selection cards
    expect(screen.getByText('Automated AI Screening System')).toBeInTheDocument();
    expect(screen.getByText('Analyze Chest X-ray')).toBeInTheDocument();

    // Verify manual selection prompts are NOT in the standard workflow
    expect(screen.queryByText('Select 6-Disease Classifier:')).not.toBeInTheDocument();
    expect(screen.queryByText('Analyze with Phase 7 MultiScale (Baseline)')).not.toBeInTheDocument();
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

  it('inspects Phase 10A and Phase 7 model specifications in Doctor Mode Advanced Details', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    // Switch to Doctor View
    const doctorBtn = screen.getByTitle('Switch to Doctor / Clinician View');
    fireEvent.click(doctorBtn);

    // Open Advanced Details accordion
    const accordionBtn = screen.getByText('Advanced Model & Inference Details');
    fireEvent.click(accordionBtn);

    // Both Phase 7 and Phase 10A are documented in the active inventory
    expect(screen.getByText('Phase 7 MultiScale')).toBeInTheDocument();
    expect(screen.getByText('Phase 10A MultiScale')).toBeInTheDocument();
    expect(screen.getByText('AUROC: 0.9522')).toBeInTheDocument();
    expect(screen.getByText('DenseNet121 NIH')).toBeInTheDocument();
  });

  it('executes automated multi-model inference and renders consensus findings', async () => {
    (xrayApi.orchestrateModels as any).mockResolvedValueOnce(mockOrchestrationResponse);

    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    const file = new File(['dummy-xray-content'], 'test_cxr.png', { type: 'image/png' });
    const fileInput = screen.getByTestId('xray-file-input');
    fireEvent.change(fileInput, { target: { files: [file] } });

    // Clean, model-agnostic CTA
    const analyzeBtn = screen.getByText('Analyze Chest X-ray');
    fireEvent.click(analyzeBtn);

    await waitFor(() => {
      expect(xrayApi.orchestrateModels).toHaveBeenCalled();
      expect(screen.getAllByText(/Pneumonia/i).length).toBeGreaterThan(0);
    });
  });
});
