import { render, screen, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi } from 'vitest';
import { XrayPage } from '@/features/xray/XrayPage';
import { DiseaseExplainabilityModal } from '@/features/xray/components/DiseaseExplainabilityModal';
import { BrowserRouter } from 'react-router-dom';
import { EXPECTED_6_DISEASES, CANONICAL_14_DISEASES } from '@/types/xray';

vi.mock('@/services/api/xrayApi', () => ({
  xrayApi: {
    orchestrateModels: vi.fn(),
    predictMultiLabel: vi.fn(),
    predictBinary: vi.fn(),
  },
}));

describe('XrayPage Feature', () => {
  it('renders page title and upload dropzone', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    expect(screen.getByText('2D Chest X-Ray Screening')).toBeInTheDocument();
    expect(screen.getByText('Radiograph Upload')).toBeInTheDocument();
    expect(screen.getByText(/Click or drag X-ray image here/i)).toBeInTheDocument();
  });

  it('verifies exact 6-disease and 14-disease label ordering specifications', () => {
    expect(EXPECTED_6_DISEASES).toEqual([
      'Cardiomegaly',
      'Edema',
      'Consolidation',
      'Pneumonia',
      'Atelectasis',
      'Pneumothorax',
    ]);
    expect(CANONICAL_14_DISEASES.length).toBe(14);
  });

  it('switches between Patient View and Doctor View and reveals Advanced Details accordion only in Doctor Mode', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <XrayPage />
      </BrowserRouter>
    );

    // Initial default: Patient View (from store default)
    expect(screen.getByText('Automated AI Screening System')).toBeInTheDocument();
    // In Patient View, the Advanced Details accordion must be completely absent
    expect(screen.queryByText('Advanced Model & Inference Details')).not.toBeInTheDocument();

    // Switch to Doctor View
    const doctorBtn = screen.getByTitle('Switch to Doctor / Clinician View');
    fireEvent.click(doctorBtn);

    // Doctor View renders the automated orchestration engine card and advanced accordion
    expect(screen.getByText('Automated Multi-Model Orchestration Engine')).toBeInTheDocument();
    expect(screen.getByText('Advanced Model & Inference Details')).toBeInTheDocument();

    // Expand Advanced Details accordion
    const accordionBtn = screen.getByText('Advanced Model & Inference Details');
    fireEvent.click(accordionBtn);

    // Inspect registered models inside Doctor view
    expect(screen.getByText('Active Neural Architectures (5 Models)')).toBeInTheDocument();
    expect(screen.getByText('Phase 7 MultiScale')).toBeInTheDocument();
    expect(screen.getByText('Phase 10A MultiScale')).toBeInTheDocument();
    expect(screen.getByText('DenseNet121 NIH')).toBeInTheDocument();
    expect(screen.getByText('Original ResNet18')).toBeInTheDocument();
    expect(screen.getByText('Blur-Augmented ResNet18')).toBeInTheDocument();
  });

  it('syncs DiseaseExplainabilityModal disease selection on reopen and closes on Escape', () => {
    const onClose = vi.fn();
    const { rerender } = render(
      <DiseaseExplainabilityModal isOpen={true} onClose={onClose} initialDisease="Pneumonia" />
    );

    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(screen.getByText(/What is Pneumonia\?/i)).toBeInTheDocument();

    rerender(<DiseaseExplainabilityModal isOpen={false} onClose={onClose} initialDisease="Pneumonia" />);
    rerender(<DiseaseExplainabilityModal isOpen={true} onClose={onClose} initialDisease="Atelectasis" />);

    expect(screen.getByText(/What is Atelectasis\?/i)).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
