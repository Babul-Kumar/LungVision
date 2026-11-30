import { render, screen, fireEvent } from '@testing-library/react';
import { describe, it, expect, beforeEach } from 'vitest';
import { HistoryPage } from '@/features/history/HistoryPage';
import { BrowserRouter } from 'react-router-dom';
import { useHistoryStore } from '@/store/useHistoryStore';

describe('HistoryPage Feature', () => {
  beforeEach(() => {
    useHistoryStore.getState().clearHistory();
  });

  it('renders empty history state initially', () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <HistoryPage />
      </BrowserRouter>
    );

    expect(screen.getByText('Session History & Inference Ledger')).toBeInTheDocument();
    expect(screen.getByText('No Activity Logged Yet')).toBeInTheDocument();
  });

  it('records, filters, and clears events across multiple imaging modalities', () => {
    const { addHistoryItem } = useHistoryStore.getState();

    addHistoryItem({
      type: 'xray_multilabel',
      filename: 'sample_patient_cxr.png',
      resultSummary: '2 of 6 conditions above threshold (Cardiomegaly: 88.5%)',
      data: { model: 'DenseNet121' },
    });

    addHistoryItem({
      type: 'ct_session',
      filename: 'CT Vol: demo_thoracic_scan',
      resultSummary: 'SimpleITK Segmentation: 6565.5 mL',
      data: { scanId: 'demo_thoracic_scan' },
    });

    addHistoryItem({
      type: 'dual_view_ssm',
      filename: 'frontal.png + lateral.png',
      resultSummary: '3D SSM Surface Reconstructed: 4500.0 mL',
      data: { modes: 20 },
    });

    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <HistoryPage />
      </BrowserRouter>
    );

    // Verify all 3 events are present
    expect(screen.getByText('sample_patient_cxr.png')).toBeInTheDocument();
    expect(screen.getByText('CT Vol: demo_thoracic_scan')).toBeInTheDocument();
    expect(screen.getByText('frontal.png + lateral.png')).toBeInTheDocument();

    // Verify filter by 2D X-ray
    fireEvent.click(screen.getByText('2D X-Ray Inferences'));
    expect(screen.getByText('sample_patient_cxr.png')).toBeInTheDocument();
    expect(screen.queryByText('CT Vol: demo_thoracic_scan')).not.toBeInTheDocument();

    // Verify filter by 3D CT
    fireEvent.click(screen.getByText('3D CT Sessions'));
    expect(screen.getByText('CT Vol: demo_thoracic_scan')).toBeInTheDocument();
    expect(screen.queryByText('sample_patient_cxr.png')).not.toBeInTheDocument();

    // Verify filter by Dual-View SSM
    fireEvent.click(screen.getByText('Dual-View SSM'));
    expect(screen.getByText('frontal.png + lateral.png')).toBeInTheDocument();

    // Reset filter and test search reset + individual removal
    fireEvent.click(screen.getByText('All Activity'));
    const searchInput = screen.getByPlaceholderText(/Search by scan/i);
    fireEvent.change(searchInput, { target: { value: 'nonexistent_scan' } });
    expect(screen.getByText('No Matching Examinations Found')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Reset Filter & Search'));
    expect(screen.getByText('sample_patient_cxr.png')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Remove frontal.png + lateral.png' }));
    expect(screen.queryByText('frontal.png + lateral.png')).not.toBeInTheDocument();

    // Clear ledger with confirmation
    fireEvent.click(screen.getByText('Clear Ledger'));
    expect(screen.getByText('Clear all entries?')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Confirm Clear'));

    expect(screen.getByText('No Activity Logged Yet')).toBeInTheDocument();
  });
});
