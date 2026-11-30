import { render, screen, waitFor } from '@testing-library/react';
import { describe, it, expect, vi } from 'vitest';
import { DashboardPage } from '@/features/dashboard/DashboardPage';
import { BrowserRouter } from 'react-router-dom';
import { healthApi } from '@/services/api/healthApi';

vi.mock('@/services/api/healthApi', () => ({
  healthApi: {
    getHealth: vi.fn(),
    getReady: vi.fn(),
  },
}));

describe('DashboardPage Feature', () => {
  it('renders station title, examination cards, and gateway readiness', async () => {
    vi.mocked(healthApi.getHealth).mockResolvedValueOnce({
      status: 'healthy',
      version: '1.0.0',
      timestamp: new Date().toISOString(),
    });
    vi.mocked(healthApi.getReady).mockResolvedValueOnce({
      status: 'ready',
      device: 'cpu',
      models_loaded: {
        densenet121_6disease: true,
        resnet18_original: true,
        resnet18_augmented: true,
      },
      timestamp: new Date().toISOString(),
    });

    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <DashboardPage />
      </BrowserRouter>
    );

    expect(screen.getByText('Thoracic Intelligence Station')).toBeInTheDocument();
    expect(screen.getByText('Chest X-Ray Studio')).toBeInTheDocument();
    expect(screen.getByText('3D CT Workstation')).toBeInTheDocument();
    expect(screen.getByText('Research & Documentation')).toBeInTheDocument();
    expect(screen.queryByText('Dual-View CXR Reconstruction')).not.toBeInTheDocument();
    expect(screen.getByText('No previous examinations')).toBeInTheDocument();
    expect(screen.getByText('Explicit Demonstration Mode')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText('Gateway Connected')).toBeInTheDocument();
      expect(screen.getByText('cpu')).toBeInTheDocument();
    });
  });
});
