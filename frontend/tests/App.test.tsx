import { render, screen, act, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi } from 'vitest';
import { App } from '@/App';

vi.mock('@/services/api/healthApi', () => ({
  healthApi: {
    getHealth: vi.fn().mockResolvedValue({ status: 'healthy', version: '1.0.0', timestamp: '2026-01-01' }),
    getReady: vi.fn().mockResolvedValue({
      status: 'ready',
      device: 'cpu',
      models_loaded: {
        densenet121_6disease: true,
        resnet18_original: true,
        resnet18_augmented: true,
      },
      timestamp: '2026-01-01',
    }),
  },
}));

vi.mock('@/services/api/modelApi', () => ({
  modelApi: {
    listModels: vi.fn().mockResolvedValue({ success: true, total_models: 0, models: [] }),
  },
}));

describe('App Root Integration', () => {
  it('renders application brand header and navigation items', async () => {
    await act(async () => {
      render(<App />);
    });

    expect(screen.getByText('LUNGVISION')).toBeInTheDocument();
    expect(screen.getByText('Thoracic Imaging Intelligence')).toBeInTheDocument();

    // Check unified Option 1 navigation items (found in desktop sidebar & mobile bar)
    expect(screen.getAllByText('Dashboard').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('Chest X-Ray Studio').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('3D CT Workstation').length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText('Dual-View CXR Lab')).not.toBeInTheDocument();
    expect(screen.getAllByText('Research & Docs').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('Session History').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('Settings').length).toBeGreaterThanOrEqual(1);
  });

  it('opens Quick Command Switcher via Ctrl+K, filters commands, and closes on Escape', async () => {
    await act(async () => {
      render(<App />);
    });

    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    expect(screen.getByRole('dialog', { name: 'Quick Command Switcher' })).toBeInTheDocument();

    const searchBox = screen.getByPlaceholderText(/Jump to module/i);
    fireEvent.change(searchBox, { target: { value: '3D CT Volume Demo' } });
    expect(screen.getByText('Launch 3D CT Volume Demo')).toBeInTheDocument();
    expect(screen.queryByText('Dashboard Station')).not.toBeInTheDocument();

    fireEvent.keyDown(searchBox, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: 'Quick Command Switcher' })).not.toBeInTheDocument();
  });
});
