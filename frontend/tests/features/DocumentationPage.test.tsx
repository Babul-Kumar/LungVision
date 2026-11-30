import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { DocumentationPage } from '@/features/documentation/DocumentationPage';
import { BrowserRouter, MemoryRouter } from 'react-router-dom';
import { docsApi } from '@/services/api/docsApi';

vi.mock('@/services/api/docsApi', () => ({
  docsApi: {
    getLibrary: vi.fn(),
    getDocument: vi.fn(),
    getRawUrl: vi.fn().mockReturnValue('http://127.0.0.1:8000/api/v1/documentation/raw?path=README.md'),
  },
}));

describe('DocumentationPage Feature', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(docsApi.getLibrary).mockResolvedValue({
      total_documents: 2,
      categories: [
        { name: 'Getting Started', count: 1 },
        { name: 'System Architecture', count: 1 },
      ],
      documents: [
        {
          id: 'README_md',
          title: 'LungVision AI Platform Overview',
          filename: 'README.md',
          relative_path: 'README.md',
          category: 'Getting Started',
          size_bytes: 4096,
          last_modified: '2026-11-23T10:00:00Z',
          summary: 'Primary technical overview and getting started instructions.',
        },
        {
          id: 'ARCHITECTURE_md',
          title: 'System Architecture Deep Dive',
          filename: 'ARCHITECTURE.md',
          relative_path: 'docs/ARCHITECTURE.md',
          category: 'System Architecture',
          size_bytes: 8192,
          last_modified: '2026-11-23T10:00:00Z',
          summary: 'Detailed explanation of pipeline components and REST API.',
        },
      ],
    });

    vi.mocked(docsApi.getDocument).mockImplementation(async (path: string) => {
      if (path === 'README.md') {
        return {
          id: 'README_md',
          title: 'LungVision AI Platform Overview',
          filename: 'README.md',
          relative_path: 'README.md',
          category: 'Getting Started',
          size_bytes: 4096,
          last_modified: '2026-11-23T10:00:00Z',
          content: '# LungVision AI Platform\n\nFull stack thoracic intelligence workstation.',
          word_count: 500,
        };
      }
      return {
        id: 'ARCHITECTURE_md',
        title: 'System Architecture Deep Dive',
        filename: 'ARCHITECTURE.md',
        relative_path: 'docs/ARCHITECTURE.md',
        category: 'System Architecture',
        size_bytes: 8192,
        last_modified: '2026-11-23T10:00:00Z',
        content: '# System Architecture\n\nFastAPI backend with PyTorch inference.',
        word_count: 1200,
      };
    });
  });

  it('renders documentation library and loads selected document content', async () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <DocumentationPage />
      </BrowserRouter>
    );

    expect(screen.getByText('Documentation & User Guides')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getAllByText('LungVision AI Platform Overview').length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText('System Architecture Deep Dive')).toBeInTheDocument();
      expect(screen.getByText('Getting Started (1)')).toBeInTheDocument();
      expect(screen.getByText('System Architecture (1)')).toBeInTheDocument();
    });

    // Verify document content rendered
    await waitFor(() => {
      expect(screen.getByText(/Full stack thoracic intelligence workstation/i)).toBeInTheDocument();
    });

    // Click second document to load
    fireEvent.click(screen.getByText('System Architecture Deep Dive'));

    await waitFor(() => {
      expect(docsApi.getDocument).toHaveBeenCalledWith('docs/ARCHITECTURE.md');
      expect(screen.getByText(/FastAPI backend with PyTorch inference/i)).toBeInTheDocument();
    });
  });

  it('filters document list with search input', async () => {
    render(
      <BrowserRouter future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <DocumentationPage />
      </BrowserRouter>
    );

    await waitFor(() => {
      expect(screen.getAllByText('LungVision AI Platform Overview').length).toBeGreaterThanOrEqual(1);
    });

    const searchInput = screen.getByPlaceholderText(/Search across all guides/i);
    fireEvent.change(searchInput, { target: { value: 'Architecture' } });

    await waitFor(() => {
      const cardTitles = screen.getAllByTestId('doc-card-title').map((el) => el.textContent);
      expect(cardTitles).toContain('System Architecture Deep Dive');
      expect(cardTitles).not.toContain('LungVision AI Platform Overview');
    });
  });

  it('syncs initial search and RAG query from ?query= URL parameter', async () => {
    render(
      <MemoryRouter initialEntries={['/documentation?query=Architecture']} future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <DocumentationPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      const cardTitles = screen.getAllByTestId('doc-card-title').map((el) => el.textContent);
      expect(cardTitles).toContain('System Architecture Deep Dive');
      expect(cardTitles).not.toContain('LungVision AI Platform Overview');
    });

    const searchInput = screen.getByPlaceholderText(/Search across all guides/i) as HTMLInputElement;
    expect(searchInput.value).toBe('Architecture');
  });
});
