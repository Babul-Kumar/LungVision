import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { XrayPage } from '@/features/xray/XrayPage';
import { xrayApi } from '@/services/api/xrayApi';
import { reconstructionApi } from '@/services/api/reconstructionApi';

vi.mock('@/services/api/xrayApi', () => ({
  xrayApi: {
    orchestrateModels: vi.fn(),
  },
}));

vi.mock('@/services/api/reconstructionApi', () => ({
  reconstructionApi: {
    getModelInfo: vi.fn().mockResolvedValue({
      success: true,
      loaded: true,
      architecture: 'Statistical Shape Model (Point Distribution Model)',
      num_vertices: 7652,
      num_faces: 15296,
      num_modes: 20,
      total_explained_variance_pct: 100.0,
      modes: [],
      landmarks: [],
      reference_volume_ml: 975.45,
    }),
    reconstructPatientSpecific: vi.fn().mockResolvedValue({
      success: true,
      status: 'completed',
      patient_id: 'ANONYMOUS',
      pairing_status: 'SINGLE_VIEW',
      fusion_model_used: 'dual_view_heteroscedastic',
      latency_ms: 42.0,
      predicted_coefficients: [0.2, -0.1],
      volumetry: {
        total_lung_volume_ml: 1090.4,
        left_lung_ml: 505.2,
        right_lung_ml: 585.2,
        symmetry_ratio: 1.15,
      },
      surface_mesh: {
        vertex_count: 7652,
        face_count: 15296,
        landmarks: {},
        vertices: [[0, 0, 0]],
        faces: [[0, 0, 0]],
      },
      comparison_metrics: {
        surface_dice: 0.923,
        assd_mm: 1.62,
        hd95_mm: 4.1,
        volume_error_pct: 1.8,
      },
      uncertainty: {
        mean_uncertainty_mm: 1.2,
        max_uncertainty_mm: 2.5,
        confidence_margin_pct: 95.0,
      },
      disclaimer: 'Research estimate only.',
    }),
    fitReconstruction: vi.fn().mockResolvedValue({
      success: true,
      status: 'converged',
      optimization_latency_ms: 15.0,
      iterations_computed: 20,
      optimal_coefficients: [0.2, -0.1],
      metrics: {
        estimated_dice_score: 0.915,
        estimated_assd_mm: 1.75,
        mean_vertex_uncertainty_mm: 1.25,
        max_vertex_uncertainty_mm: 2.45,
        confidence_margin_pct: 95.0,
      },
      volumetry: {
        total_lung_volume_ml: 1042.5,
        left_lung_ml: 479.5,
        right_lung_ml: 563.0,
        symmetry_ratio: 1.17,
      },
      surface_mesh: {
        vertex_count: 7652,
        face_count: 15296,
        landmarks: {},
        vertices: [[0, 0, 0]],
        faces: [[0, 0, 0]],
      },
      disclaimer: 'Research estimate only.',
    }),
    exportReconstructedObj: vi.fn().mockResolvedValue('# OBJ\nv 0 0 0\n'),
  },
}));

vi.mock('@/features/xray/SSM3DReconstructionViewer', () => ({
  SSM3DReconstructionViewer: ({ gradCamHeatmap2d, gradCamDiseaseLabel }: any) => (
    <div data-testid="ssm-3d-viewer-mock">
      <span>SSM 3D Surface Mesh Viewer</span>
      {gradCamHeatmap2d && (
        <span data-testid="ssm-gradcam-projected">{gradCamDiseaseLabel}</span>
      )}
    </div>
  ),
}));

describe('Unified Chest X-Ray Studio (Option 1 Integration)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    if (typeof URL.createObjectURL === 'undefined') {
      (URL as any).createObjectURL = vi.fn(() => 'blob:mock-xray');
    } else {
      vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:mock-xray');
    }
    if (typeof URL.revokeObjectURL === 'undefined') {
      (URL as any).revokeObjectURL = vi.fn();
    }
  });

  it('integrates 5-model 2D disease screening with inline 3D SSM reconstruction and projected AI Grad-CAM', async () => {
    vi.mocked(xrayApi.orchestrateModels).mockResolvedValueOnce({
      success: true,
      request_id: 'req-opt1-1',
      total_latency_ms: 85.0,
      models_executed: 5,
      models_succeeded: 5,
      models_failed: 0,
      screening_status: 'abnormal',
      screening_headline: 'Potential thoracic abnormalities detected',
      screening_supporting_text: 'Multi-model consensus for Pneumonia',
      evaluated_findings: [
        {
          disease: 'Pneumonia',
          decision: 'positive',
          finding_tier: 'multi_model_agreement',
          status_label: 'AI Finding',
          positive_votes: 3,
          eligible_successful_models: 3,
          agreement_ratio: 1.0,
          agreement_text: '3 of 3 models agree',
          explanation_key: 'Pneumonia',
          contributing_models: {},
        },
      ],
      model_results: {
        lungvision_phase10a_msd121_224_direct: {
          model_id: 'lungvision_phase10a_msd121_224_direct',
          display_name: 'Phase 10A',
          architecture: 'MultiScaleDenseNet121',
          parameters: 8071942,
          status: 'SUCCESS',
          latency_ms: 40,
          model_type: 'MULTILABEL_DISEASE_CLASSIFIER',
          is_consensus_eligible: true,
          supported_diseases: ['Pneumonia'],
          predictions: {},
          raw_probabilities: {},
          thresholds: {},
          gradcam: {
            disease: 'Pneumonia',
            heatmap_grid: [
              [0.85, 0.3],
              [0.2, 0.1],
            ],
            overlay_base64: 'data:image/jpeg;base64,/9j/',
          },
        },
      },
      consensus_matrix: {},
      evaluated_diseases: ['Pneumonia'],
      excluded_capabilities: [],
      summary: { overall_clinical_status: 'Potential Abnormal Pattern' } as any,
      disclaimer: 'Research use only',
    } as any);

    render(
      <MemoryRouter initialEntries={['/xray']} future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
        <Routes>
          <Route path="/xray" element={<XrayPage />} />
        </Routes>
      </MemoryRouter>
    );

    expect(screen.getByText('Chest X-Ray Studio')).toBeInTheDocument();
    expect(screen.getByText('2D Disease Screening')).toBeInTheDocument();
    expect(screen.getByText('3D Lung Surface & AI Map')).toBeInTheDocument();

    // Upload frontal X-ray
    const input = screen.getByTestId('xray-file-input');
    const mockFile = new File(['dummy'], 'chest_pneumonia.png', { type: 'image/png' });
    fireEvent.change(input, { target: { files: [mockFile] } });

    // Run 5-model 2D screening
    fireEvent.click(screen.getByText('Analyze Chest X-ray'));

    await waitFor(() => {
      expect(screen.getByText(/Grad-CAM for/i)).toBeInTheDocument();
    });

    // Click straight from 2D results into unified 3D Lung + AI Heatmap panel
    fireEvent.click(screen.getByText('Open 3D Lung + AI Map'));

    await waitFor(() => {
      expect(reconstructionApi.reconstructPatientSpecific).toHaveBeenCalled();
      expect(screen.getByTestId('ssm-3d-viewer-mock')).toBeInTheDocument();
      expect(screen.getByTestId('ssm-gradcam-projected')).toHaveTextContent('Pneumonia');
      expect(screen.getByText('1090.4 mL')).toBeInTheDocument();
      expect(screen.getByText('92.3%')).toBeInTheDocument();
    });
  });
});
