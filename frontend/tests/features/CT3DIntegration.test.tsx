import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi } from 'vitest';
import * as THREE from 'three';
import { MemoryRouter } from 'react-router-dom';
import {
  applyGradCamVertexColors,
  heatmapIntensityToRgb,
  sampleHeatmapGrid,
} from '@/utils/heatmap3d';
import {
  computeCameraPresetPose,
  createCameraTransitionState,
  formatAnatomicalViewLabel,
  scheduleCameraTransition,
  stepCameraTransition,
} from '@/utils/threeCameraAnimator';
import { HeatmapLegendBadge } from '@/components/common/HeatmapLegendBadge';
import { CTExplorerPage } from '@/features/ct/CTExplorerPage';
import { ctApi } from '@/services/api/ctApi';

vi.mock('@/services/api/ctApi', () => ({
  ctApi: {
    getMetadata: vi.fn(),
    getAnnotations: vi.fn(),
    getMeasurements: vi.fn(),
    getMeshQuality: vi.fn(),
    getSlice: vi.fn(),
    getMeshObj: vi.fn(),
    getDRR: vi.fn(),
    getHuProfile: vi.fn(),
    screenDRRWithAI: vi.fn(),
    generateTrainingSample: vi.fn(),
  },
}));

vi.mock('@/services/api/reconstructionApi', () => ({
  reconstructionApi: {
    getModelInfo: vi.fn().mockResolvedValue({
      success: true,
      loaded: true,
      architecture: 'Statistical Shape Model (Point Distribution Model)',
      num_vertices: 6737,
      num_faces: 13478,
      num_modes: 20,
      total_explained_variance_pct: 100.0,
      modes: [],
      landmarks: [],
      reference_volume_ml: 975.0,
    }),
    deformShape: vi.fn(),
    getTemplateMeshObj: vi.fn(),
    exportReconstructedObj: vi.fn(),
  },
}));

vi.mock('@/features/ct/ThreeMeshCanvas', () => ({
  ThreeMeshCanvas: ({ gradCamHeatmap2d, gradCamDiseaseLabel }: any) => (
    <div data-testid="three-canvas-mock">
      <span>Three.js Mock Canvas</span>
      {gradCamHeatmap2d && <span data-testid="three-gradcam-active">{gradCamDiseaseLabel}</span>}
    </div>
  ),
}));

vi.mock('@/features/xray/SSM3DReconstructionViewer', () => ({
  SSM3DReconstructionViewer: () => <div data-testid="ssm-viewer-mock">SSM Mock Viewer</div>,
}));

describe('3D Heatmap Vertex Projection Utilities', () => {
  it('samples bilinear heatmap grids accurately and preserves horizontal orientation conventions', () => {
    const grid = [
      [1.0, 0.0],
      [0.0, 0.0],
    ];
    expect(sampleHeatmapGrid(grid, 0, 0)).toBeCloseTo(1.0, 4);
    expect(sampleHeatmapGrid(grid, 1, 0)).toBeCloseTo(0.0, 4);
    expect(sampleHeatmapGrid(grid, 0.5, 0.0)).toBeCloseTo(0.5, 4);

    const low = heatmapIntensityToRgb(0.05, [0.2, 0.4, 0.8]);
    expect(low).toEqual([0.2, 0.4, 0.8]);
    const high = heatmapIntensityToRgb(0.95);
    expect(high[0]).toBeGreaterThan(0.9);
  });

  it('applies Grad-CAM vertex colors onto Three.js BufferGeometry honoring flipHorizontal', () => {
    const geo = new THREE.BufferGeometry();
    // Vertex 0: (-10, 0, +10) [Viewer left top when flipHorizontal=false]; Vertex 1: (+10, 0, +10)
    geo.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array([-10, 0, 10, 10, 0, 10]), 3)
    );
    const leftTopHotGrid = [
      [1.0, 0.0],
      [0.0, 0.0],
    ];

    applyGradCamVertexColors(geo, leftTopHotGrid, {
      flipHorizontal: false,
      baseRgb: [0.2, 0.4, 0.8],
    });
    const colorsUnflipped = geo.getAttribute('color') as THREE.BufferAttribute;
    expect(colorsUnflipped.getX(0)).toBeGreaterThan(0.9); // red peak at (-10, z=+10)
    expect(colorsUnflipped.getZ(1)).toBeCloseTo(0.8, 2);  // base blue at (+10, z=+10)

    applyGradCamVertexColors(geo, leftTopHotGrid, {
      flipHorizontal: true,
      baseRgb: [0.2, 0.4, 0.8],
    });
    const colorsFlipped = geo.getAttribute('color') as THREE.BufferAttribute;
    expect(colorsFlipped.getZ(0)).toBeCloseTo(0.8, 2);   // base blue
    expect(colorsFlipped.getX(1)).toBeGreaterThan(0.9); // red peak flipped onto (+10, z=+10)
  });

  it('smoothly interpolates 3D camera presets, labels anatomical views, and renders HeatmapLegendBadge', () => {
    const apPose = computeCameraPresetPose('AP', 400);
    expect(apPose.position.y).toBe(-400);
    expect(formatAnatomicalViewLabel(apPose.position)).toBe('Frontal (AP)');

    const siPose = computeCameraPresetPose('SI', 400);
    expect(siPose.position.z).toBe(400);
    expect(siPose.up.y).toBe(1);
    expect(formatAnatomicalViewLabel(siPose.position)).toBe('Superior (Top)');

    const state = createCameraTransitionState();
    const cam = new THREE.PerspectiveCamera(45, 1, 1, 5000);
    cam.position.set(0, -400, 0);
    cam.up.set(0, 0, 1);
    const mockControls = { target: new THREE.Vector3(0, 0, 0) } as any;

    scheduleCameraTransition(
      state,
      cam,
      mockControls,
      siPose.position,
      siPose.up,
      siPose.target,
      200
    );
    expect(state.active).toBe(true);
    const stillActiveMid = stepCameraTransition(state, cam, mockControls, state.startTime + 100);
    expect(stillActiveMid).toBe(true);
    expect(cam.position.z).toBeGreaterThan(200);
    const stillActiveEnd = stepCameraTransition(state, cam, mockControls, state.startTime + 250);
    expect(stillActiveEnd).toBe(false);
    expect(cam.position.z).toBeCloseTo(400, 3);

    render(<HeatmapLegendBadge diseaseLabel="Pneumothorax" />);
    expect(screen.getByText('Pneumothorax')).toBeInTheDocument();
    expect(screen.getByText('Low')).toBeInTheDocument();
    expect(screen.getByText('High')).toBeInTheDocument();
  });
});

describe('CTExplorerPage 3D CT -> DRR AI & Training Pipeline UI', () => {
  it('renders 6-zone HU profile, runs AI screening on synthesized DRR, and forwards 3D Grad-CAM to ThreeMeshCanvas', async () => {
    vi.mocked(ctApi.getMetadata).mockResolvedValueOnce({
      scan_id: 'demo_thoracic_scan',
      filename: 'demo.mhd',
      dimensions: { x: 128, y: 128, z: 64 },
      spacing_mm: [0.74, 0.74, 1.25],
      origin_mm: [0, 0, 0],
      direction_matrix: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      supported_views: ['axial', 'coronal', 'sagittal'],
      window_presets: { lung: { center: -600, width: 1500 } },
      anatomical_structures: ['lungs', 'left_lung', 'right_lung'],
      labels_present: [0, 3, 4, 5],
      annotation_count: 1,
      geometry_validation: { status: 'PASSED', mismatches: [] },
      disclaimer: 'Research',
    });
    vi.mocked(ctApi.getAnnotations).mockResolvedValueOnce({
      success: true,
      scan_id: 'demo_thoracic_scan',
      total_annotations: 1,
      inside_volume_count: 1,
      annotations: [
        {
          nodule_id: 'nodule_01',
          seriesuid: 'demo',
          coordX_mm: -20,
          coordY_mm: 10,
          coordZ_mm: -100,
          voxel_x: 90,
          voxel_y: 64,
          voxel_z: 32,
          diameter_mm: 7.5,
          inside_volume: true,
        },
      ],
      disclaimer: 'Research',
    });
    vi.mocked(ctApi.getMeasurements).mockResolvedValueOnce({
      scan_id: 'demo_thoracic_scan',
      has_segmentation: true,
      geometry_validation_status: 'PASSED',
      lungs: { left_lung_ml: 40, right_lung_ml: 42, total_lung_volume_ml: 82 },
      airway: { trachea_volume_ml: 2, trachea_voxels: 100 },
      label_audit: [],
      disclaimer: 'Research',
    });
    vi.mocked(ctApi.getMeshQuality).mockResolvedValueOnce({
      scan_id: 'demo_thoracic_scan',
      structure: 'lungs',
      watertight: true,
      euler_number: 2,
      vertex_count: 1000,
      face_count: 2000,
      surface_area_mm2: 12000,
      disclaimer: 'Research',
    });
    vi.mocked(ctApi.getHuProfile).mockResolvedValue({
      success: true,
      scan_id: 'demo_thoracic_scan',
      virtual_pathology: null,
      total_lung_voxels: 12000,
      mean_lung_hu: -850,
      high_attenuation_pct: 1.5,
      emphysema_pct: 0.0,
      zones: [
        {
          zone_id: 'right_lower',
          label: 'Right Lung — Lower',
          lung: 'right',
          region: 'lower',
          voxel_count: 2000,
          mean_hu: -848,
          std_hu: 12,
          p90_hu: -830,
          high_attenuation_pct: 1.2,
          emphysema_pct: 0,
        },
      ],
    });
    vi.mocked(ctApi.getDRR).mockResolvedValue({
      success: true,
      scan_id: 'demo_thoracic_scan',
      view: 'frontal_pa',
      view_name: 'Frontal Posteroanterior (PA)',
      image_base64: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
      dimensions: { width: 128, height: 64 },
      physical_fov_mm: { width_mm: 95, height_mm: 80 },
      geometry: {
        sdd_mm: 1800,
        sod_mm: 1450,
        magnification_factor: 1.241,
        axis_integrated: 'Y',
        detector_pixel_pitch_mm: 0.74,
      },
      attenuation_stats: {
        min_line_integral: 0,
        max_line_integral: 3.1,
        mean_line_integral: 1.2,
      },
      projected_nodules: [
        { nodule_id: 'nodule_01', x_norm: 0.3, y_norm: 0.5, radius_norm: 0.04, diameter_mm: 7.5 },
      ],
      computation_latency_ms: 8.5,
    });
    vi.mocked(ctApi.screenDRRWithAI).mockResolvedValueOnce({
      success: true,
      scan_id: 'demo_thoracic_scan',
      drr: {
        success: true,
        scan_id: 'demo_thoracic_scan',
        view: 'frontal_pa',
        view_name: 'Frontal Posteroanterior (PA)',
        image_base64: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
        dimensions: { width: 128, height: 64 },
        physical_fov_mm: { width_mm: 95, height_mm: 80 },
        geometry: {
          sdd_mm: 1800,
          sod_mm: 1450,
          magnification_factor: 1.241,
          axis_integrated: 'Y',
          detector_pixel_pitch_mm: 0.74,
        },
        attenuation_stats: {
          min_line_integral: 0,
          max_line_integral: 3.1,
          mean_line_integral: 1.2,
        },
        computation_latency_ms: 8.0,
      },
      screening_status: 'abnormal',
      screening_headline: 'Potential thoracic abnormalities detected',
      screening_supporting_text: 'Consensus check',
      evaluated_findings: [
        {
          disease: 'Consolidation',
          positive_votes: 2,
          finding_tier: 'multi_model_agreement',
          status_label: 'AI Finding',
          agreement_text: '2/3 models',
        },
      ],
      active_gradcam: {
        disease: 'Consolidation',
        heatmap_grid: [
          [0.9, 0.2],
          [0.1, 0.0],
        ],
        overlay_base64: 'data:image/jpeg;base64,/9j/',
      },
      model_gradcams: {},
      consensus_matrix: {},
      total_latency_ms: 95.0,
    });

    vi.mocked(ctApi.generateTrainingSample).mockResolvedValueOnce({
      success: true,
      scan_id: 'demo_thoracic_scan',
      sample_id: 'demo_sample_01',
      transform: { rotation_deg: 0, tilt_deg: 0 },
      frontal_drr_base64: 'data:image/png;base64,AAA=',
      lateral_drr_base64: 'data:image/png;base64,BBB=',
      projected_nodules: [],
      target_heatmap_grid: [[0.5]],
      volumetric_targets: { total_lung_volume_ml: 82.0 },
      regional_hu_targets: [],
      generation_latency_ms: 12.0,
    });
    vi.mocked(ctApi.getSlice).mockResolvedValue({
      scan_id: 'demo_thoracic_scan',
      view: 'axial',
      slice_index: 32,
      max_slice_index: 63,
      physical_coordinate_mm: -267.25,
      window_applied: 'lung',
      has_segmentation_overlay: true,
      image_base64: 'data:image/png;base64,CCC=',
      nodules_on_slice: [],
    });

    const origCreateObjectUrl = URL.createObjectURL;
    const origRevokeObjectUrl = URL.revokeObjectURL;
    URL.createObjectURL = vi.fn(() => 'blob:mock-training');
    URL.revokeObjectURL = vi.fn();

    try {
      render(
        <MemoryRouter initialEntries={['/ct-explorer?demo=true']} future={{ v7_relativeSplatPath: true, v7_startTransition: true }}>
          <CTExplorerPage />
        </MemoryRouter>
      );

      await waitFor(() => {
        expect(screen.getByText('Regional Lung HU Density Profile')).toBeInTheDocument();
        expect(screen.getByText('Right Lung — Lower')).toBeInTheDocument();
      });

      fireEvent.click(screen.getByText('DRR Synthesis & 3D Bridge'));

      await waitFor(() => {
        expect(screen.getByText('Screen DRR with AI')).toBeInTheDocument();
        expect(screen.getByText('Export ML Bundle')).toBeInTheDocument();
      });

      fireEvent.click(screen.getByText('Export ML Bundle'));
      await waitFor(() => {
        expect(ctApi.generateTrainingSample).toHaveBeenCalled();
      });

      fireEvent.click(screen.getByText('Screen DRR with AI'));

      await waitFor(() => {
        expect(screen.getByText('CT-to-DRR Multi-Model AI Screening & 3D Attention Bridge')).toBeInTheDocument();
        expect(screen.getByText('Consolidation')).toBeInTheDocument();
      });

      fireEvent.click(screen.getByText('Inspect 3D AI Map on CT Mesh'));

      await waitFor(() => {
        expect(screen.getByTestId('three-gradcam-active')).toHaveTextContent('Consolidation');
      });

      // Return to DRR tab and test click-to-jump nodule crosshair onto MPR slice
      fireEvent.click(screen.getByText('DRR Synthesis & 3D Bridge'));
      const noduleBtn = await screen.findByTitle(/nodule_01 \(7.5 mm\) — Click to open CT MPR slice/i);
      fireEvent.click(noduleBtn);
      await waitFor(() => {
        expect(ctApi.getSlice).toHaveBeenCalled();
      });
    } finally {
      URL.createObjectURL = origCreateObjectUrl;
      URL.revokeObjectURL = origRevokeObjectUrl;
    }
  });
});
