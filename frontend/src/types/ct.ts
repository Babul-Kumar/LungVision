/**
 * 3D CT Exploration schemas matching backend/app/schemas/ct.py
 */

export interface CTDimensions {
  x: number;
  y: number;
  z: number;
}

export interface WindowPreset {
  center: number;
  width: number;
}

export interface GeometryValidationStatus {
  status: 'PASSED' | 'FAILED';
  mismatches: string[];
}

export interface CTMetadataResponse {
  scan_id: string;
  filename: string;
  dimensions: CTDimensions;
  spacing_mm: [number, number, number];
  origin_mm: [number, number, number];
  direction_matrix: number[][];
  supported_views: string[];
  window_presets: Record<string, WindowPreset>;
  anatomical_structures: string[];
  labels_present: number[];
  annotation_count: number;
  geometry_validation: GeometryValidationStatus;
  disclaimer: string;
}

export interface NoduleOnSlice {
  nodule_id: string;
  coordX_mm: number;
  coordY_mm: number;
  coordZ_mm: number;
  voxel_x: number;
  voxel_y: number;
  voxel_z: number;
  diameter_mm: number;
  distance_to_plane_mm: number;
}

export interface CTSliceResponse {
  scan_id: string;
  view: 'axial' | 'coronal' | 'sagittal';
  slice_index: number;
  max_slice_index: number;
  physical_coordinate_mm: number;
  window_applied: string;
  has_segmentation_overlay: boolean;
  image_base64: string;
  nodules_on_slice: NoduleOnSlice[];
}

export interface CTAnnotationItem {
  nodule_id: string;
  seriesuid: string;
  coordX_mm: number;
  coordY_mm: number;
  coordZ_mm: number;
  voxel_x: number;
  voxel_y: number;
  voxel_z: number;
  diameter_mm: number;
  inside_volume: boolean;
  center_label?: number | null;
}

export interface CTAnnotationsResponse {
  success: boolean;
  scan_id: string;
  seriesuid?: string;
  total_annotations: number;
  inside_volume_count: number;
  annotations: CTAnnotationItem[];
  disclaimer: string;
}

export interface CTMeshQualityResponse {
  scan_id: string;
  structure: string;
  watertight: boolean;
  euler_number: number;
  winding_consistent?: boolean;
  is_winding_consistent?: boolean;
  vertex_count: number;
  face_count: number;
  degenerate_faces?: number;
  degenerate_face_count?: number;
  surface_area_mm2: number;
  mesh_volume_ml?: number | null;
  voxel_volume_ml?: number | null;
  volume_difference_pct?: number | null;
  volume_discrepancy_percent?: number | null;
  signed_volume_ml?: number | null;
  signed_volume_positive?: boolean;
  boundary_edges?: number;
  non_manifold_edges?: number;
  granular_statuses?: Record<string, { status: string; label: string; evidence: string }>;
  disclaimer: string;
}

export interface VolumeBalance {
  absolute_difference_ml: number;
  relative_difference_pct: number;
}

export interface LungVolumes {
  left_lung_ml: number;
  left_lung_voxels?: number;
  right_lung_ml: number;
  right_lung_voxels?: number;
  total_lung_volume_ml: number;
  total_lung_voxels?: number;
  volume_balance?: VolumeBalance;
  trachea_airway_ml?: number;
  lung_symmetry_ratio?: number;
}

export interface AirwayVolumes {
  trachea_volume_ml: number;
  trachea_voxels: number;
}

export interface LabelAuditItem {
  label: number;
  name: string;
  voxel_count: number;
  volume_mm3: number;
  volume_ml: number;
  percentage_of_scan: number;
}

export interface CTMeasurementResponse {
  scan_id: string;
  has_segmentation: boolean;
  geometry_validation_status: string;
  geometry_mismatches?: string[];
  voxel_spacing_mm?: number[];
  physical_voxel_volume_mm3?: number;
  voxel_volume_mm3?: number;
  lungs: LungVolumes;
  airway?: AirwayVolumes;
  label_audit: LabelAuditItem[];
  disclaimer: string;
}

export interface CTUploadResponse {
  success: boolean;
  scan_id: string;
  filename: string;
  size_bytes: number;
  status: string;
  message: string;
}

export interface ProjectedNoduleTarget {
  nodule_id: string;
  x_norm: number;
  y_norm: number;
  radius_norm: number;
  diameter_mm: number;
  depth_voxel?: number;
}

export interface DRRProjectionResponse {
  success: boolean;
  scan_id: string;
  view: string;
  view_name: string;
  image_base64: string;
  mask_overlay_base64?: string | null;
  dimensions: {
    width: number;
    height: number;
  };
  physical_fov_mm: {
    width_mm: number;
    height_mm: number;
  };
  geometry: {
    sdd_mm: number;
    sod_mm: number;
    magnification_factor: number;
    axis_integrated: string;
    detector_pixel_pitch_mm: number;
  };
  attenuation_stats: {
    min_line_integral: number;
    max_line_integral: number;
    mean_line_integral: number;
  };
  rotation_deg?: number;
  tilt_deg?: number;
  slab_thickness_pct?: number;
  slab_center_pct?: number;
  virtual_pathology?: string | null;
  projected_nodules?: ProjectedNoduleTarget[];
  target_heatmap_grid?: number[][] | null;
  computation_latency_ms: number;
  disclaimer?: string;
}

export interface CTZoneHUStats {
  zone_id: string;
  label: string;
  lung: 'left' | 'right' | string;
  region: 'upper' | 'middle' | 'lower' | string;
  voxel_count: number;
  mean_hu: number;
  std_hu: number;
  p90_hu: number;
  high_attenuation_pct: number;
  emphysema_pct: number;
}

export interface CTHUProfileResponse {
  success: boolean;
  scan_id: string;
  virtual_pathology?: string | null;
  total_lung_voxels: number;
  mean_lung_hu: number;
  high_attenuation_pct: number;
  emphysema_pct: number;
  zones: CTZoneHUStats[];
  disclaimer?: string;
}

export interface CTDRRScreenRequest {
  sdd_mm?: number;
  sod_mm?: number;
  rotation_deg?: number;
  tilt_deg?: number;
  slab_thickness_pct?: number;
  slab_center_pct?: number;
  add_noise?: boolean;
  virtual_pathology?: string | null;
  operating_point?: string;
  cam_target_disease?: string;
}

export interface CTDRRScreenResponse {
  success: boolean;
  scan_id: string;
  drr: DRRProjectionResponse;
  screening_status: string;
  screening_headline: string;
  screening_supporting_text: string;
  evaluated_findings: Array<Record<string, any>>;
  active_gradcam?: {
    disease?: string;
    model_id?: string;
    target_layer?: string;
    limitation_notice?: string;
    heatmap_grid?: number[][];
    overlay_base64?: string;
    heatmap_base64?: string;
  } | null;
  model_gradcams: Record<string, Record<string, any>>;
  consensus_matrix: Record<string, Record<string, any>>;
  regional_hu?: CTHUProfileResponse | null;
  total_latency_ms: number;
  disclaimer?: string;
}

export interface CTTrainingSampleRequest {
  rotation_deg?: number;
  tilt_deg?: number;
  add_noise?: boolean;
  virtual_pathology?: string | null;
}

export interface CTTrainingSampleResponse {
  success: boolean;
  scan_id: string;
  sample_id: string;
  transform: Record<string, any>;
  frontal_drr_base64: string;
  lateral_drr_base64: string;
  frontal_mask_base64?: string | null;
  lateral_mask_base64?: string | null;
  projected_nodules: ProjectedNoduleTarget[];
  target_heatmap_grid: number[][];
  volumetric_targets: Record<string, any>;
  regional_hu_targets: CTZoneHUStats[];
  generation_latency_ms: number;
}


