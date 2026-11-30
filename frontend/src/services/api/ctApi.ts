import { apiClient } from './client';
import {
  CTAnnotationsResponse,
  CTDRRScreenRequest,
  CTDRRScreenResponse,
  CTHUProfileResponse,
  CTMeasurementResponse,
  CTMeshQualityResponse,
  CTMetadataResponse,
  CTSliceResponse,
  CTTrainingSampleRequest,
  CTTrainingSampleResponse,
  CTUploadResponse,
  DRRProjectionResponse,
} from '@/types/ct';

export const ctApi = {
  uploadCT: async (file: File): Promise<CTUploadResponse> => {
    const formData = new FormData();
    formData.append('file', file);

    const res = await apiClient.post<CTUploadResponse>('/api/v1/ct/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return res.data;
  },

  getMetadata: async (scanId: string): Promise<CTMetadataResponse> => {
    const res = await apiClient.get<CTMetadataResponse>(`/api/v1/ct/${scanId}/metadata`);
    return res.data;
  },

  getSlice: async (
    scanId: string,
    view: 'axial' | 'coronal' | 'sagittal' = 'axial',
    sliceIndex = 32,
    window = 'lung',
    overlayMask = true,
    showNodules = true
  ): Promise<CTSliceResponse> => {
    const params = new URLSearchParams({
      view,
      slice_index: sliceIndex.toString(),
      window,
      overlay_mask: overlayMask.toString(),
      show_nodules: showNodules.toString(),
    });

    const res = await apiClient.get<CTSliceResponse>(`/api/v1/ct/${scanId}/slice?${params.toString()}`);
    return res.data;
  },

  getMeshObj: async (
    scanId: string,
    structure = 'lungs',
    step = 2,
    padBoundary = true
  ): Promise<string> => {
    const params = new URLSearchParams({
      structure,
      step: step.toString(),
      pad_boundary: padBoundary.toString(),
    });

    // Important: responseType is text for Wavefront OBJ streams
    const res = await apiClient.get<string>(`/api/v1/ct/${scanId}/mesh?${params.toString()}`, {
      responseType: 'text',
      headers: {
        Accept: 'text/plain',
      },
    });
    return res.data;
  },

  getMeshQuality: async (scanId: string, structure = 'left_lung'): Promise<CTMeshQualityResponse> => {
    const res = await apiClient.get<CTMeshQualityResponse>(
      `/api/v1/ct/${scanId}/mesh/quality?structure=${structure}`
    );
    return res.data;
  },

  getAnnotations: async (scanId: string): Promise<CTAnnotationsResponse> => {
    const res = await apiClient.get<CTAnnotationsResponse>(`/api/v1/ct/${scanId}/annotations`);
    return res.data;
  },

  getMeasurements: async (scanId: string): Promise<CTMeasurementResponse> => {
    const res = await apiClient.get<CTMeasurementResponse>(`/api/v1/ct/${scanId}/measurements`);
    return res.data;
  },

  getSegmentation: async (scanId: string): Promise<{ status: string; disclaimer: string }> => {
    const res = await apiClient.get<{ status: string; disclaimer: string }>(`/api/v1/ct/${scanId}/segmentation`);
    return res.data;
  },

  getDRR: async (
    scanId: string,
    view: 'frontal' | 'lateral' = 'frontal',
    sdd_mm = 1800.0,
    sod_mm = 1450.0,
    overlay_silhouette = false,
    add_noise = false,
    rotation_deg = 0.0,
    tilt_deg = 0.0,
    slab_thickness_pct = 100.0,
    slab_center_pct = 50.0,
    virtual_pathology?: string | null
  ): Promise<DRRProjectionResponse> => {
    const params = new URLSearchParams({
      view,
      sdd_mm: sdd_mm.toString(),
      sod_mm: sod_mm.toString(),
      overlay_silhouette: overlay_silhouette.toString(),
      add_noise: add_noise.toString(),
      rotation_deg: rotation_deg.toString(),
      tilt_deg: tilt_deg.toString(),
      slab_thickness_pct: slab_thickness_pct.toString(),
      slab_center_pct: slab_center_pct.toString(),
    });
    if (virtual_pathology) {
      params.set('virtual_pathology', virtual_pathology);
    }

    const res = await apiClient.get<DRRProjectionResponse>(`/api/v1/ct/${scanId}/drr?${params.toString()}`);
    return res.data;
  },

  getHuProfile: async (
    scanId: string,
    virtual_pathology?: string | null
  ): Promise<CTHUProfileResponse> => {
    const params = new URLSearchParams();
    if (virtual_pathology) params.set('virtual_pathology', virtual_pathology);
    const qs = params.toString();
    const res = await apiClient.get<CTHUProfileResponse>(
      `/api/v1/ct/${scanId}/hu-profile${qs ? `?${qs}` : ''}`
    );
    return res.data;
  },

  screenDRRWithAI: async (
    scanId: string,
    payload: CTDRRScreenRequest
  ): Promise<CTDRRScreenResponse> => {
    const res = await apiClient.post<CTDRRScreenResponse>(`/api/v1/ct/${scanId}/drr/screen`, payload);
    return res.data;
  },

  generateTrainingSample: async (
    scanId: string,
    payload: CTTrainingSampleRequest
  ): Promise<CTTrainingSampleResponse> => {
    const res = await apiClient.post<CTTrainingSampleResponse>(`/api/v1/ct/${scanId}/training-sample`, payload);
    return res.data;
  },

  getInteractiveViewerUrl: (scanId: string): string => {
    const baseUrl = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';
    return `${baseUrl}/api/v1/ct/${scanId}/interactive-viewer`;
  },

  getReferenceMeshObj: async (structure: string = 'lungs'): Promise<string> => {
    const res = await apiClient.get<string>(`/api/v1/ct/reference/mesh?structure=${structure}`, {
      responseType: 'text',
      headers: {
        Accept: 'text/plain',
      },
    });
    return res.data;
  },

  getReferenceModelData: async (): Promise<any> => {
    const res = await apiClient.get<any>('/api/v1/ct/reference/model-data');
    return res.data;
  },

  getReferenceMetrics: async (): Promise<any> => {
    const res = await apiClient.get<any>('/api/v1/ct/reference/metrics');
    return res.data;
  },
};


