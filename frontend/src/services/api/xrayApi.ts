import { apiClient } from './client';
import {
  XRayBinaryResponse,
  XRayComparisonResponse,
  XRayOrchestrationResponse,
  XRayPredictionResponse,
} from '@/types/xray';

export interface Phase7PredictionResponse {
  status: 'COMPLETED' | 'REJECTED';
  findings?: Record<
    string,
    {
      disease: string;
      probability: number;
      threshold: number;
      is_positive: boolean;
      margin: number;
      confidence_level: 'HIGH' | 'MODERATE' | 'LOW' | 'BORDERLINE';
      clinical_note: string;
    }
  >;
  uncertainty?: {
    overall_confidence: string;
    mean_margin: number;
    borderline_diseases: string[];
    positive_findings: string[];
    recommendation: string;
    recommendation_reason: string;
  };
  quality_report?: {
    status: string;
    can_proceed: boolean;
    metrics: Record<string, any>;
    warnings: string[];
    rejection_reason?: string;
  };
  gradcam?: {
    disease: string;
    target_idx: number;
    overlay_base64: string;
    heatmap_base64: string;
  };
  duration_ms: number;
  model_metadata?: Record<string, any>;
  timestamp?: string;
  error?: string;
}

export const xrayApi = {
  predictMultiLabel: async (
    file: File,
    modelId: string = 'lungvision_phase7_msd121_224_direct',
    operatingPoint?: string,
    imageSource: string = 'unknown',
    generateCam: boolean = false
  ): Promise<XRayPredictionResponse> => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('model_id', modelId);
    formData.append('image_source', imageSource);
    formData.append('generate_cam', generateCam ? 'true' : 'false');
    if (operatingPoint) {
      formData.append('operating_point', operatingPoint);
    }

    const res = await apiClient.post<XRayPredictionResponse>('/api/v1/xray/predict', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return res.data;
  },

  compareModels: async (
    file: File,
    imageSource: string = 'unknown',
    operatingPoint: string = 'operating_point_A_f1_optimal'
  ): Promise<XRayComparisonResponse> => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('image_source', imageSource);
    formData.append('operating_point', operatingPoint);

    const res = await apiClient.post<XRayComparisonResponse>('/api/v1/xray/compare', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return res.data;
  },

  predictPhase7: async (
    file: File,
    operatingPoint: string = 'operating_point_A_f1_optimal',
    generateCam: boolean = false,
    camTargetDisease?: string,
    imageSource: string = 'unknown',
    modelId: string = 'lungvision_phase7_msd121_224_direct'
  ): Promise<Phase7PredictionResponse> => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('model_id', modelId);
    formData.append('image_source', imageSource);
    formData.append('operating_point', operatingPoint);
    formData.append('generate_cam', String(generateCam));
    if (camTargetDisease) {
      formData.append('cam_target_disease', camTargetDisease);
    }

    const res = await apiClient.post<Phase7PredictionResponse>('/api/v1/predictions', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return res.data;
  },

  predictBinary: async (
    file: File,
    modelId: 'original_resnet18' | 'blur_augmented_resnet18' = 'original_resnet18'
  ): Promise<XRayBinaryResponse> => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('model_id', modelId);

    const res = await apiClient.post<XRayBinaryResponse>('/api/v1/xray/predict-binary', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return res.data;
  },

  orchestrateModels: async (
    file: File,
    imageSource: string = 'unknown',
    operatingPoint?: string,
    generateCam: boolean = true,
    camTargetDisease?: string
  ): Promise<XRayOrchestrationResponse> => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('image_source', imageSource);
    if (operatingPoint) {
      formData.append('operating_point', operatingPoint);
    }
    formData.append('generate_cam', String(generateCam));
    if (camTargetDisease) {
      formData.append('cam_target_disease', camTargetDisease);
    }

    const res = await apiClient.post<XRayOrchestrationResponse>('/api/v1/xray/orchestrate', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return res.data;
  },

  generateModelGradCam: async (
    file: File,
    modelId: string,
    targetDisease: string
  ): Promise<{
    success: boolean;
    model_id: string;
    architecture: string;
    target_disease: string;
    gradcam: {
      disease: string;
      target_idx: number;
      model_id?: string;
      target_layer?: string;
      limitation_notice?: string;
      overlay_base64?: string;
      heatmap_base64?: string;
    } | null;
  }> => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('model_id', modelId);
    formData.append('target_disease', targetDisease);

    const res = await apiClient.post('/api/v1/xray/gradcam', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return res.data;
  },

  getDiseaseExplanations: async () => {
    const res = await apiClient.get('/api/v1/xray/explanations');
    return res.data;
  },

  getModelHealth: async () => {
    const res = await apiClient.get('/api/v1/model/health');
    return res.data;
  },

  getModelInfo: async () => {
    const res = await apiClient.get('/api/v1/model/info');
    return res.data;
  },

  authenticateWorkstation: async (userId: string, role: 'patient' | 'clinician' | 'researcher' | 'admin') => {
    const res = await apiClient.post('/api/v1/auth/session', { user_id: userId, role });
    return res.data as {
      access_token: string;
      token_type: string;
      user: { user_id: string; role: string; issued_at: string; expires_at: string };
    };
  },

  listHybridProviders: async (accessToken: string) => {
    const res = await apiClient.get('/api/v1/hybrid/providers', {
      headers: { Authorization: `Bearer ${accessToken}` },
    });
    return res.data;
  },

  createHybridExamination: async (
    file: File,
    accessToken: string,
    options?: {
      imageSource?: string;
      idempotencyKey?: string;
      generateCam?: boolean;
      patientIdentifier?: string;
    }
  ) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('image_source', options?.imageSource || 'unknown');
    formData.append('generate_cam', String(options?.generateCam ?? true));
    if (options?.patientIdentifier) {
      formData.append('patient_identifier', options.patientIdentifier);
    }
    const headers: Record<string, string> = {
      'Content-Type': 'multipart/form-data',
      Authorization: `Bearer ${accessToken}`,
    };
    if (options?.idempotencyKey) {
      headers['Idempotency-Key'] = options.idempotencyKey;
    }
    const res = await apiClient.post('/api/v1/hybrid/examinations', formData, { headers });
    return res.data;
  },
};
