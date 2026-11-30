import React, { useState, useRef, useEffect, ChangeEvent, DragEvent } from 'react';
import { useSearchParams, useLocation } from 'react-router-dom';
import { ExaminationProvenance } from '@/types/examination';
import {
  UploadCloud,
  RefreshCw,
  AlertCircle,
  Sparkles,
  ZoomIn,
  ZoomOut,
  Maximize2,
  UserCheck,
  Stethoscope,
  BookOpen,
  HelpCircle,
  Box,
  ChevronDown,
  ChevronUp,
  Cpu,
  Layers,
  ShieldCheck,
} from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { Badge } from '@/components/common/Badge';
import { DisclaimerBanner } from '@/components/common/DisclaimerBanner';
import { xrayApi } from '@/services/api/xrayApi';
import { useHistoryStore } from '@/store/useHistoryStore';
import { useAppStore } from '@/store/useAppStore';
import {
  DiseaseName,
  XRayOrchestrationResponse,
} from '@/types/xray';
import { ConsensusMatrixView } from './components/ConsensusMatrixView';
import { DiseaseExplainabilityModal } from './components/DiseaseExplainabilityModal';
import { MedicalGlossaryModal } from './components/MedicalGlossaryModal';
import { XRay3DLungPanel } from './components/XRay3DLungPanel';

// Model specifications for Advanced Details inspection in Doctor/Researcher mode
interface ModelSpec {
  id: string;
  displayName: string;
  architecture: string;
  parameters: string;
  auroc: string;
  checkpoint: string;
  sha256: string;
  role: string;
  thresholdProfile: string;
  diseases: number;
}

const REGISTERED_MODELS: ModelSpec[] = [
  {
    id: 'lungvision_phase7_msd121_224_direct',
    displayName: 'Phase 7 MultiScale',
    architecture: 'MultiScaleDenseNet121',
    parameters: '8.07M',
    auroc: '0.8197',
    checkpoint: 'msd121_224_weighted_bce_direct.pth',
    sha256: '7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23',
    role: 'Primary Baseline Multi-Label Classifier',
    thresholdProfile: 'balanced_clinical_screening',
    diseases: 6,
  },
  {
    id: 'lungvision_phase10a_msd121_224_direct',
    displayName: 'Phase 10A MultiScale',
    architecture: 'MultiScaleDenseNet121',
    parameters: '8.07M',
    auroc: '0.9522',
    checkpoint: 'phase10A_best.pth',
    sha256: 'cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e',
    role: 'Fine-Tuned Sensitivity Candidate',
    thresholdProfile: 'balanced_clinical_screening',
    diseases: 6,
  },
  {
    id: 'densenet121_nih_6disease',
    displayName: 'DenseNet121 NIH',
    architecture: 'DenseNet121',
    parameters: '6.96M',
    auroc: '0.8206',
    checkpoint: 'densenet121_nih_best.pth',
    sha256: '8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af',
    role: 'Frozen NIH ChestX-ray14 Reference',
    thresholdProfile: 'balanced_clinical_screening',
    diseases: 6,
  },
  {
    id: 'original_resnet18',
    displayName: 'Original ResNet18',
    architecture: 'ResNet-18',
    parameters: '11.18M',
    auroc: '0.9332',
    checkpoint: 'original_resnet18.pth',
    sha256: 'a293bd9e441b2713e62b7de208611bf7cc97676ea1291ce2818ff3a497528b2f',
    role: 'Normal / Abnormal Binary Screener',
    thresholdProfile: 'calibrated_0.1765 (90% Sens)',
    diseases: 1,
  },
  {
    id: 'blur_augmented_resnet18',
    displayName: 'Blur-Augmented ResNet18',
    architecture: 'ResNet-18',
    parameters: '11.18M',
    auroc: '0.9380',
    checkpoint: 'blur_augmented_resnet18.pth',
    sha256: '7d8634454d1ac0dfa2c2dbc8d0b08155512fb52b65c9db5a9171a5b59c7d3f24',
    role: 'Robust Normal / Abnormal Screener',
    thresholdProfile: 'calibrated_0.1879 (Robust)',
    diseases: 1,
  },
];

export const XrayPage: React.FC = () => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageSource, setImageSource] = useState<string>('unknown');
  const [operatingPoint, setOperatingPoint] = useState<string>('balanced_clinical_screening');
  const activeRequestIdRef = useRef<number>(0);

  // Image Viewer Zoom / Pan / Contrast States
  const [zoomScale, setZoomScale] = useState<number>(1.0);
  const [panOffset, setPanOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState<boolean>(false);
  const [isInverted, setIsInverted] = useState<boolean>(false);
  const panStartRef = useRef<{ x: number; y: number; originX: number; originY: number } | null>(null);

  const [isLoading, setIsLoading] = useState(false);
  const [inferenceStep, setInferenceStep] = useState<number>(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [orchestrationResult, setOrchestrationResult] = useState<XRayOrchestrationResponse | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  // Unified 2D + 3D Studio States
  const [rightPanelTab, setRightPanelTab] = useState<'screening' | '3d'>('screening');
  const [frontalDims, setFrontalDims] = useState<{ width: number; height: number } | null>(null);
  const [lateralFile, setLateralFile] = useState<File | null>(null);
  const [lateralPreviewUrl, setLateralPreviewUrl] = useState<string | null>(null);
  const [loadingDemoLateral, setLoadingDemoLateral] = useState(false);
  const [showLateralUploader, setShowLateralUploader] = useState(false);
  const [autoReconstructTrigger, setAutoReconstructTrigger] = useState(0);
  const lateralInputRef = useRef<HTMLInputElement>(null);

  // Advanced Technical Details Collapsible
  const [showAdvancedDetails, setShowAdvancedDetails] = useState(false);

  // Explainability & Glossary Modals
  const [isExplainModalOpen, setIsExplainModalOpen] = useState(false);
  const [isGlossaryModalOpen, setIsGlossaryModalOpen] = useState(false);
  const [selectedExplainDisease, setSelectedExplainDisease] = useState<DiseaseName>('Cardiomegaly');

  // App Store user experience mode
  const { userExperienceMode, setUserExperienceMode } = useAppStore();
  const [loadingSample, setLoadingSample] = useState(false);
  const [provenance, setProvenance] = useState<ExaminationProvenance | null>(null);
  const [searchParams] = useSearchParams();
  const location = useLocation();

  // Restore examination from History or load exported CT-DRRs
  useEffect(() => {
    const state = location.state as {
      restoredItem?: any;
      frontalUrl?: string;
      lateralUrl?: string;
      openTab?: 'screening' | '3d';
    } | null;
    if (!state) return;

    if (state.openTab === '3d') {
      setRightPanelTab('3d');
      setShowLateralUploader(true);
    }

    if (state.restoredItem) {
      setProvenance('RESTORED_EXAMINATION');
      if (state.restoredItem.data?.consensus_matrix) {
        setOrchestrationResult(state.restoredItem.data);
      }
    }

    let cancelled = false;
    const importExportedUrls = async () => {
      if (state.frontalUrl) {
        try {
          const res = await fetch(state.frontalUrl);
          const blob = await res.blob();
          if (!cancelled) {
            const file = new File([blob], 'ct_exported_frontal_drr.png', { type: 'image/png' });
            handleFileSelection(file, true);
            if (state.openTab === '3d') {
              setAutoReconstructTrigger((n) => n + 1);
            }
          }
        } catch (err) {
          console.error('Failed loading exported frontal DRR:', err);
        }
      }
      if (state.lateralUrl) {
        try {
          const res = await fetch(state.lateralUrl);
          const blob = await res.blob();
          if (!cancelled) {
            const file = new File([blob], 'ct_exported_lateral_drr.png', { type: 'image/png' });
            handleLateralSelection(file);
            setShowLateralUploader(true);
          }
        } catch (err) {
          console.error('Failed loading exported lateral DRR:', err);
        }
      }
    };
    if (state.frontalUrl || state.lateralUrl) {
      importExportedUrls();
    }
    return () => {
      cancelled = true;
    };
  }, [location.state]);

  // URL search params sync for reproducible verification and routing
  useEffect(() => {
    const viewParam = searchParams.get('view');
    if (viewParam === 'doctor' || viewParam === 'patient') {
      setUserExperienceMode(viewParam);
    }
    if (searchParams.get('tab') === '3d') {
      setRightPanelTab('3d');
    }
    if (searchParams.get('advanced') === 'true') {
      setShowAdvancedDetails(true);
    }
    if ((searchParams.get('sample') === 'true' || searchParams.get('demo') === 'true' || searchParams.get('analyze') === 'true') && !selectedFile && !loadingSample) {
      loadSampleImage();
    }
  }, [searchParams]);

  // Auto-analyze when requested via URL after sample loaded
  useEffect(() => {
    if (searchParams.get('analyze') === 'true' && selectedFile && !orchestrationResult && !isLoading) {
      runInference();
    }
  }, [selectedFile, searchParams]);

  // Visual simulation for verification of in-progress orchestration state
  const isSimulatedLoading = searchParams.get('loading') === 'true';
  const effectiveLoading = isLoading || isSimulatedLoading;
  const paramStep = searchParams.get('step') ? parseInt(searchParams.get('step')!, 10) : 0;
  const effectiveInferenceStep = inferenceStep > 0 ? inferenceStep : (paramStep > 0 ? paramStep : (isSimulatedLoading ? 3 : 0));

  const fileInputRef = useRef<HTMLInputElement>(null);
  const addHistoryItem = useHistoryStore((state) => state.addHistoryItem);

  const isDoctor = userExperienceMode === 'doctor';
  const isPatient = userExperienceMode === 'patient';

  const loadSampleImage = async () => {
    try {
      setLoadingSample(true);
      setProvenance('DEMO_EXAMINATION');
      const res = await fetch('/samples/sample_frontal.png');
      const blob = await res.blob();
      const file = new File([blob], 'demo_frontal_chest_xray.png', { type: 'image/png' });
      handleFileSelection(file, true);
    } catch (err) {
      console.error('Failed to load sample X-ray:', err);
    } finally {
      setLoadingSample(false);
    }
  };

  const handleExitDemo = () => {
    resetAll();
    setProvenance(null);
  };

  // Revoke object URLs on unmount to prevent memory leaks
  useEffect(() => {
    return () => {
      if (previewUrl && previewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  useEffect(() => {
    return () => {
      if (lateralPreviewUrl && lateralPreviewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(lateralPreviewUrl);
      }
    };
  }, [lateralPreviewUrl]);

  const handleLateralSelection = (file: File) => {
    if (lateralPreviewUrl && lateralPreviewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(lateralPreviewUrl);
    }
    setLateralFile(file);
    setLateralPreviewUrl(URL.createObjectURL(file));
  };

  const clearLateralFile = () => {
    if (lateralPreviewUrl && lateralPreviewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(lateralPreviewUrl);
    }
    setLateralFile(null);
    setLateralPreviewUrl(null);
    if (lateralInputRef.current) lateralInputRef.current.value = '';
  };

  const loadSampleLateral = async () => {
    try {
      setLoadingDemoLateral(true);
      const res = await fetch('/samples/sample_lateral.png');
      const blob = await res.blob();
      const file = new File([blob], 'demo_lateral_chest_xray.png', { type: 'image/png' });
      handleLateralSelection(file);
    } catch (err) {
      console.error('Failed to load sample lateral X-ray:', err);
    } finally {
      setLoadingDemoLateral(false);
    }
  };

  const handleFileSelection = (file: File, isDemo = false) => {
    // Client-side file validation
    const validTypes = ['image/png', 'image/jpeg', 'image/webp'];
    if (!validTypes.includes(file.type)) {
      setErrorMessage(`Unsupported format '${file.type}'. Allowed: PNG, JPEG, WebP.`);
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setErrorMessage('File exceeds maximum size limit of 20 MB.');
      return;
    }

    if (!isDemo) {
      setProvenance('NEW_EXAMINATION');
    }

    activeRequestIdRef.current++;
    setErrorMessage(null);
    setSelectedFile(file);
    setOrchestrationResult(null);
    setZoomScale(1.0);
    setPanOffset({ x: 0, y: 0 });
    setIsInverted(false);

    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl);
    }
    const objectUrl = URL.createObjectURL(file);
    setPreviewUrl(objectUrl);
    if (typeof Image !== 'undefined') {
      const probe = new Image();
      probe.onload = () => setFrontalDims({ width: probe.naturalWidth, height: probe.naturalHeight });
      probe.src = objectUrl;
    }
  };

  const onFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelection(e.target.files[0]);
    }
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  };

  const runInference = async () => {
    if (!selectedFile || isLoading) return;

    const currentRequestId = ++activeRequestIdRef.current;
    setIsLoading(true);
    setInferenceStep(1);
    setErrorMessage(null);

    // Simulate progressive pipeline milestones for responsive feedback
    const stepTimer = setTimeout(() => {
      if (activeRequestIdRef.current === currentRequestId) setInferenceStep(2);
    }, 250);
    const stepTimer2 = setTimeout(() => {
      if (activeRequestIdRef.current === currentRequestId) setInferenceStep(3);
    }, 600);

    try {
      // Execute 5-model orchestration backend pipeline with model-specific Grad-CAM generation
      const result = await xrayApi.orchestrateModels(selectedFile, imageSource, operatingPoint, true);
      if (activeRequestIdRef.current !== currentRequestId) {
        return;
      }
      setInferenceStep(4);
      setOrchestrationResult(result);
      useAppStore
        .getState()
        .addNotification(
          'success',
          `Screening completed across ${result.models_succeeded} models for ${selectedFile.name}`
        );
      if (provenance !== 'DEMO_EXAMINATION') {
        addHistoryItem({
          type: 'xray_multilabel',
          filename: selectedFile.name,
          patientId: 'ANONYMOUS',
          provenance: provenance || 'NEW_EXAMINATION',
          status: 'COMPLETED',
          resultSummary: `${result.screening_headline || result.summary?.overall_clinical_status || 'Screening Complete'} (${result.models_succeeded} models)`,
          data: result,
        });
      }
    } catch (err: any) {
      if (activeRequestIdRef.current === currentRequestId) {
        setErrorMessage(
          err.message || 'Inference execution failed. Ensure backend gateway is running on port 8000.'
        );
      }
    } finally {
      clearTimeout(stepTimer);
      clearTimeout(stepTimer2);
      setIsLoading(false);
      setInferenceStep(0);
    }
  };

  const resetAll = () => {
    activeRequestIdRef.current++;
    setSelectedFile(null);
    setPreviewUrl(null);
    setFrontalDims(null);
    clearLateralFile();
    setOrchestrationResult(null);
    setErrorMessage(null);
    setProvenance(null);
    setRightPanelTab('screening');
    setZoomScale(1.0);
    setPanOffset({ x: 0, y: 0 });
    setIsInverted(false);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const zoomIn = () => setZoomScale((prev) => Math.min(prev + 0.25, 3.0));
  const zoomOut = () =>
    setZoomScale((prev) => {
      const next = Math.max(prev - 0.25, 0.75);
      if (next <= 1.0) setPanOffset({ x: 0, y: 0 });
      return next;
    });
  const zoomReset = () => {
    setZoomScale(1.0);
    setPanOffset({ x: 0, y: 0 });
  };

  const handleXrayWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.deltaY < 0) {
      setZoomScale((prev) => Math.min(prev + 0.15, 3.5));
    } else {
      setZoomScale((prev) => {
        const next = Math.max(prev - 0.15, 0.75);
        if (next <= 1.0) setPanOffset({ x: 0, y: 0 });
        return next;
      });
    }
  };

  const handleXrayPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (zoomScale <= 1.0) return;
    setIsPanning(true);
    panStartRef.current = {
      x: e.clientX,
      y: e.clientY,
      originX: panOffset.x,
      originY: panOffset.y,
    };
  };

  const handleXrayPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isPanning || !panStartRef.current) return;
    const dx = e.clientX - panStartRef.current.x;
    const dy = e.clientY - panStartRef.current.y;
    const limit = Math.max(80, (zoomScale - 1) * 180);
    setPanOffset({
      x: Math.max(-limit, Math.min(limit, panStartRef.current.originX + dx)),
      y: Math.max(-limit, Math.min(limit, panStartRef.current.originY + dy)),
    });
  };

  const stopXrayPan = () => {
    setIsPanning(false);
    panStartRef.current = null;
  };

  const openExplainModal = (disease?: DiseaseName) => {
    if (disease) setSelectedExplainDisease(disease);
    setIsExplainModalOpen(true);
  };

  const activeGradCam = (() => {
    if (!orchestrationResult?.model_results) return null;
    for (const mid of [
      'lungvision_phase10a_msd121_224_direct',
      'lungvision_phase7_msd121_224_direct',
      'densenet121_nih_6disease',
    ]) {
      const cam = orchestrationResult.model_results[mid]?.gradcam;
      if (cam?.heatmap_grid && cam.heatmap_grid.length > 0) {
        return cam;
      }
    }
    return null;
  })();

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-[#e2e8f0] print:hidden">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-amber-900 bg-amber-100 px-2 py-0.5 rounded font-semibold border border-amber-300">
              Chest X-Ray Studio
            </span>
            <span className="text-slate-300">·</span>
            <Badge variant="amber" size="sm">
              5 Neural Architectures · 2D Consensus & 3D SSM
            </Badge>
          </div>
          <h2 className="text-2xl font-bold tracking-tight text-[#201536]">
            2D Chest X-Ray Screening
          </h2>
          <p className="text-xs text-[#74688b] mt-0.5">
            Unified multi-model pathology consensus screening, Grad-CAM explainability & 3D SSM lung reconstruction.
          </p>
        </div>

        {/* Global Toolbar: User Mode Switcher & 3D Lung Studio Switch */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center bg-slate-100 p-1 rounded-xl border border-slate-200 shadow-xs">
            <button
              onClick={() => setUserExperienceMode('patient')}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                isPatient
                  ? 'bg-white text-[#201536] shadow-xs border border-slate-200'
                  : 'text-[#74688b] hover:text-[#201536]'
              }`}
              title="Switch to Patient View"
            >
              <UserCheck className="w-3.5 h-3.5 text-emerald-600" />
              <span>Patient View</span>
            </button>
            <button
              onClick={() => setUserExperienceMode('doctor')}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                isDoctor
                  ? 'bg-gradient-to-r from-amber-500 via-amber-500 to-amber-600 text-white shadow-xs font-bold'
                  : 'text-[#74688b] hover:text-[#201536]'
              }`}
              title="Switch to Doctor / Clinician View"
            >
              <Stethoscope className="w-3.5 h-3.5" />
              <span>Doctor View</span>
            </button>
          </div>

          <button
            type="button"
            onClick={() => setRightPanelTab((prev) => (prev === '3d' ? 'screening' : '3d'))}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-xl border text-xs font-semibold transition-all shadow-xs ${
              rightPanelTab === '3d'
                ? 'bg-amber-500 text-white border-amber-600'
                : 'bg-white border-[#e2e8f0] hover:border-amber-400 text-[#201536] hover:text-amber-800'
            }`}
            title="Switch between 2D Pathology Screening and 3D Lung Surface Reconstruction"
          >
            <Box className={`w-3.5 h-3.5 ${rightPanelTab === '3d' ? 'text-white' : 'text-amber-600'}`} />
            <span className="hidden sm:inline">{rightPanelTab === '3d' ? '2D Screening' : '3D Lung Studio'}</span>
          </button>
        </div>
      </div>

      <div className="print:hidden">
        <DisclaimerBanner compact />
      </div>

      {/* Persistent Provenance Banners */}
      {provenance === 'DEMO_EXAMINATION' && (
        <div className="p-3 bg-amber-50 border border-amber-300 rounded-xl flex items-center justify-between text-xs text-amber-950 shadow-xs print:hidden">
          <div className="flex items-center gap-2.5">
            <span className="px-2 py-0.5 rounded font-mono font-bold bg-amber-200 text-amber-900 border border-amber-400 text-[10px]">
              DEMO DATA
            </span>
            <span>
              This examination is using sample radiograph data. Inference outputs will not be saved to your session history.
            </span>
          </div>
          <button
            onClick={handleExitDemo}
            className="px-2.5 py-1 rounded bg-amber-200 hover:bg-amber-300 text-amber-950 font-semibold text-xs border border-amber-400 transition-colors"
          >
            Exit Demo
          </button>
        </div>
      )}

      {provenance === 'RESTORED_EXAMINATION' && (
        <div className="p-3 bg-indigo-50 border border-indigo-200 rounded-xl flex items-center justify-between text-xs text-indigo-900 shadow-xs print:hidden">
          <div className="flex items-center gap-2.5">
            <span className="px-2 py-0.5 rounded font-mono font-bold bg-indigo-100 text-indigo-800 border border-indigo-300 text-[10px]">
              RESTORED SESSION
            </span>
            <span>
              Viewing previously analyzed examination restored from history.
            </span>
          </div>
          <button
            onClick={handleExitDemo}
            className="px-2.5 py-1 rounded bg-white hover:bg-slate-100 text-slate-700 font-semibold text-xs border border-slate-300 transition-colors"
          >
            Close Session
          </button>
        </div>
      )}

      {/* Main Grid: Upload & Controls (5 Cols) + Results (7 Cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 print:block">
        {/* Left Column (5 Cols): Radiograph Ingestion & Automated Inference Control */}
        <div className="lg:col-span-5 space-y-4 print:hidden">
          <Card
            title="Radiograph Upload"
            subtitle="Frontal thoracic projection & inspection (DICOM-derived PNG, JPEG, or WebP)"
            headerAction={
              selectedFile ? (
                <Badge variant="amber" size="sm">
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                </Badge>
              ) : (
                <button
                  type="button"
                  onClick={loadSampleImage}
                  disabled={loadingSample}
                  className="px-2.5 py-1 rounded-lg bg-amber-100 hover:bg-amber-200 text-amber-900 border border-amber-300 text-[11px] font-semibold transition-all flex items-center gap-1.5 shadow-xs"
                  title="Load demo frontal radiograph"
                >
                  <Sparkles className="w-3 h-3 text-amber-700" />
                  <span>{loadingSample ? 'Loading...' : 'Try Demo X-Ray'}</span>
                </button>
              )
            }
          >
            <input
              type="file"
              ref={fileInputRef}
              onChange={onFileInputChange}
              accept="image/png,image/jpeg,image/webp"
              className="hidden"
              data-testid="xray-file-input"
            />

            {!previewUrl ? (
              <div
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                className={`h-72 border-2 border-dashed rounded-xl flex flex-col items-center justify-center p-6 text-center cursor-pointer transition-all relative overflow-hidden group ${
                  isDragOver
                    ? 'border-amber-500 bg-amber-50/60 scale-[1.01]'
                    : 'border-[#cbd5e1] hover:border-amber-500 hover:bg-amber-50/20'
                }`}
              >
                <div className="w-14 h-14 rounded-2xl bg-amber-50 border border-amber-200 flex items-center justify-center text-amber-700 mb-3 shadow-sm group-hover:scale-105 group-hover:border-amber-400 transition-all z-10">
                  <UploadCloud className="w-7 h-7" />
                </div>
                <p className="text-sm font-semibold text-[#1a082e] z-10 group-hover:text-amber-800 transition-colors">
                  Click or drag X-ray image here
                </p>
                <p className="text-xs text-[#5e4b75] mt-1.5 max-w-xs z-10">
                  Native 224×224 bilinear interpolation · RGB normalized · Max 20 MB
                </p>

                {/* Instant Try Demo Button inside dropzone */}
                <div className="mt-4 pt-3 border-t border-[#e2e8f0] w-full max-w-xs flex items-center justify-center gap-2 z-10">
                  <span className="text-[11px] text-[#5e4b75]">No image on hand?</span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      loadSampleImage();
                    }}
                    disabled={loadingSample}
                    className="px-3 py-1 rounded-lg bg-amber-100 hover:bg-amber-200 text-amber-900 border border-amber-300 text-xs font-semibold transition-all flex items-center gap-1.5 shadow-xs hover:scale-105 active:scale-95"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-amber-700" />
                    <span>{loadingSample ? 'Loading Demo...' : 'Load Sample X-Ray'}</span>
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-3">
                {/* Image Inspection Viewport with Zoom, Drag-Pan & Contrast Invert */}
                <div
                  onWheel={handleXrayWheel}
                  onPointerDown={handleXrayPointerDown}
                  onPointerMove={handleXrayPointerMove}
                  onPointerUp={stopXrayPan}
                  onPointerLeave={stopXrayPan}
                  onDoubleClick={() => {
                    if (zoomScale > 1.05) {
                      zoomReset();
                    } else {
                      setZoomScale(1.75);
                    }
                  }}
                  className={`relative rounded-xl overflow-hidden border border-[#e2e8f0] bg-[#120720] h-80 flex items-center justify-center group select-none shadow-inner ${
                    zoomScale > 1.0 ? (isPanning ? 'cursor-grabbing' : 'cursor-grab') : 'cursor-zoom-in'
                  }`}
                  title="Scroll to zoom · Drag when zoomed to pan · Double-click to toggle 175% inspection"
                >
                  <div className="absolute inset-0 medical-grid-fine opacity-20 pointer-events-none" />
                  <div
                    className="w-full h-full flex items-center justify-center overflow-hidden"
                    style={{
                      transform: `translate3d(${panOffset.x}px, ${panOffset.y}px, 0) scale(${zoomScale})`,
                      filter: isInverted ? 'invert(1)' : 'none',
                      transition: isPanning ? 'none' : 'transform 0.16s cubic-bezier(0.22, 1, 0.36, 1)',
                    }}
                  >
                    <img
                      src={previewUrl}
                      alt="Uploaded X-ray preview"
                      className="max-h-full max-w-full object-contain pointer-events-none"
                    />
                  </div>

                  {/* Zoom & Polarity Toolbar Overlay */}
                  <div
                    onPointerDown={(e) => e.stopPropagation()}
                    onDoubleClick={(e) => e.stopPropagation()}
                    className="absolute bottom-2.5 right-2.5 flex items-center gap-1 bg-white/95 backdrop-blur-md px-2.5 py-1 rounded-lg border border-[#e2e8f0] shadow-md z-20"
                  >
                    <button
                      type="button"
                      onClick={() => setIsInverted((prev) => !prev)}
                      className={`px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold transition-colors ${
                        isInverted
                          ? 'bg-amber-100 text-amber-900 border border-amber-300'
                          : 'text-[#5e4b75] hover:text-[#1a082e]'
                      }`}
                      title="Invert radiograph grayscale"
                      aria-label="Invert radiograph contrast"
                    >
                      {isInverted ? 'INV' : 'STD'}
                    </button>
                    <div className="h-3 w-px bg-slate-200 mx-0.5" />
                    <button
                      type="button"
                      onClick={zoomOut}
                      disabled={zoomScale <= 0.75}
                      className="p-1 text-[#5e4b75] hover:text-[#1a082e] disabled:opacity-30 transition-colors"
                      title="Zoom Out"
                      aria-label="Zoom Out"
                    >
                      <ZoomOut className="w-3.5 h-3.5" />
                    </button>
                    <span className="text-[10px] font-mono tabular-nums text-amber-900 px-1 min-w-[34px] text-center font-bold">
                      {Math.round(zoomScale * 100)}%
                    </span>
                    <button
                      type="button"
                      onClick={zoomIn}
                      disabled={zoomScale >= 3.0}
                      className="p-1 text-[#5e4b75] hover:text-[#1a082e] disabled:opacity-30 transition-colors"
                      title="Zoom In"
                      aria-label="Zoom In"
                    >
                      <ZoomIn className="w-3.5 h-3.5" />
                    </button>
                    <div className="h-3 w-px bg-slate-200 mx-0.5" />
                    <button
                      type="button"
                      onClick={zoomReset}
                      className="p-1 text-[#5e4b75] hover:text-[#1a082e] transition-colors"
                      title="Fit to Screen"
                      aria-label="Fit to Screen"
                    >
                      <Maximize2 className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  <div className="absolute top-2.5 left-2.5 bg-white/95 backdrop-blur-md px-2.5 py-1 rounded-md text-[10px] font-mono text-amber-900 border border-amber-300 flex items-center gap-1.5 z-20 font-semibold shadow-xs">
                    <span className="w-1.5 h-1.5 rounded-full bg-amber-500 animate-pulse" />
                    Frontal Projection
                  </div>

                  {/* Scanning Overlay During Automated Multi-Model Execution */}
                  {effectiveLoading && (
                    <div className="absolute inset-0 z-30 pointer-events-none overflow-hidden rounded-xl">
                      <div className="absolute inset-0 bg-[#1a082e]/45 backdrop-blur-[1px]" />
                      <div className="absolute left-0 right-0 h-1 bg-gradient-to-r from-transparent via-amber-400 to-transparent shadow-[0_0_15px_#f59e0b] animate-laser-sweep" />
                      <div className="absolute inset-x-0 bottom-12 flex justify-center px-4">
                        <div className="bg-white/95 backdrop-blur-md px-3.5 py-2 rounded-xl border border-amber-300 text-xs font-mono text-amber-900 flex items-center gap-2.5 shadow-xl">
                          <RefreshCw className="w-4 h-4 text-amber-600 animate-spin" />
                          <span className="font-semibold">Evaluating with 5 Deep Neural Networks...</span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                {/* File Metadata & Replacement Action */}
                <div className="flex items-center justify-between text-xs text-[#5e4b75] px-1 font-mono">
                  <span className="truncate max-w-[220px] text-[11px] font-medium text-[#1a082e]" title={selectedFile?.name}>
                    {selectedFile?.name}
                  </span>
                  <button
                    onClick={resetAll}
                    className="text-rose-700 hover:text-rose-900 hover:underline font-semibold flex items-center gap-1 transition-colors text-xs"
                  >
                    <RefreshCw className="w-3 h-3" />
                    <span>Replace Image</span>
                  </button>
                </div>
              </div>
            )}

            {/* AUTOMATED INFERENCE STATUS CARD (Replaces manual model cards & dropdowns) */}
            <div className="mt-4 pt-4 border-t border-[#e2e8f0]">
              {isPatient ? (
                /* Patient Mode: Clean, Reassuring Automated Screening Card */
                <div className="p-3.5 rounded-xl bg-amber-50/50 border border-amber-200/80 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <ShieldCheck className="w-4 h-4 text-emerald-600" />
                      <span className="text-xs font-bold text-[#201536]">
                        Automated AI Screening System
                      </span>
                    </div>
                    <Badge variant="emerald" size="sm">Fully Automated</Badge>
                  </div>
                  <p className="text-xs text-[#5e4b75] leading-relaxed">
                    Your radiograph is analyzed automatically by an integrated multi-model consensus system that evaluates thoracic conditions across multiple independent neural networks. No manual configuration required.
                  </p>
                  <div className="grid grid-cols-3 gap-2 pt-1 text-[11px]">
                    <div className="p-2 bg-white rounded-lg border border-slate-200 text-center">
                      <div className="font-bold text-amber-900">6</div>
                      <div className="text-[10px] text-[#74688b]">Conditions</div>
                    </div>
                    <div className="p-2 bg-white rounded-lg border border-slate-200 text-center">
                      <div className="font-bold text-emerald-800">5 Models</div>
                      <div className="text-[10px] text-[#74688b]">Consensus</div>
                    </div>
                    <div className="p-2 bg-white rounded-lg border border-slate-200 text-center">
                      <div className="font-bold text-[#201536]">Plain Text</div>
                      <div className="text-[10px] text-[#74688b]">Summary</div>
                    </div>
                  </div>
                </div>
              ) : (
                /* Doctor Mode: Professional Multi-Model Orchestration Overview */
                <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Layers className="w-4 h-4 text-amber-600" />
                      <span className="text-xs font-bold text-[#201536]">
                        Automated Multi-Model Orchestration Engine
                      </span>
                    </div>
                    <Badge variant="amber" size="sm">5 Models Active</Badge>
                  </div>
                  <p className="text-[11px] text-[#5e4b75] leading-relaxed">
                    Evaluates all 5 registered neural networks simultaneously: Phase 7 MultiScale, Phase 10A MultiScale, DenseNet-121 NIH, and dual ResNet-18 classifiers. Model activations are evaluated independently and synthesized via the capability-driven Consensus Agreement Matrix.
                  </p>
                  <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
                    <span className="px-2 py-0.5 rounded bg-white border border-slate-200 text-slate-700">
                      Phase 7 (8.07M)
                    </span>
                    <span className="px-2 py-0.5 rounded bg-white border border-slate-200 text-slate-700">
                      Phase 10A (8.07M)
                    </span>
                    <span className="px-2 py-0.5 rounded bg-white border border-slate-200 text-slate-700">
                      DenseNet121 (6.96M)
                    </span>
                    <span className="px-2 py-0.5 rounded bg-white border border-slate-200 text-slate-700">
                      ResNet18 (11.18M)
                    </span>
                  </div>
                </div>
              )}
            </div>

            {/* Inference Progress Tracker (Active during execution) */}
            {effectiveLoading && (
              <div className="mt-4 p-3 bg-amber-50/80 border border-amber-300 rounded-xl space-y-2 text-xs">
                <div className="flex items-center justify-between font-semibold text-amber-900">
                  <span className="flex items-center gap-1.5">
                    <RefreshCw className="w-3.5 h-3.5 animate-spin text-amber-600" />
                    Automated Multi-Model Pipeline Running
                  </span>
                  <span className="text-[10px] font-mono text-amber-800">
                    Step {effectiveInferenceStep} of 4
                  </span>
                </div>
                <div className="grid grid-cols-4 gap-1.5 pt-1">
                  <div
                    className={`text-[10px] font-medium py-1 px-1 rounded text-center border ${
                      effectiveInferenceStep >= 1
                        ? 'bg-emerald-100 text-emerald-800 border-emerald-300'
                        : 'bg-slate-100 text-slate-500 border-slate-200'
                    }`}
                  >
                    1. Quality Gate
                  </div>
                  <div
                    className={`text-[10px] font-medium py-1 px-1 rounded text-center border ${
                      effectiveInferenceStep >= 2
                        ? 'bg-emerald-100 text-emerald-800 border-emerald-300'
                        : 'bg-slate-100 text-slate-500 border-slate-200'
                    }`}
                  >
                    2. Normalization
                  </div>
                  <div
                    className={`text-[10px] font-bold py-1 px-1 rounded text-center border ${
                      effectiveInferenceStep === 3
                        ? 'bg-amber-200 text-amber-900 border-amber-400 animate-pulse'
                        : effectiveInferenceStep > 3
                        ? 'bg-emerald-100 text-emerald-800 border-emerald-300'
                        : 'bg-slate-100 text-slate-500 border-slate-200'
                    }`}
                  >
                    3. 5 Networks
                  </div>
                  <div
                    className={`text-[10px] font-medium py-1 px-1 rounded text-center border ${
                      effectiveInferenceStep >= 4
                        ? 'bg-emerald-100 text-emerald-800 border-emerald-300'
                        : 'bg-slate-100 text-slate-500 border-slate-200'
                    }`}
                  >
                    4. Consensus
                  </div>
                </div>
              </div>
            )}

            {/* Clean Primary CTA Button */}
            <div className="mt-5">
              <Button
                variant="primary"
                size="md"
                className="w-full bg-gradient-to-r from-amber-500 via-amber-500 to-amber-600 hover:from-amber-400 hover:to-amber-500 text-white font-bold shadow-md shadow-amber-500/25 transition-all border border-amber-400/40 text-sm py-3"
                onClick={runInference}
                disabled={!selectedFile || effectiveLoading}
                isLoading={effectiveLoading}
              >
                <Sparkles className="w-4 h-4 mr-2 text-white" />
                <span>
                  {effectiveLoading
                    ? 'Analyzing with 5 Neural Networks...'
                    : 'Analyze Chest X-ray'}
                </span>
              </Button>
            </div>

            {errorMessage && (
              <div className="mt-4 p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800 flex items-start gap-2">
                <AlertCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
                <span>{errorMessage}</span>
              </div>
            )}
          </Card>

          {/* Optional Lateral Projection Pairing Card (for 3D SSM) */}
          <div className="border border-[#e2e8f0] bg-white rounded-xl shadow-xs overflow-hidden text-xs">
            <button
              type="button"
              onClick={() => setShowLateralUploader((p) => !p)}
              className="w-full p-3 flex items-center justify-between font-semibold text-[#201536] hover:bg-slate-50 transition-colors"
            >
              <span className="flex items-center gap-2">
                <Box className="w-3.5 h-3.5 text-amber-600" />
                <span>Optional Lateral X-Ray (3D Depth Refinement)</span>
              </span>
              <span className="text-[10px] font-mono text-amber-800">
                {lateralFile ? 'Paired ✓' : showLateralUploader ? 'Hide' : 'Add'}
              </span>
            </button>
            {(showLateralUploader || Boolean(lateralFile)) && (
              <div className="p-3 border-t border-[#e2e8f0] bg-slate-50/60 space-y-2">
                <input
                  type="file"
                  ref={lateralInputRef}
                  onChange={(e) => {
                    if (e.target.files?.[0]) handleLateralSelection(e.target.files[0]);
                  }}
                  accept="image/png,image/jpeg,image/webp"
                  className="hidden"
                />
                {lateralPreviewUrl ? (
                  <div className="flex items-center justify-between gap-2 bg-white p-2 rounded-lg border border-[#e2e8f0]">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <img src={lateralPreviewUrl} alt="Lateral X-ray preview" className="w-10 h-10 rounded object-cover bg-slate-900" />
                      <span className="font-mono text-[11px] truncate text-[#201536]">{lateralFile?.name}</span>
                    </div>
                    <button type="button" onClick={clearLateralFile} className="text-rose-700 font-semibold hover:underline">
                      Remove
                    </button>
                  </div>
                ) : (
                  <div className="flex items-center gap-2">
                    <Button variant="outline" size="sm" onClick={() => lateralInputRef.current?.click()} className="flex-1 text-xs">
                      <UploadCloud className="w-3.5 h-3.5 mr-1.5 text-amber-600" />
                      <span>Upload Lateral</span>
                    </Button>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={loadSampleLateral}
                      disabled={loadingDemoLateral}
                      isLoading={loadingDemoLateral}
                      className="text-xs border-amber-300 bg-amber-50 text-amber-900"
                    >
                      <Sparkles className="w-3 h-3 mr-1" />
                      <span>Demo Lateral</span>
                    </Button>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Quick Help Links */}
          <div className="grid grid-cols-2 gap-2 text-xs">
            <button
              onClick={() => openExplainModal()}
              className="p-2.5 rounded-xl bg-white border border-[#e2e8f0] hover:border-amber-400 text-left transition-all shadow-xs"
            >
              <div className="flex items-center gap-1.5 text-amber-700 font-semibold">
                <BookOpen className="w-3.5 h-3.5" />
                <span>Clinical Guide</span>
              </div>
              <p className="text-[10px] text-[#74688b] mt-0.5">
                Pathologies & thresholds
              </p>
            </button>

            <button
              onClick={() => setIsGlossaryModalOpen(true)}
              className="p-2.5 rounded-xl bg-white border border-[#e2e8f0] hover:border-amber-400 text-left transition-all shadow-xs"
            >
              <div className="flex items-center gap-1.5 text-[#201536] font-semibold">
                <HelpCircle className="w-3.5 h-3.5 text-amber-600" />
                <span>Medical Glossary</span>
              </div>
              <p className="text-[10px] text-[#74688b] mt-0.5">
                AUROC, Consensus metrics
              </p>
            </button>
          </div>

          {/* ADVANCED MODEL & INFERENCE DETAILS ACCORDION
              - Visible only in Doctor/Researcher mode (isDoctor)
              - Hidden entirely in Patient mode (isPatient)
              - Default state: Collapsed/hidden
          */}
          {isDoctor && (
            <div className="border border-[#e2e8f0] bg-white rounded-xl shadow-xs overflow-hidden">
              <button
                type="button"
                onClick={() => setShowAdvancedDetails(!showAdvancedDetails)}
                className="w-full p-3.5 flex items-center justify-between text-xs text-[#201536] font-semibold hover:bg-slate-50 transition-colors"
              >
                <div className="flex items-center gap-2">
                  <Cpu className="w-4 h-4 text-amber-600" />
                  <span>Advanced Model & Inference Details</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[10px] font-mono text-[#74688b]">
                    {showAdvancedDetails ? 'Hide' : 'Inspect 5 Models'}
                  </span>
                  {showAdvancedDetails ? (
                    <ChevronUp className="w-4 h-4 text-[#74688b]" />
                  ) : (
                    <ChevronDown className="w-4 h-4 text-[#74688b]" />
                  )}
                </div>
              </button>

              {showAdvancedDetails && (
                <div className="p-4 border-t border-[#e2e8f0] bg-[#f8fafc] space-y-4 text-xs">
                  {/* Section A: Registered Model Inventory */}
                  <div>
                    <div className="flex items-center justify-between mb-2">
                      <span className="text-[11px] font-bold uppercase tracking-wider text-[#74688b]">
                        Active Neural Architectures (5 Models)
                      </span>
                      <span className="text-[10px] font-mono text-emerald-700 font-semibold">
                        All Models Verified
                      </span>
                    </div>

                    <div className="space-y-2">
                      {REGISTERED_MODELS.map((model) => (
                        <div
                          key={model.id}
                          className="p-2.5 rounded-lg border border-slate-200 bg-white space-y-1"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-bold text-[#201536]">{model.displayName}</span>
                            <span className="text-[10px] font-mono text-amber-800 font-semibold">
                              AUROC: {model.auroc}
                            </span>
                          </div>
                          <div className="text-[10px] text-[#5e4b75] flex items-center justify-between">
                            <span>{model.architecture} · {model.parameters} params</span>
                            <span className="font-mono text-slate-500">{model.diseases} {model.diseases === 1 ? 'Class' : 'Diseases'}</span>
                          </div>
                          <div className="text-[9px] font-mono text-slate-400 truncate pt-0.5 border-t border-slate-100">
                            SHA: {model.sha256.slice(0, 24)}...
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Section B: Operating Profiles & Preprocessing Details */}
                  <div className="pt-2 border-t border-slate-200 space-y-2">
                    <span className="text-[11px] font-bold uppercase tracking-wider text-[#74688b] block">
                      Automated Preprocessing & Calibration
                    </span>
                    <div className="space-y-1.5 text-[11px] font-mono text-[#5e4b75]">
                      <div className="flex justify-between">
                        <span>Input Resolution:</span>
                        <span className="text-[#201536]">224 × 224 (Bilinear)</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Normalization:</span>
                        <span className="text-[#201536]">ImageNet (μ=[0.485,0.456,0.406])</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Decision Profiles:</span>
                        <span className="text-amber-800 font-semibold">Calibrated Balanced Screening</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Consensus Rule:</span>
                        <span className="text-[#201536]">≥ 66% Agreement = Primary</span>
                      </div>
                    </div>
                  </div>

                  {/* Section C: Optional Validation Context & Operating Profile Selection */}
                  <div className="pt-2 border-t border-slate-200 space-y-3">
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <label className="text-[10px] font-semibold text-[#5e4b75] uppercase tracking-wider">
                          Benchmark Validation Context:
                        </label>
                        <span className="text-[10px] font-mono text-slate-600">
                          {imageSource === 'unknown' ? 'Unvalidated Reference' : 'Cohort Validated'}
                        </span>
                      </div>
                      <select
                        value={imageSource}
                        onChange={(e) => {
                          setImageSource(e.target.value);
                          setOrchestrationResult(null);
                        }}
                        className="w-full text-xs font-mono bg-white border border-[#cbd5e1] rounded-lg px-2.5 py-1.5 text-[#1a082e] focus:outline-none focus:ring-1 focus:ring-amber-500 shadow-xs"
                      >
                        <option value="unknown">Unknown / Arbitrary Upload (Unvalidated Reference)</option>
                        <option value="nih_chestxray14">NIH ChestX-ray14 Validation Set (PA Projection)</option>
                        <option value="stanford_chexpert">Stanford CheXpert Cohort (AP/PA Projection)</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <label className="text-[10px] font-semibold text-[#5e4b75] uppercase tracking-wider">
                          Decision Threshold Profile:
                        </label>
                        <span className="text-[10px] font-mono text-amber-800">
                          {operatingPoint}
                        </span>
                      </div>
                      <select
                        value={operatingPoint}
                        onChange={(e) => {
                          setOperatingPoint(e.target.value);
                          setOrchestrationResult(null);
                        }}
                        className="w-full text-xs font-mono bg-white border border-[#cbd5e1] rounded-lg px-2.5 py-1.5 text-[#1a082e] focus:outline-none focus:ring-1 focus:ring-amber-500 shadow-xs"
                      >
                        <option value="balanced_clinical_screening">
                          Balanced Clinical Screening (Calibrated 3-Model — Recommended)
                        </option>
                        <option value="operating_point_A_f1_optimal">
                          Operating Point A: Conservative High-Specificity (F1-Optimal)
                        </option>
                        <option value="operating_point_B_balanced_youden">
                          Operating Point B: High Sensitivity Screening (Youden / Balanced)
                        </option>
                        <option value="operating_point_C_high_sensitivity">
                          Operating Point C: Acute Rule-Out Screening (Max Sensitivity)
                        </option>
                      </select>
                    </div>
                  </div>

                  {/* Section D: Execution Telemetry (When Available) */}
                  {orchestrationResult && (
                    <div className="pt-2 border-t border-slate-200 space-y-1.5">
                      <span className="text-[11px] font-bold uppercase tracking-wider text-[#74688b] block">
                        Recent Execution Telemetry
                      </span>
                      <div className="p-2.5 rounded-lg bg-emerald-50/60 border border-emerald-200 text-[11px] font-mono space-y-1 text-emerald-900">
                        <div className="flex justify-between">
                          <span>Total Latency:</span>
                          <span className="font-bold">{orchestrationResult.total_latency_ms.toFixed(1)} ms</span>
                        </div>
                        <div className="flex justify-between">
                          <span>Models Evaluated:</span>
                          <span>{orchestrationResult.models_succeeded} of {orchestrationResult.models_executed}</span>
                        </div>
                        <div className="flex justify-between">
                          <span>Agreement Status:</span>
                          <span className="truncate max-w-[200px]">{orchestrationResult.summary.overall_clinical_status}</span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right Column (7 Cols): Unified 2D Consensus Screening & 3D Lung SSM Panel */}
        <div className="lg:col-span-7 space-y-4 print:w-full">
          <div className="flex flex-wrap items-center justify-between gap-2 bg-white border border-[#e2e8f0] rounded-xl p-1.5 shadow-xs print:hidden">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setRightPanelTab('screening')}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  rightPanelTab === 'screening'
                    ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white shadow-xs'
                    : 'text-[#5e4b75] hover:text-[#201536] hover:bg-slate-100'
                }`}
              >
                <Layers className="w-3.5 h-3.5" />
                <span>2D Disease Screening</span>
              </button>
              <button
                type="button"
                onClick={() => setRightPanelTab('3d')}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  rightPanelTab === '3d'
                    ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white shadow-xs'
                    : 'text-[#5e4b75] hover:text-[#201536] hover:bg-slate-100'
                }`}
              >
                <Box className="w-3.5 h-3.5" />
                <span>3D Lung Surface & AI Map</span>
                {activeGradCam && (
                  <span className="ml-1 px-1.5 py-0.2 rounded-full bg-rose-100 text-rose-800 text-[10px] font-mono">
                    CAM Ready
                  </span>
                )}
              </button>
            </div>
            {rightPanelTab === 'screening' && selectedFile && (
              <button
                type="button"
                onClick={() => {
                  setRightPanelTab('3d');
                  setAutoReconstructTrigger((n) => n + 1);
                }}
                className="text-[11px] font-mono text-amber-800 hover:underline px-2"
              >
                Synthesize 3D Lung + AI Heatmap →
              </button>
            )}
          </div>

          {rightPanelTab === '3d' ? (
            <XRay3DLungPanel
              frontalFile={selectedFile}
              frontalDimensions={frontalDims}
              lateralFile={lateralFile}
              lateralPreviewUrl={lateralPreviewUrl}
              onSelectLateral={handleLateralSelection}
              onClearLateral={clearLateralFile}
              onLoadDemoLateral={loadSampleLateral}
              loadingDemoLateral={loadingDemoLateral}
              gradCamHeatmap2d={activeGradCam?.heatmap_grid || null}
              gradCamDiseaseLabel={activeGradCam?.disease || null}
              provenance={provenance}
              autoReconstructTrigger={autoReconstructTrigger}
            />
          ) : orchestrationResult ? (
            <div className="space-y-4">
              <ConsensusMatrixView
                result={orchestrationResult}
                fileName={selectedFile?.name ?? 'radiograph.png'}
                sourceFile={selectedFile}
                sourcePreviewUrl={previewUrl}
                initialAdvancedExpanded={searchParams.get('advanced') === 'true'}
                onOpenGlossary={() => setIsGlossaryModalOpen(true)}
                onOpenExplain={(d: string) => {
                  const diseaseNames: string[] = [
                    'Cardiomegaly',
                    'Edema',
                    'Consolidation',
                    'Pneumonia',
                    'Atelectasis',
                    'Pneumothorax',
                  ];
                  if (diseaseNames.includes(d)) {
                    openExplainModal(d as DiseaseName);
                  } else {
                    openExplainModal('Cardiomegaly');
                  }
                }}
              />
              {activeGradCam && (
                <div className="p-3 rounded-xl bg-rose-50/70 border border-rose-200 flex items-center justify-between text-xs print:hidden">
                  <span className="text-[#201536] font-medium">
                    Grad-CAM for <strong>{activeGradCam.disease}</strong> is ready to view on the 3D reconstructed lung mesh.
                  </span>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => {
                      setRightPanelTab('3d');
                      setAutoReconstructTrigger((n) => n + 1);
                    }}
                    className="border-rose-300 text-rose-800 bg-white hover:bg-rose-100 shrink-0"
                  >
                    <Box className="w-3.5 h-3.5 mr-1.5" />
                    <span>Open 3D Lung + AI Map</span>
                  </Button>
                </div>
              )}
            </div>
          ) : effectiveLoading ? (
            <Card className="bg-white p-8 space-y-5 animate-panel-enter">
              <div className="flex items-center justify-between border-b border-[#e2e8f0] pb-4">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-xl bg-amber-50 border border-amber-200 flex items-center justify-center text-amber-600">
                    <RefreshCw className="w-5 h-5 animate-spin" />
                  </div>
                  <div>
                    <h3 className="text-base font-bold text-[#201536]">
                      Running 5-Model Consensus Pipeline
                    </h3>
                    <p className="text-xs text-[#74688b]">
                      Evaluating multi-scale features, NIH thresholds, and Grad-CAM heatmaps...
                    </p>
                  </div>
                </div>
                <Badge variant="amber" size="sm">
                  Step {effectiveInferenceStep} / 4
                </Badge>
              </div>
              <div className="space-y-3">
                <div className="h-14 rounded-xl skeleton-shimmer" />
                <div className="h-14 rounded-xl skeleton-shimmer" />
                <div className="h-14 rounded-xl skeleton-shimmer" />
              </div>
            </Card>
          ) : (
            <Card className="bg-white text-center py-14">
              <div className="max-w-md mx-auto space-y-3.5">
                <div className="w-14 h-14 rounded-2xl bg-amber-50 text-amber-600 flex items-center justify-center mx-auto border border-amber-200 shadow-xs">
                  <Layers className="w-7 h-7" />
                </div>
                <h3 className="text-lg font-bold text-[#201536]">
                  {isPatient ? 'AI Radiograph Screening Ready' : 'Multi-Model Consensus Ready'}
                </h3>
                <p className="text-xs text-[#74688b] leading-relaxed">
                  {isPatient
                    ? 'Upload or select a frontal chest radiograph on the left and click "Analyze Chest X-ray" to generate an easy-to-understand health summary.'
                    : 'Upload or select a chest radiograph and click "Analyze Chest X-ray". The automated orchestrator will evaluate the image across all 5 registered models and compute the multi-model consensus matrix.'}
                </p>

                <div className="pt-2 flex justify-center">
                  <button
                    type="button"
                    onClick={loadSampleImage}
                    disabled={loadingSample}
                    className="px-3.5 py-1.5 rounded-xl bg-amber-100 hover:bg-amber-200 text-amber-900 border border-amber-300 text-xs font-semibold transition-all flex items-center gap-2 shadow-xs"
                  >
                    <Sparkles className="w-3.5 h-3.5 text-amber-700" />
                    <span>{loadingSample ? 'Loading Demo Image...' : 'Try With Demo Radiograph'}</span>
                  </button>
                </div>
              </div>
            </Card>
          )}
        </div>
      </div>

      {/* Disease Explainability Modal */}
      <DiseaseExplainabilityModal
        isOpen={isExplainModalOpen}
        onClose={() => setIsExplainModalOpen(false)}
        initialDisease={selectedExplainDisease}
      />

      {/* Medical Glossary Modal */}
      <MedicalGlossaryModal
        isOpen={isGlossaryModalOpen}
        onClose={() => setIsGlossaryModalOpen(false)}
      />
    </div>
  );
};
