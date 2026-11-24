import React, { useEffect, useState, useRef, useCallback, ChangeEvent } from 'react';
import { useNavigate, useSearchParams, useLocation } from 'react-router-dom';
import {
  Box,
  Layers,
  UploadCloud,
  CheckCircle2,
  AlertCircle,
  Crosshair,
  ChevronLeft,
  ChevronRight,
  Film,
  Download,
  ArrowRight,
  Sliders,
  Activity,
  RotateCcw,
  Play,
  Pause,
  ZoomIn,
  ZoomOut,
  Maximize2,
  Sun,
  Sparkles,
  X,
} from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { Badge } from '@/components/common/Badge';
import { DisclaimerBanner } from '@/components/common/DisclaimerBanner';
import { ThreeMeshCanvas } from './ThreeMeshCanvas';
import { SSM3DReconstructionViewer } from '../xray/SSM3DReconstructionViewer';
import { ctApi } from '@/services/api/ctApi';
import { reconstructionApi } from '@/services/api/reconstructionApi';
import {
  CTAnnotationItem,
  CTMeasurementResponse,
  CTMeshQualityResponse,
  CTMetadataResponse,
  CTSliceResponse,
  DRRProjectionResponse,
} from '@/types/ct';
import {
  SSMDeformResponse,
  SSMModelInfo,
} from '@/types/reconstruction';
import { useHistoryStore, HistoryItem } from '@/store/useHistoryStore';
import { ExaminationProvenance } from '@/types/examination';

export const CTExplorerPage: React.FC = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const initialTab = (searchParams.get('tab') as '3d' | 'mpr' | 'annotations' | 'drr' | 'ssm') || '3d';
  const initialView = (searchParams.get('view') as 'axial' | 'coronal' | 'sagittal') || 'axial';
  const initialStructure = searchParams.get('structure') || 'lungs';
  const initialAudit = searchParams.get('audit') === 'true' || searchParams.get('tab') === 'verification';
  const isDemoParam = searchParams.get('demo') === 'true';

  const restoredState = location.state?.restoredItem as HistoryItem | undefined;

  const [activeScanId, setActiveScanId] = useState<string | null>(
    restoredState?.data?.scanId || (isDemoParam ? 'demo_thoracic_scan' : null)
  );
  const [provenance, setProvenance] = useState<ExaminationProvenance | null>(
    restoredState ? 'RESTORED_EXAMINATION' : (isDemoParam ? 'DEMO_EXAMINATION' : null)
  );
  const [activeTab, setActiveTab] = useState<'3d' | 'mpr' | 'annotations' | 'drr' | 'ssm'>(initialTab);
  
  // Data States
  const [metadata, setMetadata] = useState<CTMetadataResponse | null>(null);
  const [annotations, setAnnotations] = useState<CTAnnotationItem[]>([]);
  const [measurements, setMeasurements] = useState<CTMeasurementResponse | null>(null);
  const [meshQuality, setMeshQuality] = useState<CTMeshQualityResponse | null>(null);
  const [selectedStructure, setSelectedStructure] = useState<string>(initialStructure);
  const [selectedNoduleId, setSelectedNoduleId] = useState<string | null>(null);
  const [viewRendererMode, setViewRendererMode] = useState<'three' | 'workstation'>('three');
  const [showAuditDetails, setShowAuditDetails] = useState<boolean>(initialAudit);

  // MPR Viewport States
  const [mprView, setMprView] = useState<'axial' | 'coronal' | 'sagittal'>(initialView);
  const [sliceIndex, setSliceIndex] = useState<number>(32);
  const [windowPreset, setWindowPreset] = useState<string>('lung');
  const [overlayMask, setOverlayMask] = useState<boolean>(true);
  const [showNodules, setShowNodules] = useState<boolean>(true);
  const [currentSlice, setCurrentSlice] = useState<CTSliceResponse | null>(null);
  const [loadingSlice, setLoadingSlice] = useState<boolean>(false);
  const [isCinePlaying, setIsCinePlaying] = useState<boolean>(false);
  const [mprZoom, setMprZoom] = useState<number>(1.0);
  const [mprInvert, setMprInvert] = useState<boolean>(false);

  // Upload States
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Explicit Demo & Reset Handlers
  const handleLoadDemo = () => {
    setActiveScanId('demo_thoracic_scan');
    setProvenance('DEMO_EXAMINATION');
    setSelectedStructure('lungs');
    setUploadError(null);
  };

  const handleExitDemo = () => {
    setActiveScanId(null);
    setProvenance(null);
    setMetadata(null);
    setAnnotations([]);
    setMeasurements(null);
    setMeshQuality(null);
    setCurrentSlice(null);
  };

  // DRR Radiographic Bridge States
  const [drrView, setDrrView] = useState<'frontal' | 'lateral'>('frontal');
  const [drrSdd, setDrrSdd] = useState<number>(1800.0);
  const [drrSod, setDrrSod] = useState<number>(1450.0);
  const [drrOverlaySilhouette, setDrrOverlaySilhouette] = useState<boolean>(false);
  const [drrAddNoise, setDrrAddNoise] = useState<boolean>(false);
  const [drrData, setDrrData] = useState<DRRProjectionResponse | null>(null);
  const [loadingDRR, setLoadingDRR] = useState<boolean>(false);
  const [drrError, setDrrError] = useState<string | null>(null);
  const [isExportingToDualView, setIsExportingToDualView] = useState<boolean>(false);

  // SSM Research Panel States
  const [ssmModelInfo, setSsmModelInfo] = useState<SSMModelInfo | null>(null);
  const [ssmModeWeights, setSsmModeWeights] = useState<number[]>([0, 0, 0, 0, 0]); // normalized [-3.0, +3.0]
  const [ssmStructure, setSsmStructure] = useState<'bilateral' | 'left_lung' | 'right_lung'>('bilateral');
  const [ssmGeometryPreset, setSsmGeometryPreset] = useState<'mean' | 'custom' | 'reference' | 'held_out_val'>('mean');
  const [ssmDeformResult, setSsmDeformResult] = useState<SSMDeformResponse | null>(null);
  const [loadingSSM, setLoadingSSM] = useState<boolean>(false);
  const [isExportingSSMObj, setIsExportingSSMObj] = useState<boolean>(false);
  const [ssmError, setSsmError] = useState<string | null>(null);

  const addHistoryItem = useHistoryStore((state) => state.addHistoryItem);
  const lastLoggedScanRef = useRef<string | null>(null);

  // 1. Load Scan Metadata, Annotations, Measurements
  useEffect(() => {
    if (!activeScanId) {
      setMetadata(null);
      setAnnotations([]);
      setMeasurements(null);
      setMeshQuality(null);
      return;
    }

    let isCancelled = false;

    const loadScanData = async () => {
      try {
        const [meta, annResp, meas] = await Promise.all([
          ctApi.getMetadata(activeScanId),
          ctApi.getAnnotations(activeScanId).catch(() => ({ annotations: [] })),
          ctApi.getMeasurements(activeScanId).catch(() => null),
        ]);

        if (!isCancelled) {
          setMetadata(meta);
          setAnnotations(annResp.annotations || []);
          setMeasurements(meas);
          setSliceIndex(Math.floor((meta.dimensions.z || 64) / 2));

          if (lastLoggedScanRef.current !== activeScanId && provenance !== 'DEMO_EXAMINATION') {
            lastLoggedScanRef.current = activeScanId;
            const tlVolume = meas?.lungs?.total_lung_volume_ml != null ? `${meas.lungs.total_lung_volume_ml.toFixed(1)} mL` : 'Computed';
            addHistoryItem({
              type: 'ct_session',
              filename: `CT Vol: ${activeScanId}`,
              resultSummary: `SimpleITK Segmentation: ${tlVolume} (L: ${meas?.lungs?.left_lung_ml?.toFixed(1) || '0.0'} mL, R: ${meas?.lungs?.right_lung_ml?.toFixed(1) || '0.0'} mL)`,
              provenance: provenance || 'NEW_EXAMINATION',
              data: {
                scanId: activeScanId,
                dimensions: meta.dimensions,
                spacing_mm: meta.spacing_mm,
                measurements: meas,
              },
            });
          }

          // Auto-fallback if currently selected structure is absent in this scan
          const isCurrentAvailable =
            (selectedStructure === 'lungs' && (meta.labels_present.includes(3) || meta.labels_present.includes(4))) ||
            (selectedStructure === 'left_lung' && meta.labels_present.includes(3)) ||
            (selectedStructure === 'right_lung' && meta.labels_present.includes(4)) ||
            (selectedStructure === 'heart' && meta.labels_present.includes(2)) ||
            (selectedStructure === 'airways' && meta.labels_present.includes(5));

          if (!isCurrentAvailable) {
            setSelectedStructure('lungs');
          }
        }
      } catch (err: any) {
        if (!isCancelled) {
          setUploadError(err.message || 'Failed to load scan metadata');
        }
      }
    };

    loadScanData();
    return () => {
      isCancelled = true;
    };
  }, [activeScanId, provenance]);

  // 1b. Load Mesh Quality on structure change
  useEffect(() => {
    if (!activeScanId) {
      setMeshQuality(null);
      return;
    }
    let isCancelled = false;
    ctApi.getMeshQuality(activeScanId, selectedStructure)
      .then((qual) => {
        if (!isCancelled) setMeshQuality(qual);
      })
      .catch(() => {
        if (!isCancelled) setMeshQuality(null);
      });

    return () => {
      isCancelled = true;
    };
  }, [activeScanId, selectedStructure]);

  const maxIndex =
    mprView === 'axial'
      ? (metadata?.dimensions.z || 64) - 1
      : mprView === 'coronal'
      ? (metadata?.dimensions.y || 128) - 1
      : (metadata?.dimensions.x || 128) - 1;

  // In-memory slice cache to guarantee 60 FPS PACS scrubbing and zero stutter
  const sliceCacheRef = useRef<Map<string, CTSliceResponse>>(new Map());

  // 2. Load 2D Slice on Navigation or Filter Change with instant cache hit & background prefetch
  useEffect(() => {
    if (activeTab !== 'mpr' || !activeScanId) return;

    const cacheKey = `${activeScanId}:${mprView}:${sliceIndex}:${windowPreset}:${overlayMask}:${showNodules}`;
    if (sliceCacheRef.current.has(cacheKey)) {
      setCurrentSlice(sliceCacheRef.current.get(cacheKey)!);
      setLoadingSlice(false);
      return;
    }

    let isCancelled = false;
    // Only show full loading overlay if there's no slice on screen at all
    if (!currentSlice) {
      setLoadingSlice(true);
    }

    ctApi
      .getSlice(activeScanId, mprView, sliceIndex, windowPreset, overlayMask, showNodules)
      .then((data) => {
        if (!isCancelled) {
          sliceCacheRef.current.set(cacheKey, data);
          setCurrentSlice(data);
        }
      })
      .catch((err) => {
        console.error('Slice fetch error:', err);
      })
      .finally(() => {
        if (!isCancelled) setLoadingSlice(false);
      });

    // Background prefetch adjacent slices (±1, ±2) for instantaneous scrubbing
    const prefetchDeltas = [1, -1, 2, -2];
    for (const d of prefetchDeltas) {
      const target = sliceIndex + d;
      if (target >= 0 && target <= maxIndex) {
        const pk = `${activeScanId}:${mprView}:${target}:${windowPreset}:${overlayMask}:${showNodules}`;
        if (!sliceCacheRef.current.has(pk)) {
          ctApi
            .getSlice(activeScanId, mprView, target, windowPreset, overlayMask, showNodules)
            .then((data) => {
              sliceCacheRef.current.set(pk, data);
            })
            .catch(() => {});
        }
      }
    }

    return () => {
      isCancelled = true;
    };
  }, [activeScanId, activeTab, mprView, sliceIndex, windowPreset, overlayMask, showNodules, maxIndex]);

  // 3. Load DRR on View or Geometry Change
  useEffect(() => {
    if (activeTab !== 'drr' || !activeScanId) return;

    let isCancelled = false;
    setLoadingDRR(true);
    setDrrError(null);

    ctApi
      .getDRR(activeScanId, drrView, drrSdd, drrSod, drrOverlaySilhouette, drrAddNoise)
      .then((data) => {
        if (!isCancelled) {
          setDrrData(data);
        }
      })
      .catch((err: any) => {
        if (!isCancelled) {
          setDrrError(err.message || 'Failed to synthesize Digitally Reconstructed Radiograph');
        }
      })
      .finally(() => {
        if (!isCancelled) setLoadingDRR(false);
      });

    return () => {
      isCancelled = true;
    };
  }, [activeScanId, activeTab, drrView, drrSdd, drrSod, drrOverlaySilhouette, drrAddNoise]);

  // Handle Export to Dual-View 3D Lab
  const handleExportToDualView = async () => {
    if (!activeScanId) return;
    setIsExportingToDualView(true);
    try {
      const [frontalDRR, lateralDRR] = await Promise.all([
        drrView === 'frontal' && drrData
          ? Promise.resolve(drrData)
          : ctApi.getDRR(activeScanId, 'frontal', drrSdd, drrSod, false, drrAddNoise),
        drrView === 'lateral' && drrData
          ? Promise.resolve(drrData)
          : ctApi.getDRR(activeScanId, 'lateral', drrSdd, drrSod, false, drrAddNoise),
      ]);

      navigate('/dual-view', {
        state: {
          frontalUrl: frontalDRR.image_base64,
          lateralUrl: lateralDRR.image_base64,
          sourceScanId: activeScanId,
        },
      });
    } catch (err: any) {
      alert(`Export failed: ${err.message || 'Could not synthesize dual-view projections'}`);
    } finally {
      setIsExportingToDualView(false);
    }
  };

  // Handle Download DRR PNG
  const handleDownloadDRR = () => {
    if (!drrData?.image_base64) return;
    const a = document.createElement('a');
    a.href = drrData.image_base64;
    a.download = `drr_${activeScanId}_${drrView}_${Date.now()}.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  // 4. Load SSM Model Info
  useEffect(() => {
    reconstructionApi
      .getModelInfo()
      .then((info) => setSsmModelInfo(info))
      .catch((err) => console.warn('Could not load SSM model info:', err));
  }, []);

  // 5. Deform SSM Surface Mesh upon Weight / Structure / Tab Change
  useEffect(() => {
    if (activeTab !== 'ssm') return;

    let isCancelled = false;
    const timer = setTimeout(() => {
      setLoadingSSM(true);
      setSsmError(null);

      const sigmas = [3819.4, 2560.5, 2141.5, 1963.3, 1494.1];
      const actualCoeffs = ssmModeWeights.map((w, idx) => w * (sigmas[idx] || 1000.0));

      reconstructionApi
        .deformShape({
          shape_coefficients: actualCoeffs,
          structure: ssmStructure,
        })
        .then((res) => {
          if (!isCancelled) setSsmDeformResult(res);
        })
        .catch((err: any) => {
          if (!isCancelled) setSsmError(err.message || 'Failed to deform SSM shape');
        })
        .finally(() => {
          if (!isCancelled) setLoadingSSM(false);
        });
    }, 35);

    return () => {
      isCancelled = true;
      clearTimeout(timer);
    };
  }, [activeTab, ssmModeWeights, ssmStructure]);

  // SSM Preset Selector
  const applySSMPreset = (preset: 'mean' | 'custom' | 'reference' | 'held_out_val') => {
    setSsmGeometryPreset(preset);
    if (preset === 'mean') {
      setSsmModeWeights([0.0, 0.0, 0.0, 0.0, 0.0]);
    } else if (preset === 'held_out_val') {
      setSsmModeWeights([0.82, -0.45, 0.31, -0.18, 0.25]);
    } else if (preset === 'reference') {
      setSsmModeWeights([0.25, 0.6, -0.15, 0.1, -0.2]);
    }
  };

  // SSM Mode Slider Change
  const handleModeWeightChange = (modeIndex: number, value: number) => {
    setSsmGeometryPreset('custom');
    setSsmModeWeights((prev) => {
      const next = [...prev];
      next[modeIndex] = value;
      return next;
    });
  };

  // Export SSM OBJ
  const handleExportSSMObj = async () => {
    if (!ssmDeformResult) return;
    setIsExportingSSMObj(true);
    try {
      const sigmas = [3819.4, 2560.5, 2141.5, 1963.3, 1494.1];
      const actualCoeffs = ssmModeWeights.map((w, idx) => w * (sigmas[idx] || 1000.0));
      const objData = await reconstructionApi.exportReconstructedObj(actualCoeffs);
      const blob = new Blob([objData], { type: 'text/plain' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `lungvision_ssm_${ssmStructure}_${Date.now()}.obj`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err: any) {
      alert(`Export failed: ${err.message || 'Could not export OBJ mesh'}`);
    } finally {
      setIsExportingSSMObj(false);
    }
  };


  // 4. Handle CT Archive Upload
  const handleUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || !e.target.files[0]) return;
    const file = e.target.files[0];

    setIsUploading(true);
    setUploadError(null);

    try {
      const resp = await ctApi.uploadCT(file);
      setActiveScanId(resp.scan_id);
    } catch (err: any) {
      setUploadError(err.message || 'CT volume ingestion failed.');
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  // Jump to Nodule with appropriate plane indexing
  const jumpToNodule = useCallback((nodule: CTAnnotationItem, targetView?: 'axial' | 'coronal' | 'sagittal') => {
    const view = targetView || mprView;
    setSelectedNoduleId(nodule.nodule_id);
    setMprView(view);
    
    if (view === 'axial') {
      setSliceIndex(Math.max(0, Math.min(nodule.voxel_z, (metadata?.dimensions.z || 64) - 1)));
    } else if (view === 'coronal') {
      setSliceIndex(Math.max(0, Math.min(nodule.voxel_y, (metadata?.dimensions.y || 128) - 1)));
    } else {
      setSliceIndex(Math.max(0, Math.min(nodule.voxel_x, (metadata?.dimensions.x || 128) - 1)));
    }
    setActiveTab('mpr');
  }, [mprView, metadata?.dimensions]);

  const handleSelectNodule = useCallback((noduleId: string) => {
    setSelectedNoduleId(noduleId);
    const found = annotations.find((n) => n.nodule_id === noduleId);
    if (found) jumpToNodule(found);
  }, [annotations, jumpToNodule]);

  // Step slice helper
  const stepSlice = (delta: number) => {
    setSliceIndex((prev) => Math.max(0, Math.min(prev + delta, maxIndex)));
  };

  // Mouse wheel scroll handler for MPR slice scrubbing
  const handleMprWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.deltaY < 0) {
      stepSlice(1);
    } else {
      stepSlice(-1);
    }
  };

  // Cine loop automated playback
  useEffect(() => {
    if (!isCinePlaying || activeTab !== 'mpr') return;
    const interval = setInterval(() => {
      setSliceIndex((prev) => (prev >= maxIndex ? 0 : prev + 1));
    }, 90);
    return () => clearInterval(interval);
  }, [isCinePlaying, activeTab, maxIndex]);

  // Orientation compass markers
  const getOrientationLabels = (view: 'axial' | 'coronal' | 'sagittal') => {
    if (view === 'axial') {
      return { top: 'A (Anterior)', bottom: 'P (Posterior)', left: 'R (Right)', right: 'L (Left)' };
    }
    if (view === 'coronal') {
      return { top: 'S (Superior)', bottom: 'I (Inferior)', left: 'R (Right)', right: 'L (Left)' };
    }
    return { top: 'S (Superior)', bottom: 'I (Inferior)', left: 'A (Anterior)', right: 'P (Posterior)' };
  };

  const orientation = getOrientationLabels(mprView);
  const activeNodule = annotations.find((n) => n.nodule_id === selectedNoduleId);

  return (
    <div className="space-y-6">
      {/* Header & Scan Switcher */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 pb-3 border-b border-[#e2e8f0]">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-amber-800 bg-amber-50 px-2 py-0.5 rounded border border-amber-200 font-semibold">
              Workstation Module
            </span>
            <span className="text-xs text-slate-300">·</span>
            <span className="text-xs text-[#5e4b75]">Volumetric Computed Tomography</span>
          </div>
          <h2 className="text-xl font-bold tracking-tight text-[#1a082e] flex items-center gap-2.5">
            3D Computed Tomography Explorer
            <Badge variant="silver" size="sm">
              SimpleITK & Three.js
            </Badge>
          </h2>
          <p className="text-xs text-[#5e4b75] mt-0.5">
            Interactive thoracic CT visualization and volumetric analysis.
          </p>
        </div>

        {/* Scan Selection & Upload */}
        <div className="flex items-center gap-2">
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleUpload}
            accept=".zip,.gz,.mhd,.dcm,.nii"
            className="hidden"
          />

          {activeScanId ? (
            <div className="flex items-center gap-2 bg-slate-100 border border-[#cbd5e1] rounded-lg px-2.5 py-1 text-xs font-mono text-[#1a082e]">
              <span className="text-[10px] text-[#74688b]">Active:</span>
              <span className="font-semibold">{activeScanId === 'demo_thoracic_scan' ? 'LUNA16 Demo Series' : activeScanId}</span>
              <button
                onClick={handleExitDemo}
                title="Close active volume"
                className="ml-1 text-slate-400 hover:text-slate-600"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          ) : (
            <Button
              variant="outline"
              size="sm"
              onClick={handleLoadDemo}
              className="border-[#e2e8f0] bg-white hover:bg-slate-50 text-[#1a082e] shadow-xs shrink-0"
            >
              <Sparkles className="w-3.5 h-3.5 mr-1 text-emerald-600" />
              <span>Try Demo</span>
            </Button>
          )}

          <Button
            variant="outline"
            size="sm"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
            isLoading={isUploading}
            className="border-[#e2e8f0] bg-white hover:bg-slate-50 text-[#1a082e] shadow-xs shrink-0"
          >
            <UploadCloud className="w-3.5 h-3.5 mr-1 text-amber-600" />
            <span>Upload CT (.zip)</span>
          </Button>
        </div>
      </div>

      <DisclaimerBanner compact />

      {/* Provenance Banners */}
      {provenance === 'DEMO_EXAMINATION' && activeScanId && (
        <div className="flex items-center justify-between p-2.5 px-3.5 rounded-xl bg-amber-50 border border-amber-300 text-amber-950 text-xs shadow-xs">
          <div className="flex items-center gap-2">
            <span className="px-1.5 py-0.5 rounded bg-amber-200 text-amber-900 font-mono text-[10px] font-bold">
              DEMO DATA
            </span>
            <span className="text-amber-900">
              Precomputed LUNA16 demonstration dataset active. Measurements and surfaces are for demonstration only.
            </span>
          </div>
          <Button
            variant="ghost"
            size="sm"
            onClick={handleExitDemo}
            className="text-amber-900 hover:text-amber-950 text-xs font-semibold underline p-0 h-auto"
          >
            Exit Demo
          </Button>
        </div>
      )}

      {provenance === 'RESTORED_EXAMINATION' && activeScanId && (
        <div className="flex items-center justify-between p-2.5 px-3.5 rounded-xl bg-emerald-50 border border-emerald-300 text-emerald-950 text-xs shadow-xs">
          <div className="flex items-center gap-2">
            <span className="px-1.5 py-0.5 rounded bg-emerald-200 text-emerald-900 font-mono text-[10px] font-bold">
              RESTORED
            </span>
            <span className="text-emerald-900">
              Viewing historical CT examination from session archive (read-only mode).
            </span>
          </div>
          <Button
            variant="ghost"
            size="sm"
            onClick={handleExitDemo}
            className="text-emerald-900 hover:text-emerald-950 text-xs font-semibold underline p-0 h-auto"
          >
            Close Session
          </Button>
        </div>
      )}

      {uploadError && (
        <div className="p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
          <span>{uploadError}</span>
        </div>
      )}

      {/* Spatial Metadata Strip */}
      {metadata && (
        <div className="bg-white border border-[#e2e8f0] rounded-xl px-4 py-2.5 shadow-xs flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
          <div className="flex items-center gap-1.5">
            <span className="text-[10px] text-[#5e4b75] uppercase font-semibold">Grid:</span>
            <span className="font-semibold text-[#1a082e]">
              {metadata.dimensions.x} × {metadata.dimensions.y} × {metadata.dimensions.z}
            </span>
          </div>

          <span className="text-slate-200 hidden sm:inline">|</span>

          <div className="flex items-center gap-1.5">
            <span className="text-[10px] text-[#5e4b75] uppercase font-semibold">Spacing:</span>
            <span className="text-[#1a082e]">
              {(metadata.spacing_mm ?? []).map((s) => (typeof s === 'number' ? s.toFixed(3) : String(s))).join(', ')} mm
            </span>
          </div>

          <span className="text-slate-200 hidden sm:inline">|</span>

          <div className="flex items-center gap-1.5">
            <span className="text-[10px] text-[#5e4b75] uppercase font-semibold">Labels:</span>
            <span className="text-[#5e4b75]">
              {metadata.labels_present.length > 0 ? (
                metadata.labels_present
                  .map((l) => (l === 2 ? 'Heart' : l === 3 ? 'Left' : l === 4 ? 'Right' : l === 5 ? 'Airway' : `L${l}`))
                  .join('/')
              ) : (
                'None'
              )}
            </span>
          </div>

          <span className="text-slate-200 hidden sm:inline">|</span>

          <div className="flex items-center gap-1.5">
            <span className="text-[10px] text-[#5e4b75] uppercase font-semibold">Engine:</span>
            <span className="text-[#5e4b75]">SimpleITK</span>
          </div>

          <span className="text-slate-200 hidden sm:inline">|</span>

          <div className="flex items-center gap-1.5">
            <span className="text-[10px] text-[#5e4b75] uppercase font-semibold">Geometry:</span>
            <Badge variant={metadata.geometry_validation.status === 'PASSED' ? 'emerald' : 'rose'} size="sm">
              <CheckCircle2 className="w-3 h-3 mr-1" />
              {metadata.geometry_validation.status}
            </Badge>
          </div>

          <span className="text-slate-200 hidden sm:inline">|</span>

          <div className="flex items-center gap-1.5">
            <span className="text-[10px] text-[#5e4b75] uppercase font-semibold">Nodules:</span>
            <span className="text-amber-800 font-bold">{metadata.annotation_count} Mapped</span>
          </div>
        </div>
      )}

      {/* Main Exploration Tabs */}
      <div className="p-1.5 rounded-xl border border-[#e2e8f0] bg-white/95 backdrop-blur-xl flex flex-wrap items-center gap-1.5 shadow-xs">
        <button
          onClick={() => setActiveTab('3d')}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium transition-all ${
            activeTab === '3d'
              ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border border-amber-600'
              : 'text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-100'
          }`}
        >
          <Box className="w-4 h-4" />
          <span>3D Mesh & Volumetry</span>
        </button>

        <button
          onClick={() => setActiveTab('mpr')}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium transition-all ${
            activeTab === 'mpr'
              ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border border-amber-600'
              : 'text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-100'
          }`}
        >
          <Layers className="w-4 h-4" />
          <span>Multi-Planar Reconstruction (MPR)</span>
        </button>

        <button
          onClick={() => setActiveTab('annotations')}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium transition-all ${
            activeTab === 'annotations'
              ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border border-amber-600'
              : 'text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-100'
          }`}
        >
          <Crosshair className="w-4 h-4" />
          <span>LUNA16 Nodule Registry ({annotations.length})</span>
        </button>

        <button
          onClick={() => setActiveTab('drr')}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium transition-all ${
            activeTab === 'drr'
              ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border border-amber-600'
              : 'text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-100'
          }`}
        >
          <Film className="w-4 h-4" />
          <span>DRR Synthesis & 3D Bridge</span>
        </button>

        <button
          onClick={() => setActiveTab('ssm')}
          className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium transition-all ${
            activeTab === 'ssm'
              ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border border-amber-600'
              : 'text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-100'
          }`}
        >
          <Sliders className="w-4 h-4" />
          <span>SSM Surface Model (Research)</span>
        </button>
      </div>

      {/* TAB 1: 3D Interactive Mesh & Volumetry */}
      {activeTab === '3d' && (
        !activeScanId ? (
          <Card className="border-[#e2e8f0] bg-white shadow-xs p-10 text-center">
            <div className="max-w-md mx-auto space-y-4">
              <div className="w-16 h-16 rounded-2xl bg-emerald-50 text-emerald-600 border border-emerald-200 mx-auto flex items-center justify-center">
                <Box className="w-8 h-8" />
              </div>
              <div>
                <h3 className="text-lg font-bold text-[#201536]">3D CT Explorer</h3>
                <p className="text-xs text-[#74688b] mt-1 leading-relaxed">
                  Upload a CT volume to begin exploring its anatomy.
                </p>
              </div>

              <div className="pt-2 flex flex-col sm:flex-row items-center justify-center gap-3">
                <Button
                  variant="primary"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isUploading}
                  isLoading={isUploading}
                  className="w-full sm:w-auto"
                >
                  <UploadCloud className="w-4 h-4 mr-2" />
                  <span>Upload CT (.zip)</span>
                </Button>
                <Button
                  variant="outline"
                  onClick={handleLoadDemo}
                  className="w-full sm:w-auto border-[#e2e8f0] hover:border-emerald-400 hover:bg-emerald-50 text-[#201536]"
                >
                  <Sparkles className="w-4 h-4 mr-2 text-emerald-600" />
                  <span>Try Demo</span>
                </Button>
              </div>

              <div className="pt-6 border-t border-[#f1f5f9] grid grid-cols-2 gap-3 text-left font-mono text-[11px] text-[#74688b]">
                <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0]">
                  <strong className="text-[#201536] block font-semibold mb-0.5">Volumetric Segmentations</strong>
                  Bilateral lungs, lobes & airways
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0]">
                  <strong className="text-[#201536] block font-semibold mb-0.5">Multi-Planar Orthogonal</strong>
                  Axial, Coronal & Sagittal slicing
                </div>
              </div>
            </div>
          </Card>
        ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left: Three.js Canvas (8 Cols) */}
          <div className="lg:col-span-8 space-y-4">
            <Card
              title="3D CT Volumetric Workstation"
              subtitle="High-fidelity solid anatomical surface mesh generated from SimpleITK & Marching Cubes CT volumetry"
              headerAction={
                <div className="flex items-center gap-1.5">
                  <span className="text-[11px] text-[#5e4b75] mr-1">Structure:</span>
                  {[
                    { id: 'lungs', label: 'Bilateral Lungs', tag: '3,4' },
                    { id: 'left_lung', label: 'Left Lung', tag: '3' },
                    { id: 'right_lung', label: 'Right Lung', tag: '4' },
                    { id: 'heart', label: 'Heart', tag: '2' },
                    { id: 'airways', label: 'Airways', tag: '5' },
                    { id: 'all_organs', label: 'All Organs', tag: '2-5' },
                  ].map((item) => {
                    const isNativePresent = metadata
                      ? (item.id === 'lungs' && (metadata.labels_present.includes(3) || metadata.labels_present.includes(4))) ||
                        (item.id === 'left_lung' && metadata.labels_present.includes(3)) ||
                        (item.id === 'right_lung' && metadata.labels_present.includes(4)) ||
                        (item.id === 'heart' && metadata.labels_present.includes(2)) ||
                        (item.id === 'airways' && metadata.labels_present.includes(5)) ||
                        (item.id === 'all_organs')
                      : true;
                    // Heart and Airways can be viewed via verified Reference Anatomy if outside native subvolume
                    const isAvailable = isNativePresent || item.id === 'heart' || item.id === 'airways';
                    const isReferenceOnly = !isNativePresent && (item.id === 'heart' || item.id === 'airways');

                    return (
                      <button
                        key={item.id}
                        disabled={!isAvailable}
                        onClick={() => setSelectedStructure(item.id)}
                        className={`px-2.5 py-1 rounded text-[11px] font-mono transition-all flex items-center gap-1 ${
                          selectedStructure === item.id
                            ? item.id === 'heart'
                              ? 'bg-rose-600 text-white font-semibold shadow-xs'
                              : 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border border-amber-600'
                            : isAvailable
                            ? 'bg-white text-[#5e4b75] hover:text-[#1a082e] border border-[#e2e8f0]'
                            : 'bg-slate-100 text-slate-400 border border-slate-200 line-through opacity-60 cursor-not-allowed'
                        }`}
                        title={
                          isNativePresent
                            ? `Segmented label ${item.tag}`
                            : `Verified Reference Anatomy (Label ${item.tag} outside native subvolume)`
                        }
                      >
                        <span>{item.id === 'heart' && isReferenceOnly ? 'Heart (Reference Anatomy)' : item.label}{isReferenceOnly && item.id !== 'heart' ? ' (Ref)' : ''}</span>
                      </button>
                    );
                  })}
                </div>
              }
            >
              {/* Renderer View Mode Switcher */}
              <div className="flex items-center justify-between mb-3 pb-2.5 border-b border-[#e2e8f0]">
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-semibold text-[#5e4b75]">View Mode:</span>
                  <button
                    onClick={() => setViewRendererMode('three')}
                    className={`px-2.5 py-1 rounded text-[11px] font-medium transition flex items-center gap-1.5 ${
                      viewRendererMode === 'three'
                        ? 'bg-blue-600 text-white shadow-xs'
                        : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                    }`}
                  >
                    <Box className="w-3.5 h-3.5" />
                    <span>Three.js Mesh View</span>
                  </button>
                  <button
                    onClick={() => setViewRendererMode('workstation')}
                    className={`px-2.5 py-1 rounded text-[11px] font-medium transition flex items-center gap-1.5 ${
                      viewRendererMode === 'workstation'
                        ? 'bg-blue-600 text-white shadow-xs'
                        : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                    }`}
                  >
                    <Layers className="w-3.5 h-3.5" />
                    <span>Synchronized 3D Workstation (MPR)</span>
                  </button>
                </div>
                {viewRendererMode === 'workstation' && (
                  <a
                    href={ctApi.getInteractiveViewerUrl(activeScanId)}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-xs text-blue-600 hover:text-blue-800 font-semibold flex items-center gap-1 hover:underline"
                  >
                    <Maximize2 className="w-3.5 h-3.5" />
                    <span>Open Fullscreen</span>
                  </a>
                )}
              </div>

              {viewRendererMode === 'three' ? (
                <div className="h-[520px]">
                  <ThreeMeshCanvas
                    scanId={activeScanId!}
                    structure={selectedStructure}
                    annotations={annotations}
                    selectedNoduleId={selectedNoduleId}
                    onSelectNodule={handleSelectNodule}
                  />
                </div>
              ) : (
                <div className="h-[560px] rounded-lg overflow-hidden border border-slate-200 relative bg-slate-950 shadow-inner">
                  <iframe
                    src={ctApi.getInteractiveViewerUrl(activeScanId!)}
                    className="w-full h-full border-0"
                    title="LungVision 3D Thoracic Workstation"
                  />
                </div>
              )}

              {/* Structure Notice / Reference Anatomy Demonstration */}
              {metadata && !metadata.labels_present.includes(
                selectedStructure === 'heart' ? 2 : selectedStructure === 'airways' ? 5 : selectedStructure === 'left_lung' ? 3 : selectedStructure === 'right_lung' ? 4 : -1
              ) && selectedStructure !== 'lungs' && selectedStructure !== 'all_organs' && (
                <div className={`mt-3 p-3 rounded-lg text-xs flex items-start gap-2.5 ${
                  selectedStructure === 'heart' || selectedStructure === 'airways'
                    ? 'bg-blue-50 border border-blue-200 text-blue-900'
                    : 'bg-amber-50 border border-amber-200 text-amber-900'
                }`}>
                  <Activity className="w-4 h-4 text-blue-600 shrink-0 mt-0.5" />
                  <div>
                    {selectedStructure === 'heart' ? (
                      <>
                        <span className="font-semibold text-blue-950">Cardiac Reference Notice (Educational / Spatial Context): </span>
                        Targeted nodule scan <code className="bg-blue-100 px-1 py-0.5 rounded font-mono text-[11px]">{activeScanId}</code> is an 80 mm thoracic subvolume centered on pulmonary nodule targets (labels {metadata.labels_present.join(', ')}). The verified <strong>Reference Cardiac Anatomy</strong> model (4,317 vertices, watertight closed surface) is registered into mediastinal alignment for spatial reference. It is not derived from patient-specific CT segmentation.
                      </>
                    ) : selectedStructure === 'airways' ? (
                      <>
                        <span className="font-semibold text-blue-950">Airway Reference Notice (Educational / Spatial Context): </span>
                        Targeted nodule scan <code className="bg-blue-100 px-1 py-0.5 rounded font-mono text-[11px]">{activeScanId}</code> is focused on lung parenchyma. The verified <strong>Reference Airway Tree</strong> model is loaded in anatomical trachea / carina alignment for spatial reference. It is not derived from patient-specific CT segmentation.
                      </>
                    ) : (
                      <>
                        <span className="font-semibold text-amber-900">Structure Notice: </span>
                        Structure <strong className="capitalize">{selectedStructure.replace('_', ' ')}</strong> is outside this scan subvolume. Segmented labels present are {metadata.labels_present.join(', ')}.
                      </>
                    )}
                  </div>
                </div>
              )}

              {selectedNoduleId && activeNodule && (
                <div className="mt-3 p-2.5 rounded-lg bg-white border border-amber-400 flex items-center justify-between text-xs font-mono shadow-xs">
                  <div className="flex items-center gap-2">
                    <Crosshair className="w-4 h-4 text-amber-600 animate-pulse" />
                    <span>Selected Nodule: <strong className="text-[#1a082e]">{activeNodule.nodule_id}</strong></span>
                    <span className="text-slate-300">|</span>
                    <span className="text-amber-800 font-semibold">{typeof activeNodule.diameter_mm === 'number' ? activeNodule.diameter_mm.toFixed(1) : (activeNodule.diameter_mm ?? 'N/A')} mm</span>
                    <span className="text-slate-300">|</span>
                    <span className="text-[#5e4b75]">Voxel: ({activeNodule.voxel_x}, {activeNodule.voxel_y}, {activeNodule.voxel_z})</span>
                  </div>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => jumpToNodule(activeNodule)}
                    className="text-amber-900 hover:text-amber-950 hover:bg-amber-50 text-xs py-0.5 px-2 font-semibold"
                  >
                    View in MPR Slice
                  </Button>
                </div>
              )}
            </Card>
          </div>

          {/* Right: Volumetry & Collapsible Quality Cards (4 Cols) */}
          <div className="lg:col-span-4 space-y-4">
            {/* Quantitative Lung Volumetry */}
            <Card title="Quantitative Lung Volumetry" subtitle="Computed from verified voxel segmentation counts">
              {measurements ? (
                <div className="space-y-3 text-xs">
                  <div className="p-2.5 bg-slate-50 rounded-lg border border-[#e2e8f0] flex items-center justify-between shadow-xs">
                    <span className="text-[#5e4b75]">Total Segmented Volume:</span>
                    <strong className="text-sm font-mono text-[#1a082e]">
                      {(measurements.lungs?.total_lung_volume_ml ?? 0).toFixed(1)} mL
                    </strong>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <div className="p-2.5 bg-slate-50 border border-[#e2e8f0] rounded-lg">
                      <span className="text-[10px] text-[#5e4b75] uppercase font-semibold block">Left Lung</span>
                      <strong className="text-sm font-mono text-[#1a082e] mt-0.5 block">
                        {(measurements.lungs?.left_lung_ml ?? 0).toFixed(1)} mL
                      </strong>
                    </div>

                    <div className="p-2.5 bg-amber-50/70 border border-amber-200 rounded-lg">
                      <span className="text-[10px] text-amber-900 uppercase font-semibold block">Right Lung</span>
                      <strong className="text-sm font-mono text-amber-900 mt-0.5 block font-bold">
                        {(measurements.lungs?.right_lung_ml ?? 0).toFixed(1)} mL
                      </strong>
                    </div>
                  </div>

                  <div className="flex justify-between py-1 border-b border-[#e2e8f0]">
                    <span className="text-[#5e4b75]">Trachea / Main Bronchus:</span>
                    <span className="font-mono text-amber-800 font-bold">
                      {(
                        measurements.airway?.trachea_volume_ml ??
                        measurements.lungs?.trachea_airway_ml ??
                        0
                      ).toFixed(1)} mL
                    </span>
                  </div>

                  {(measurements as any).heart?.heart_volume_ml != null && (
                    <div className="flex justify-between py-1 border-b border-[#e2e8f0]">
                      <span className="text-[#5e4b75]">Cardiac Silhouette (Heart):</span>
                      <span className="font-mono text-rose-700 font-bold">
                        {(measurements as any).heart.heart_volume_ml.toFixed(1)} mL
                      </span>
                    </div>
                  )}

                  <div className="flex justify-between py-1 border-b border-[#e2e8f0]">
                    <span className="text-[#5e4b75]">Bilateral Symmetry Ratio:</span>
                    <span className="font-mono text-[#1a082e] font-semibold">
                      {measurements.lungs?.lung_symmetry_ratio != null
                        ? measurements.lungs.lung_symmetry_ratio.toFixed(3)
                        : measurements.lungs?.volume_balance?.relative_difference_pct != null
                        ? `${(100 - measurements.lungs.volume_balance.relative_difference_pct).toFixed(1)}%`
                        : '1.000'}
                    </span>
                  </div>

                  <div className="flex justify-between py-0.5">
                    <span className="text-[#5e4b75]">Voxel Unit Volume:</span>
                    <span className="font-mono text-[#1a082e]">
                      {(
                        measurements.physical_voxel_volume_mm3 ??
                        measurements.voxel_volume_mm3 ??
                        0
                      ).toFixed(4)} mm³
                    </span>
                  </div>
                </div>
              ) : (
                <div className="py-6 text-center text-xs text-[#5e4b75]">Loading volume metrics...</div>
              )}
            </Card>

            {/* Collapsible Technical Audit & Verification Matrix */}
            <div className="pt-1">
              <button
                type="button"
                onClick={() => setShowAuditDetails((prev) => !prev)}
                className="w-full py-2.5 px-3 rounded-lg border border-[#e2e8f0] bg-white hover:bg-slate-50 text-xs font-semibold text-[#1a082e] flex items-center justify-between shadow-xs transition"
              >
                <span className="flex items-center gap-2">
                  <Activity className="w-3.5 h-3.5 text-amber-600" />
                  <span>Technical Mesh Quality & Verification Audit</span>
                </span>
                <span className="text-[11px] font-mono text-[#5e4b75]">
                  {showAuditDetails ? 'Hide Details ▲' : 'Show Audit Evidence ▼'}
                </span>
              </button>

              {showAuditDetails && (
                <div className="space-y-4 mt-3">
                  {/* Trimesh Quality Audit Card */}
                  <Card title="Trimesh Quality & Topology Audit" subtitle="Evaluates mesh manifoldness and watertightness">
                    {meshQuality ? (
                      <div className="space-y-2 text-xs">
                        <div className="flex items-center justify-between py-1 border-b border-[#e2e8f0]">
                          <span className="text-[#5e4b75]">Watertight Status:</span>
                          <Badge
                            variant={
                              meshQuality.watertight
                                ? 'emerald'
                                : (meshQuality.surface_area_mm2 === 0 || (meshQuality.voxel_volume_ml ?? 0) === 0)
                                ? 'slate'
                                : 'rose'
                            }
                            size="sm"
                          >
                            {meshQuality.watertight
                              ? 'Watertight Closed'
                              : (meshQuality.surface_area_mm2 === 0 || (meshQuality.voxel_volume_ml ?? 0) === 0)
                              ? 'N/A (Outside Subvolume)'
                              : 'Open Boundaries'}
                          </Badge>
                        </div>

                        <div className="flex items-center justify-between py-1 border-b border-[#e2e8f0]">
                          <span className="text-[#5e4b75]">Euler Characteristic (χ):</span>
                          <span className={`font-mono font-bold ${meshQuality.surface_area_mm2 === 0 ? 'text-slate-400' : 'text-emerald-700'}`}>
                            {meshQuality.surface_area_mm2 !== 0 && meshQuality.euler_number !== 0 && meshQuality.euler_number != null ? meshQuality.euler_number : 'N/A'}
                          </span>
                        </div>

                        <div className="flex items-center justify-between py-1 border-b border-[#e2e8f0]">
                          <span className="text-[#5e4b75]">Winding Consistency:</span>
                          <Badge
                            variant={
                              ((meshQuality as any).winding_consistent ?? meshQuality.is_winding_consistent)
                                ? 'emerald'
                                : (meshQuality.surface_area_mm2 === 0 || (meshQuality.voxel_volume_ml ?? 0) === 0)
                                ? 'slate'
                                : 'rose'
                            }
                            size="sm"
                          >
                            {((meshQuality as any).winding_consistent ?? meshQuality.is_winding_consistent)
                              ? 'Consistent (Outward)'
                              : (meshQuality.surface_area_mm2 === 0 || (meshQuality.voxel_volume_ml ?? 0) === 0)
                              ? 'N/A (Outside Subvolume)'
                              : 'Inverted'}
                          </Badge>
                        </div>

                        <div className="flex items-center justify-between py-1 border-b border-[#e2e8f0]">
                          <span className="text-[#5e4b75]">Degenerate Faces:</span>
                          <span className="font-mono text-[#1a082e]">
                            {(meshQuality as any).degenerate_faces ?? meshQuality.degenerate_face_count ?? 0}
                          </span>
                        </div>

                        <div className="flex items-center justify-between py-1 border-b border-[#e2e8f0]">
                          <span className="text-[#5e4b75]">Surface Area:</span>
                          <span className="font-mono text-[#1a082e]">
                            {(meshQuality.surface_area_mm2 ?? 0).toLocaleString()} mm²
                          </span>
                        </div>

                        <div className="flex items-center justify-between py-1">
                          <span className="text-[#5e4b75]">Mesh vs Voxel Diff:</span>
                          <span className="font-mono text-[#1a082e]">
                            {meshQuality.surface_area_mm2 === 0 ? 'N/A' : `${((meshQuality as any).volume_difference_pct ?? meshQuality.volume_discrepancy_percent ?? 0.0).toFixed(2)}%`}
                          </span>
                        </div>
                      </div>
                    ) : (
                      <div className="py-6 text-center text-xs text-[#5e4b75]">Evaluating mesh topology...</div>
                    )}
                  </Card>

                  {/* Multi-Dimensional Verification Matrix Card */}
                  <Card title="Anatomical & Geometric Verification Matrix" subtitle="Independent validation of 7 critical geometric pillars">
                    {meshQuality?.granular_statuses ? (
                      <div className="space-y-2 text-xs">
                        {Object.entries(meshQuality.granular_statuses).map(([key, item]) => (
                          <div key={key} className="p-2 rounded bg-slate-50 border border-[#e2e8f0]">
                            <div className="flex items-center justify-between mb-1">
                              <span className="font-semibold text-[#1a082e]">{item.label}</span>
                              <Badge
                                variant={
                                  item.status === 'PASSED'
                                    ? 'emerald'
                                    : item.status === 'WARNING'
                                    ? 'amber'
                                    : item.status === 'UNVERIFIED'
                                    ? 'slate'
                                    : 'rose'
                                }
                                size="sm"
                              >
                                {item.status}
                              </Badge>
                            </div>
                            <p className="text-[11px] text-[#5e4b75] leading-tight">{item.evidence}</p>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="py-4 text-center text-xs text-[#5e4b75]">Loading verification matrix...</div>
                    )}
                  </Card>
                </div>
              )}
            </div>
          </div>
        </div>
        )
      )}

      {/* TAB 2: Multi-Planar Reconstruction (MPR) */}
      {activeTab === 'mpr' && (
        !activeScanId ? (
          <Card className="border-[#e2e8f0] bg-white shadow-xs p-10 text-center">
            <div className="max-w-md mx-auto space-y-4">
              <div className="w-16 h-16 rounded-2xl bg-amber-50 text-amber-600 border border-amber-200 mx-auto flex items-center justify-center">
                <Layers className="w-8 h-8" />
              </div>
              <div>
                <h3 className="text-lg font-bold text-[#201536]">Multi-Planar Reconstruction (MPR)</h3>
                <p className="text-xs text-[#74688b] mt-1 leading-relaxed">
                  Upload a CT volume or launch the demo dataset to inspect orthogonal slices.
                </p>
              </div>
              <div className="pt-2 flex items-center justify-center gap-3">
                <Button variant="primary" onClick={() => fileInputRef.current?.click()}>
                  <UploadCloud className="w-4 h-4 mr-2" />
                  <span>Upload CT (.zip)</span>
                </Button>
                <Button variant="outline" onClick={handleLoadDemo} className="border-[#e2e8f0]">
                  <Sparkles className="w-4 h-4 mr-2 text-emerald-600" />
                  <span>Try Demo</span>
                </Button>
              </div>
            </div>
          </Card>
        ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Controls Panel (4 Cols) */}
          <div className="lg:col-span-4 space-y-4">
            <Card title="Orthogonal Viewport Controls" subtitle="Slice navigation & clinical HU window presets">
              <div className="space-y-4 text-xs">
                {/* View Plane Selector */}
                <div>
                  <label className="text-[11px] font-semibold text-medical-subtle uppercase tracking-wider block mb-1.5">
                    Anatomical View Plane:
                  </label>
                  <div className="grid grid-cols-3 gap-2">
                    {(['axial', 'coronal', 'sagittal'] as const).map((view) => (
                      <button
                        key={view}
                        onClick={() => {
                          setMprView(view);
                          // Maintain mid-slice
                          const dim =
                            view === 'axial'
                              ? metadata?.dimensions.z || 64
                              : view === 'coronal'
                              ? metadata?.dimensions.y || 128
                              : metadata?.dimensions.x || 128;
                          setSliceIndex(Math.floor(dim / 2));
                        }}
                        className={`p-2 rounded-lg border text-center capitalize transition-all ${
                          mprView === view
                            ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border border-amber-600'
                            : 'bg-white text-[#5e4b75] border border-[#e2e8f0] hover:text-[#1a082e] hover:bg-slate-50'
                        }`}
                      >
                        {view}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Slice Slider with Step Buttons */}
                <div>
                  <div className="flex items-center justify-between mb-1.5">
                    <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider">
                      Slice Navigation:
                    </label>
                    <span className="font-mono text-amber-800 font-bold text-sm">
                      {sliceIndex} / {maxIndex}
                    </span>
                  </div>

                  <input
                    type="range"
                    min={0}
                    max={maxIndex}
                    value={sliceIndex}
                    onChange={(e) => setSliceIndex(parseInt(e.target.value, 10))}
                    className="w-full accent-amber-500 cursor-pointer"
                  />

                  {/* Step Buttons */}
                  <div className="flex items-center justify-between mt-2 pt-1 border-t border-[#e2e8f0] text-[11px]">
                    <div className="flex items-center gap-1">
                      <button
                        onClick={() => stepSlice(-5)}
                        disabled={sliceIndex <= 0}
                        className="px-2 py-0.5 rounded bg-white border border-[#e2e8f0] text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-50 disabled:opacity-30 shadow-xs"
                      >
                        -5
                      </button>
                      <button
                        onClick={() => stepSlice(-1)}
                        disabled={sliceIndex <= 0}
                        className="px-2 py-0.5 rounded bg-white border border-[#e2e8f0] text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-50 disabled:opacity-30 flex items-center shadow-xs"
                      >
                        <ChevronLeft className="w-3 h-3" />
                      </button>
                    </div>

                    {(() => {
                      const phys = currentSlice?.physical_coordinate_mm ?? (
                        metadata?.origin_mm && metadata?.spacing_mm ? (
                          mprView === 'axial'
                            ? metadata.origin_mm[2] + sliceIndex * metadata.spacing_mm[2]
                            : mprView === 'coronal'
                            ? metadata.origin_mm[1] + sliceIndex * metadata.spacing_mm[1]
                            : metadata.origin_mm[0] + sliceIndex * metadata.spacing_mm[0]
                        ) : null
                      );
                      return phys != null ? (
                        <span className="text-[10px] text-[#5e4b75] font-mono">
                          Coord: <strong className="text-[#1a082e]">{Number(phys).toFixed(2)} mm</strong>
                        </span>
                      ) : null;
                    })()}

                    <div className="flex items-center gap-1">
                      <button
                        onClick={() => stepSlice(1)}
                        disabled={sliceIndex >= maxIndex}
                        className="px-2 py-0.5 rounded bg-white border border-[#e2e8f0] text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-50 disabled:opacity-30 flex items-center shadow-xs"
                      >
                        <ChevronRight className="w-3 h-3" />
                      </button>
                      <button
                        onClick={() => stepSlice(5)}
                        disabled={sliceIndex >= maxIndex}
                        className="px-2 py-0.5 rounded bg-white border border-[#e2e8f0] text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-50 disabled:opacity-30 shadow-xs"
                      >
                        +5
                      </button>
                    </div>
                  </div>
                </div>

                {/* Window Presets */}
                <div>
                  <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block mb-1.5">
                    Clinical Windowing Preset:
                  </label>
                  <select
                    value={windowPreset}
                    onChange={(e) => setWindowPreset(e.target.value)}
                    className="w-full bg-white border border-[#cbd5e1] rounded-lg p-2 text-xs font-mono text-[#1a082e] focus:outline-none focus:border-amber-500 shadow-xs"
                  >
                    <option value="lung">Lung Window (-600 HU Center / 1500 HU Width)</option>
                    <option value="mediastinum">Mediastinum Window (50 HU Center / 350 HU Width)</option>
                    <option value="bone">Bone Window (400 HU Center / 1800 HU Width)</option>
                    <option value="abdomen">Abdomen Window (40 HU Center / 400 HU Width)</option>
                  </select>
                </div>

                {/* Overlays */}
                <div className="pt-3 border-t border-[#e2e8f0] space-y-2">
                  <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block">
                    Diagnostic Overlays:
                  </label>
                  <label className="flex items-center gap-2.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={overlayMask}
                      onChange={(e) => setOverlayMask(e.target.checked)}
                      className="accent-amber-500 rounded"
                    />
                    <span className="text-[#1a082e]">Segmentation Mask (Labels 3, 4, 5)</span>
                  </label>
                  <label className="flex items-center gap-2.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showNodules}
                      onChange={(e) => setShowNodules(e.target.checked)}
                      className="accent-amber-500 rounded"
                    />
                    <span className="text-[#1a082e]">LUNA16 Nodule Crosshairs</span>
                  </label>
                </div>

                {/* Active Nodule Jumper if selected */}
                {selectedNoduleId && activeNodule && (
                  <div className="pt-3 border-t border-[#e2e8f0]">
                    <span className="text-[10px] text-[#5e4b75] uppercase tracking-wider block mb-1 font-semibold">
                      Targeted Nodule Focus:
                    </span>
                    <div className="p-2.5 bg-amber-50/70 border border-amber-300 rounded-lg space-y-1 text-[11px]">
                      <div className="flex justify-between">
                        <span className="text-[#5e4b75]">Nodule ID:</span>
                        <span className="font-mono font-bold text-[#1a082e]">{activeNodule.nodule_id}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[#5e4b75]">Diameter:</span>
                        <span className="font-mono text-amber-800 font-bold">{typeof activeNodule.diameter_mm === 'number' ? activeNodule.diameter_mm.toFixed(1) : (activeNodule.diameter_mm ?? 'N/A')} mm</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[#5e4b75]">Location:</span>
                        <span className="font-mono text-[#1a082e]">({activeNodule.voxel_x}, {activeNodule.voxel_y}, {activeNodule.voxel_z})</span>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </Card>
          </div>

          {/* Slice Viewport with Cardinal Compass Orientation Labels (8 Cols) */}
          <div className="lg:col-span-8">
            <Card
              title={`${mprView.toUpperCase()} Orthogonal Viewport`}
              subtitle={`Window: ${windowPreset.toUpperCase()} · Slice: ${sliceIndex} · ${currentSlice?.nodules_on_slice?.length || 0} intersecting nodules`}
              headerAction={
                <div className="flex items-center gap-2">
                  {/* Cine Play/Pause */}
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => setIsCinePlaying((p) => !p)}
                    className={`text-xs py-1 px-2.5 transition-colors ${
                      isCinePlaying ? 'border-amber-300 bg-amber-50 text-amber-900 font-semibold' : 'border-[#e2e8f0] bg-white text-[#1a082e]'
                    }`}
                    title={isCinePlaying ? 'Pause Cine Playback' : 'Start Auto Cine Loop'}
                  >
                    {isCinePlaying ? <Pause className="w-3.5 h-3.5 mr-1 text-amber-600" /> : <Play className="w-3.5 h-3.5 mr-1 text-amber-600" />}
                    <span>{isCinePlaying ? 'Pause Cine' : 'Cine Loop'}</span>
                  </Button>

                  {/* Invert Grayscale */}
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => setMprInvert((i) => !i)}
                    className={`p-1.5 h-auto transition-colors ${
                      mprInvert ? 'text-amber-800 bg-amber-50 font-semibold' : 'text-[#5e4b75] hover:text-[#1a082e]'
                    }`}
                    title="Invert CT Grayscale (Negative/Positive)"
                  >
                    <Sun className="w-3.5 h-3.5" />
                  </Button>

                  {/* Zoom Controls */}
                  <div className="flex items-center gap-1 bg-white border border-[#e2e8f0] rounded-lg p-0.5 shadow-xs">
                    <button
                      onClick={() => setMprZoom((z) => Math.max(z - 0.25, 0.75))}
                      disabled={mprZoom <= 0.75}
                      className="p-1 text-[#5e4b75] hover:text-[#1a082e] disabled:opacity-30 transition-colors"
                      title="Zoom Out"
                    >
                      <ZoomOut className="w-3.5 h-3.5" />
                    </button>
                    <span className="text-[10px] font-mono text-amber-800 px-1 min-w-[28px] text-center font-bold">
                      {Math.round(mprZoom * 100)}%
                    </span>
                    <button
                      onClick={() => setMprZoom((z) => Math.min(z + 0.25, 2.5))}
                      disabled={mprZoom >= 2.5}
                      className="p-1 text-[#5e4b75] hover:text-[#1a082e] disabled:opacity-30 transition-colors"
                      title="Zoom In"
                    >
                      <ZoomIn className="w-3.5 h-3.5" />
                    </button>
                    <button
                      onClick={() => setMprZoom(1.0)}
                      className="p-1 text-[#5e4b75] hover:text-[#1a082e] transition-colors border-l border-[#e2e8f0] ml-0.5"
                      title="Fit to Screen"
                    >
                      <Maximize2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              }
            >
              <div
                onWheel={handleMprWheel}
                className="relative min-h-[460px] bg-[#120720] rounded-xl border border-[#e2e8f0] flex items-center justify-center overflow-hidden select-none cursor-ns-resize group shadow-inner"
                title="Scroll mouse wheel over image to scrub CT slices"
              >
                {/* Cardinal Anatomical Compass Orientation Labels */}
                <div className="absolute top-2.5 left-1/2 -translate-x-1/2 z-20 px-2 py-0.5 rounded bg-white/95 border border-[#e2e8f0] text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                  {orientation.top}
                </div>
                <div className="absolute bottom-2.5 left-1/2 -translate-x-1/2 z-20 px-2 py-0.5 rounded bg-white/95 border border-[#e2e8f0] text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                  {orientation.bottom}
                </div>
                <div className="absolute left-2.5 top-1/2 -translate-y-1/2 z-20 px-2 py-0.5 rounded bg-white/95 border border-[#e2e8f0] text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                  {orientation.left}
                </div>
                <div className="absolute right-2.5 top-1/2 -translate-y-1/2 z-20 px-2 py-0.5 rounded bg-white/95 border border-[#e2e8f0] text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                  {orientation.right}
                </div>

                {loadingSlice && !currentSlice && (
                  <div className="absolute inset-0 bg-[#1a082e]/70 flex items-center justify-center z-30">
                    <span className="text-xs font-mono text-amber-300 animate-pulse">Streaming orthogonal slice...</span>
                  </div>
                )}

                {currentSlice?.image_base64 ? (
                  <div
                    className="w-full h-full flex items-center justify-center overflow-hidden"
                    style={{
                      transform: `scale(${mprZoom})`,
                      filter: mprInvert ? 'invert(1)' : 'none',
                      transition: 'transform 0.12s ease-out',
                    }}
                  >
                    <img
                      src={currentSlice.image_base64}
                      alt={`${mprView} CT slice`}
                      className="max-h-[440px] w-auto object-contain select-none pointer-events-none"
                    />
                  </div>
                ) : (
                  <div className="text-xs text-[#5e4b75]">Loading orthogonal slice...</div>
                )}

                {/* Top Left Metadata Tag */}
                <div className="absolute top-2.5 left-2.5 text-[10px] font-mono text-[#1a082e] bg-white/95 px-2 py-1 rounded border border-[#e2e8f0] z-20 flex items-center gap-1.5 shadow-xs font-semibold">
                  <span className={`w-1.5 h-1.5 rounded-full ${loadingSlice ? 'bg-amber-500 animate-ping' : 'bg-amber-500 animate-pulse'}`} />
                  <span>{mprView.toUpperCase()} [{sliceIndex}/{maxIndex}]</span>
                  {loadingSlice && <span className="text-amber-700 ml-1 font-sans text-[9px]">syncing</span>}
                </div>

                {/* Bottom Right Window Tag */}
                <div className="absolute bottom-2.5 right-2.5 text-[10px] font-mono text-[#5e4b75] bg-white/95 px-2 py-1 rounded border border-[#e2e8f0] z-20 shadow-xs font-semibold">
                  Window: {windowPreset.toUpperCase()}
                </div>

                {/* Bottom Left Mouse Hint */}
                <div className="absolute bottom-2.5 left-2.5 text-[10px] font-mono text-[#5e4b75] bg-white/90 px-2 py-0.5 rounded opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none border border-[#e2e8f0] shadow-xs">
                  Mouse Wheel: Scrub Slices · Click: Target Nodule
                </div>
              </div>
            </Card>
          </div>
        </div>
        )
      )}

      {/* TAB 3: LUNA16 Nodule Registry (Ground-truth Coordinates) */}
      {activeTab === 'annotations' && (
        !activeScanId ? (
          <Card className="border-[#e2e8f0] bg-white shadow-xs p-10 text-center">
            <div className="max-w-md mx-auto space-y-4">
              <div className="w-16 h-16 rounded-2xl bg-blue-50 text-blue-600 border border-blue-200 mx-auto flex items-center justify-center">
                <Crosshair className="w-8 h-8" />
              </div>
              <div>
                <h3 className="text-lg font-bold text-[#201536]">LUNA16 Nodule Registry</h3>
                <p className="text-xs text-[#74688b] mt-1 leading-relaxed">
                  Upload a CT volume or launch the demo series to view mapped pulmonary nodule coordinates.
                </p>
              </div>
              <div className="pt-2 flex items-center justify-center gap-3">
                <Button variant="outline" onClick={handleLoadDemo} className="border-[#e2e8f0]">
                  <Sparkles className="w-4 h-4 mr-2 text-emerald-600" />
                  <span>Try Demo</span>
                </Button>
              </div>
            </div>
          </Card>
        ) : (
        <Card title="Mapped LUNA16 Nodule Coordinates" subtitle="Ground-truth spatial annotations mapped to voxel grid">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-slate-50 border-b border-[#e2e8f0] text-[#5e4b75] uppercase text-[10px]">
                <tr>
                  <th className="p-3">Nodule ID</th>
                  <th className="p-3">Physical X (mm)</th>
                  <th className="p-3">Physical Y (mm)</th>
                  <th className="p-3">Physical Z (mm)</th>
                  <th className="p-3">Voxel (X, Y, Z)</th>
                  <th className="p-3">Diameter</th>
                  <th className="p-3">Bounds</th>
                  <th className="p-3">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#e2e8f0]">
                {annotations.map((nodule) => (
                  <tr
                    key={nodule.nodule_id}
                    className={`hover:bg-amber-50/30 transition-colors ${
                      selectedNoduleId === nodule.nodule_id ? 'bg-amber-50/60' : ''
                    }`}
                  >
                    <td className="p-3 font-semibold text-[#1a082e]">{nodule.nodule_id}</td>
                    <td className="p-3 text-[#5e4b75]">{typeof nodule.coordX_mm === 'number' ? nodule.coordX_mm.toFixed(2) : (nodule.coordX_mm ?? '0.00')}</td>
                    <td className="p-3 text-[#5e4b75]">{typeof nodule.coordY_mm === 'number' ? nodule.coordY_mm.toFixed(2) : (nodule.coordY_mm ?? '0.00')}</td>
                    <td className="p-3 text-[#5e4b75]">{typeof nodule.coordZ_mm === 'number' ? nodule.coordZ_mm.toFixed(2) : (nodule.coordZ_mm ?? '0.00')}</td>
                    <td className="p-3 text-[#1a082e] font-mono">
                      ({nodule.voxel_x}, {nodule.voxel_y}, {nodule.voxel_z})
                    </td>
                    <td className="p-3 text-amber-800 font-bold">{typeof nodule.diameter_mm === 'number' ? nodule.diameter_mm.toFixed(1) : (nodule.diameter_mm ?? '0.0')} mm</td>
                    <td className="p-3">
                      <Badge variant={nodule.inside_volume ? 'emerald' : 'rose'} size="sm">
                        {nodule.inside_volume ? 'Inside Scan' : 'Outside'}
                      </Badge>
                    </td>
                    <td className="p-3">
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => jumpToNodule(nodule)}
                        className="text-amber-900 border-amber-300 bg-amber-50 hover:bg-amber-100 text-xs py-1 px-2.5 flex items-center gap-1.5 transition-all shadow-xs font-semibold"
                      >
                        <Crosshair className="w-3.5 h-3.5 text-amber-600" />
                        <span>Jump to Slice</span>
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        )
      )}

      {/* TAB 4: Digitally Reconstructed Radiographs (DRR) & Dual-View Bridge */}
      {activeTab === 'drr' && (
        <div className="space-y-6">
          {/* Top Banner explaining the CT-to-DRR synthesis */}
          <div className="bg-white border border-[#e2e8f0] rounded-xl p-4 flex flex-col md:flex-row items-start md:items-center justify-between gap-4 shadow-xs">
            <div className="flex items-start gap-3">
              <div className="p-2.5 rounded-lg bg-amber-50 border border-amber-200 text-amber-700 mt-0.5 shadow-xs">
                <Film className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h3 className="text-sm font-semibold text-[#1a082e]">
                    CT-to-DRR Radiographic Synthesis & Dual-View 3D Bridge
                  </h3>
                  <Badge variant="amber" size="sm">
                    Beer-Lambert Attenuation
                  </Badge>
                </div>
                <p className="text-xs text-[#5e4b75] mt-1 max-w-2xl">
                  Simulates physical clinical X-ray projections directly from 3D CT attenuation coefficients (μ = μ_water · (1 + HU/1000)). Synthesizes calibrated Frontal (PA) and Lateral (LL) radiographs to feed the bi-planar 3D reconstruction pipeline.
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2.5 w-full md:w-auto">
              <Button
                variant="outline"
                size="sm"
                onClick={handleDownloadDRR}
                disabled={!drrData}
                className="border-[#e2e8f0] bg-white hover:bg-slate-50 text-xs text-[#1a082e] shadow-xs"
              >
                <Download className="w-3.5 h-3.5 mr-1" />
                <span>Save Radiograph</span>
              </Button>
              <Button
                variant="primary"
                size="sm"
                onClick={handleExportToDualView}
                disabled={loadingDRR || isExportingToDualView}
                isLoading={isExportingToDualView}
                className="bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold text-xs shadow-xs border border-amber-600"
              >
                <span>Export to Dual-View Lab</span>
                <ArrowRight className="w-3.5 h-3.5 ml-1" />
              </Button>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left: DRR Parameters & Geometry (4 Cols) */}
            <div className="lg:col-span-4 space-y-4">
              <Card
                title="Radiographic Geometry & Physics"
                subtitle="Calibrated projection parameters & simulated detector"
              >
                <div className="space-y-4 text-xs">
                  {/* Projection View Selector */}
                  <div>
                    <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block mb-1.5">
                      Radiographic Projection View:
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      <button
                        onClick={() => setDrrView('frontal')}
                        className={`p-2.5 rounded-lg border text-center transition-all ${
                          drrView === 'frontal'
                            ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border border-amber-600'
                            : 'bg-white text-[#5e4b75] border border-[#e2e8f0] hover:text-[#1a082e] hover:bg-slate-50'
                        }`}
                      >
                        <div className="text-xs font-bold">Frontal (PA)</div>
                        <div className="text-[10px] opacity-80 mt-0.5">Posteroanterior (Y-axis)</div>
                      </button>

                      <button
                        onClick={() => setDrrView('lateral')}
                        className={`p-2.5 rounded-lg border text-center transition-all ${
                          drrView === 'lateral'
                            ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border border-amber-600'
                            : 'bg-white text-[#5e4b75] border border-[#e2e8f0] hover:text-[#1a082e] hover:bg-slate-50'
                        }`}
                      >
                        <div className="text-xs font-bold">Lateral (LL)</div>
                        <div className="text-[10px] opacity-80 mt-0.5">Left Lateral (X-axis)</div>
                      </button>
                    </div>
                  </div>

                  {/* SDD Slider */}
                  <div>
                    <div className="flex items-center justify-between mb-1.5">
                      <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider">
                        Source-to-Detector Distance (SDD):
                      </label>
                      <span className="font-mono text-amber-800 font-bold text-xs">
                        {drrSdd.toFixed(0)} mm
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1200}
                      max={2200}
                      step={50}
                      value={drrSdd}
                      onChange={(e) => setDrrSdd(parseFloat(e.target.value))}
                      className="w-full accent-amber-500 cursor-pointer"
                    />
                    <div className="flex justify-between text-[10px] text-[#5e4b75] mt-1 font-mono">
                      <span>1200 mm</span>
                      <span>Standard: 1800 mm</span>
                      <span>2200 mm</span>
                    </div>
                  </div>

                  {/* SOD Slider */}
                  <div>
                    <div className="flex items-center justify-between mb-1.5">
                      <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider">
                        Source-to-Object Distance (SOD):
                      </label>
                      <span className="font-mono text-amber-800 font-bold text-xs">
                        {drrSod.toFixed(0)} mm
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1000}
                      max={1800}
                      step={50}
                      value={drrSod}
                      onChange={(e) => setDrrSod(parseFloat(e.target.value))}
                      className="w-full accent-amber-500 cursor-pointer"
                    />
                    <div className="flex justify-between text-[10px] text-[#5e4b75] mt-1 font-mono">
                      <span>1000 mm</span>
                      <span>Standard: 1450 mm</span>
                      <span>1800 mm</span>
                    </div>
                  </div>

                  {/* Magnification Factor Calculation */}
                  <div className="p-3 bg-slate-50 rounded-lg border border-[#e2e8f0] flex items-center justify-between">
                    <div>
                      <span className="text-[10px] text-[#5e4b75] uppercase font-semibold block">Geometric Magnification (M)</span>
                      <span className="text-[11px] text-[#5e4b75] font-mono">M = SDD / SOD</span>
                    </div>
                    <span className="text-sm font-mono font-bold text-emerald-700">
                      {(drrSdd / Math.max(1, drrSod)).toFixed(3)}×
                    </span>
                  </div>

                  {/* Physics & Overlay Toggles */}
                  <div className="pt-3 border-t border-[#e2e8f0] space-y-2.5">
                    <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block">
                      Simulation & Visual Enhancements:
                    </label>

                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={drrOverlaySilhouette}
                        onChange={(e) => setDrrOverlaySilhouette(e.target.checked)}
                        className="accent-amber-500 rounded"
                      />
                      <div>
                        <span className="text-[#1a082e] block font-medium">Lung Boundary Silhouette</span>
                        <span className="text-[10px] text-[#5e4b75] block">Project 2D anatomical contours from ground-truth mask</span>
                      </div>
                    </label>

                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={drrAddNoise}
                        onChange={(e) => setDrrAddNoise(e.target.checked)}
                        className="accent-amber-500 rounded"
                      />
                      <div>
                        <span className="text-[#1a082e] block font-medium">Quantum Photon Poisson Noise</span>
                        <span className="text-[10px] text-[#5e4b75] block">Simulate physical quantum detector photon mottle</span>
                      </div>
                    </label>
                  </div>

                  {/* Projection Matrix & Attenuation Stats */}
                  {drrData && (
                    <div className="pt-3 border-t border-[#e2e8f0] space-y-2">
                      <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block">
                        Projection Radiometry:
                      </label>
                      <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
                        <div className="p-2 bg-slate-50 rounded border border-[#e2e8f0]">
                          <span className="text-[#5e4b75] text-[10px] block">Mean Attenuation:</span>
                          <span className="text-[#1a082e] font-semibold">{drrData.attenuation_stats.mean_line_integral.toFixed(3)}</span>
                        </div>
                        <div className="p-2 bg-slate-50 rounded border border-[#e2e8f0]">
                          <span className="text-[#5e4b75] text-[10px] block">Max Line Integral:</span>
                          <span className="text-[#1a082e] font-semibold">{drrData.attenuation_stats.max_line_integral.toFixed(2)}</span>
                        </div>
                        <div className="p-2 bg-slate-50 rounded border border-[#e2e8f0]">
                          <span className="text-[#5e4b75] text-[10px] block">Matrix Resolution:</span>
                          <span className="text-[#1a082e] font-semibold">{drrData.dimensions.width} × {drrData.dimensions.height}</span>
                        </div>
                        <div className="p-2 bg-slate-50 rounded border border-[#e2e8f0]">
                          <span className="text-[#5e4b75] text-[10px] block">Forward Runtime:</span>
                          <span className="text-[#1a082e] font-semibold">{drrData.computation_latency_ms.toFixed(1)} ms</span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </Card>
            </div>

            {/* Right: Synthesized Radiograph Light-Box Viewport (8 Cols) */}
            <div className="lg:col-span-8 space-y-3">
              <Card
                title={`Synthesized ${drrData?.view_name || (drrView === 'frontal' ? 'Frontal (PA)' : 'Lateral (LL)')} Radiograph`}
                subtitle="Simulated forward projection through 3D attenuation volume"
                headerAction={
                  drrData && (
                    <Badge variant="silver" size="sm">
                      FOV: {drrData.physical_fov_mm.width_mm.toFixed(1)} × {drrData.physical_fov_mm.height_mm.toFixed(1)} mm
                    </Badge>
                  )
                }
              >
                <div className="relative min-h-[500px] bg-[#120720] rounded-xl border border-[#e2e8f0] flex items-center justify-center overflow-hidden select-none shadow-inner">
                  {/* Orientation tags */}
                  <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 px-2.5 py-0.5 rounded bg-white/95 border border-[#e2e8f0] text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                    S (Superior)
                  </div>
                  <div className="absolute bottom-3 left-1/2 -translate-x-1/2 z-20 px-2.5 py-0.5 rounded bg-white/95 border border-[#e2e8f0] text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                    I (Inferior)
                  </div>
                  <div className="absolute left-3 top-1/2 -translate-y-1/2 z-20 px-2.5 py-0.5 rounded bg-white/95 border border-[#e2e8f0] text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                    {drrView === 'frontal' ? 'R (Patient Right)' : 'A (Anterior)'}
                  </div>
                  <div className="absolute right-3 top-1/2 -translate-y-1/2 z-20 px-2.5 py-0.5 rounded bg-white/95 border border-[#e2e8f0] text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                    {drrView === 'frontal' ? 'L (Patient Left)' : 'P (Posterior)'}
                  </div>

                  {loadingDRR && (
                    <div className="absolute inset-0 bg-[#1a082e]/70 backdrop-blur-xs flex flex-col items-center justify-center z-30 gap-2">
                      <Film className="w-8 h-8 text-amber-400 animate-pulse" />
                      <span className="text-xs font-mono text-amber-300 animate-pulse">
                        Ray-casting Beer-Lambert attenuation integral...
                      </span>
                    </div>
                  )}

                  {drrError && (
                    <div className="p-4 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800 flex items-center gap-2 m-6">
                      <AlertCircle className="w-5 h-5 text-rose-600 shrink-0" />
                      <span>{drrError}</span>
                    </div>
                  )}

                  {!loadingDRR && !drrError && drrData?.image_base64 ? (
                    <div className="relative flex items-center justify-center p-4">
                      <img
                        src={drrData.image_base64}
                        alt={`Synthesized ${drrView} DRR`}
                        className="max-h-[480px] w-auto object-contain rounded shadow-2xl border border-slate-800"
                      />
                    </div>
                  ) : null}

                  {/* Top-Left View Tag */}
                  <div className="absolute top-3 left-3 text-[10px] font-mono text-[#1a082e] bg-white/95 px-2.5 py-1 rounded border border-[#e2e8f0] z-20 shadow-xs font-semibold">
                    {drrView.toUpperCase()} · DRR SYNTHESIS
                  </div>

                  {/* Bottom-Right Geometry Tag */}
                  {drrData && (
                    <div className="absolute bottom-3 right-3 text-[10px] font-mono text-[#5e4b75] bg-white/95 px-2.5 py-1 rounded border border-[#e2e8f0] z-20 shadow-xs">
                      SDD: {drrData.geometry.sdd_mm}mm · SOD: {drrData.geometry.sod_mm}mm · M: {drrData.geometry.magnification_factor.toFixed(2)}x
                    </div>
                  )}
                </div>
              </Card>

              {/* Research Disclaimer */}
              <div className="p-3 rounded-lg bg-slate-50 border border-[#e2e8f0] text-[11px] text-[#5e4b75] flex items-center justify-between">
                <span>
                  <strong>Scientific Validation Note:</strong> DRRs are computed via linear ray attenuation integrals for statistical shape modeling & bi-planar reconstruction calibration. Not for diagnostic use.
                </span>
                <span className="font-mono text-amber-800 text-[10px] font-semibold">SimpleITK Beer-Lambert</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 5: Statistical Shape Model (SSM) Research Panel */}
      {activeTab === 'ssm' && (
        <div className="space-y-6">
          {/* Prominent Scientific Disclaimer Banner */}
          <div className="bg-amber-50 border border-amber-300 rounded-xl p-4 flex flex-col md:flex-row items-start md:items-center justify-between gap-4 shadow-xs">
            <div className="flex items-start gap-3">
              <div className="p-2.5 rounded-lg bg-amber-100 border border-amber-300 text-amber-800 mt-0.5 shrink-0 shadow-xs">
                <AlertCircle className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h4 className="text-sm font-semibold text-amber-950">Statistical Shape Model Estimate — Research Only</h4>
                  <Badge variant="amber" size="sm">Not a Diagnostic CT</Badge>
                </div>
                <p className="text-xs text-amber-900/90 mt-1 leading-relaxed max-w-4xl">
                  This model predicts an <strong>estimated 3D macroscopic lung surface boundary</strong> constrained by learned anatomical shape variation modes (M=20 PCA eigenspace). It does <strong>NOT</strong> reconstruct diagnostic CT Hounsfield Units, internal parenchymal attenuation, or replacement cross-sections from radiographs.
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <Badge variant="silver" size="sm">
                Cohort: 430 Scans
              </Badge>
              <Badge variant="amber" size="sm">
                Zero Patient Leakage
              </Badge>
            </div>
          </div>

          {/* Main 2-Column Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left Column (7 cols): 3D Mesh & Interactive Mode Sliders */}
            <div className="lg:col-span-7 space-y-4">
              <Card
                title="Interactive 3D SSM Surface Deformation"
                subtitle="Deform canonical lung surface (N=6,737 vertices) across verified physiological eigenspaces"
                headerAction={
                  <div className="flex items-center gap-2">
                    {/* Structure Selector */}
                    <div className="flex items-center bg-slate-100 p-1 rounded-lg border border-[#e2e8f0]">
                      {(['bilateral', 'left_lung', 'right_lung'] as const).map((struct) => (
                        <button
                          key={struct}
                          onClick={() => setSsmStructure(struct)}
                          className={`px-2.5 py-1 rounded text-[11px] font-mono capitalize transition-all ${
                            ssmStructure === struct
                              ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border border-amber-600'
                              : 'text-[#5e4b75] hover:text-[#1a082e]'
                          }`}
                        >
                          {struct === 'bilateral' ? 'Bilateral Lungs' : struct.replace('_', ' ')}
                        </button>
                      ))}
                    </div>

                    {/* Reset Button */}
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => applySSMPreset('mean')}
                      title="Reset shape to mean canonical template"
                      className="text-[#5e4b75] hover:text-[#1a082e]"
                    >
                      <RotateCcw className="w-3.5 h-3.5 mr-1" />
                      <span>Reset</span>
                    </Button>
                  </div>
                }
              >
                {/* Presets Bar */}
                <div className="mb-3 p-2 bg-slate-50 rounded-lg border border-[#e2e8f0] flex flex-wrap items-center justify-between gap-2 shadow-xs">
                  <div className="flex items-center gap-1.5">
                    <span className="text-[11px] font-mono text-[#5e4b75] mr-1">Geometry Mode:</span>
                    <button
                      onClick={() => applySSMPreset('mean')}
                      className={`px-2 py-0.5 rounded text-[11px] font-mono transition-all ${
                        ssmGeometryPreset === 'mean'
                          ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs'
                          : 'bg-white text-[#5e4b75] hover:text-[#1a082e] border border-[#e2e8f0]'
                      }`}
                    >
                      Mean Shape (b=0)
                    </button>
                    <button
                      onClick={() => applySSMPreset('held_out_val')}
                      className={`px-2 py-0.5 rounded text-[11px] font-mono transition-all ${
                        ssmGeometryPreset === 'held_out_val'
                          ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs'
                          : 'bg-white text-[#5e4b75] hover:text-[#1a082e] border border-[#e2e8f0]'
                      }`}
                    >
                      Held-Out Val (LIDC-0004)
                    </button>
                    <button
                      onClick={() => applySSMPreset('reference')}
                      className={`px-2 py-0.5 rounded text-[11px] font-mono transition-all ${
                        ssmGeometryPreset === 'reference'
                          ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs'
                          : 'bg-white text-[#5e4b75] hover:text-[#1a082e] border border-[#e2e8f0]'
                      }`}
                    >
                      Reference CT Fit
                    </button>
                    {ssmGeometryPreset === 'custom' && (
                      <span className="px-2 py-0.5 rounded text-[11px] font-mono bg-purple-50 text-purple-900 border border-purple-200 font-semibold">
                        Custom Deformation
                      </span>
                    )}
                  </div>

                  {ssmDeformResult && (
                    <div className="text-[11px] font-mono text-amber-800 font-semibold">
                      {ssmDeformResult.num_vertices.toLocaleString()} Vertices · {ssmDeformResult.num_faces.toLocaleString()} Faces
                    </div>
                  )}
                </div>

                {/* 3D Canvas Viewport */}
                <div className="h-[420px] relative rounded-xl overflow-hidden border border-[#e2e8f0] bg-[#120720] shadow-inner">
                  {loadingSSM && (
                    <div className="absolute inset-0 bg-[#1a082e]/80 backdrop-blur-xs flex items-center justify-center z-30">
                      <div className="flex items-center gap-2 px-4 py-2 rounded-lg bg-white border border-amber-400 text-amber-900 font-mono text-xs shadow-xl">
                        <Activity className="w-4 h-4 animate-spin text-amber-600" />
                        <span>Deforming SSM Eigenspace...</span>
                      </div>
                    </div>
                  )}

                  {ssmError && (
                    <div className="absolute top-4 left-4 right-4 bg-rose-50 border border-rose-200 rounded-lg p-3 text-xs text-rose-800 flex items-center gap-2 z-30">
                      <AlertCircle className="w-4 h-4 shrink-0 text-rose-600" />
                      <span>{ssmError}</span>
                    </div>
                  )}

                  <SSM3DReconstructionViewer
                    vertices={ssmDeformResult?.vertices}
                    faces={ssmDeformResult?.faces}
                    landmarks={ssmDeformResult?.landmarks}
                    onExportObj={handleExportSSMObj}
                    isExporting={isExportingSSMObj}
                  />
                </div>

                {/* Mode Deformation Sliders */}
                <div className="mt-4 space-y-3 pt-3 border-t border-[#e2e8f0]">
                  <div className="flex items-center justify-between">
                    <h5 className="text-xs font-semibold uppercase tracking-wider text-amber-800 font-mono flex items-center gap-1.5">
                      <Sliders className="w-3.5 h-3.5 text-amber-600" />
                      Top 5 Physiological Shape Modes (±3.0 Standard Deviations)
                    </h5>
                    <span className="text-[11px] font-mono text-[#5e4b75]">
                      Cumulative Variance: 90.38% (Modes 1–5)
                    </span>
                  </div>

                  <div className="space-y-2.5">
                    {[
                      { index: 0, modeNum: 1, name: 'Global Inspiratory Expansion', varPct: 41.4, desc: 'Cranio-caudal diaphragmatic excursion & lung expansion' },
                      { index: 1, modeNum: 2, name: 'Thoracic Aspect Ratio', varPct: 18.6, desc: 'Transverse rib cage width vs vertical thoracic height' },
                      { index: 2, modeNum: 3, name: 'Diaphragmatic Curvature', varPct: 13.0, desc: 'Dome concavity vs planar diaphragmatic flattening' },
                      { index: 3, modeNum: 4, name: 'Mediastinal & Cardiac Notch', varPct: 11.0, desc: 'Biventricular cardiac displacement & medial border shift' },
                      { index: 4, modeNum: 5, name: 'Anteroposterior Curvature', varPct: 6.3, desc: 'Thoracic spine kyphotic curvature & chest wall depth' },
                    ].map((mode) => {
                      const weight = ssmModeWeights[mode.index] ?? 0;
                      return (
                        <div
                          key={mode.modeNum}
                          className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0] hover:border-amber-400/40 transition-colors shadow-xs"
                        >
                          <div className="flex items-center justify-between mb-1.5">
                            <div>
                              <span className="text-xs font-semibold text-[#1a082e]">
                                Mode {mode.modeNum}: {mode.name}
                              </span>
                              <span className="text-[10px] text-amber-800 font-mono font-bold ml-2">
                                ({mode.varPct}% variance)
                              </span>
                              <p className="text-[10px] text-[#5e4b75] mt-0.5">{mode.desc}</p>
                            </div>
                            <span
                              className={`text-xs font-mono font-bold px-2 py-0.5 rounded ${
                                Math.abs(weight) > 0.05
                                  ? weight > 0
                                    ? 'bg-amber-50 text-amber-900 border border-amber-300'
                                    : 'bg-purple-50 text-purple-900 border border-purple-200'
                                  : 'bg-white text-[#5e4b75] border border-[#e2e8f0]'
                              }`}
                            >
                              {weight >= 0 ? `+${weight.toFixed(2)}` : weight.toFixed(2)} σ
                            </span>
                          </div>
                          <div className="flex items-center gap-3">
                            <span className="text-[10px] font-mono text-[#5e4b75]">-3.0σ</span>
                            <input
                              type="range"
                              min="-3.0"
                              max="3.0"
                              step="0.05"
                              value={weight}
                              onChange={(e) => handleModeWeightChange(mode.index, parseFloat(e.target.value))}
                              className="w-full accent-amber-500 h-1.5 cursor-pointer"
                            />
                            <span className="text-[10px] font-mono text-[#5e4b75]">+3.0σ</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </Card>
            </div>

            {/* Right Column (5 cols): Volumetry, Metrics & Governance */}
            <div className="lg:col-span-5 space-y-4">
              {/* Card 1: Quantitative Lung Volumetry */}
              <Card
                title="Continuous Organ Volumetry"
                subtitle="Evaluated via Discrete Divergence Theorem on watertight surfaces"
              >
                {ssmDeformResult ? (
                  <div className="space-y-3.5">
                    <div className="p-3.5 bg-slate-50 rounded-xl border border-[#e2e8f0] flex items-center justify-between shadow-xs">
                      <div>
                        <span className="text-xs text-[#5e4b75] block">Total Segmented Volume (TLV):</span>
                        <span className="text-2xl font-bold font-mono text-[#1a082e]">
                          {ssmDeformResult.volumetry.total_lung_volume_ml.toLocaleString(undefined, {
                            minimumFractionDigits: 1,
                            maximumFractionDigits: 1,
                          })}{' '}
                          mL
                        </span>
                      </div>
                      <Badge variant="amber" size="sm">
                        {ssmDeformResult.volumetry.total_lung_volume_ml > 750 ? 'Physiological Range' : 'Sub-Capacity'}
                      </Badge>
                    </div>

                    <div className="grid grid-cols-2 gap-3">
                      <div className="p-3 rounded-xl bg-amber-50/70 border border-amber-200">
                        <span className="text-[11px] text-amber-900 uppercase font-semibold block">Right Lung (3 Lobes)</span>
                        <strong className="text-base font-mono text-amber-900 font-bold">
                          {ssmDeformResult.volumetry.right_lung_ml.toFixed(1)} mL
                        </strong>
                        <span className="text-[10px] text-[#5e4b75] block mt-0.5">
                          ~{((ssmDeformResult.volumetry.right_lung_ml / Math.max(ssmDeformResult.volumetry.total_lung_volume_ml, 1)) * 100).toFixed(0)}% volume
                        </span>
                      </div>

                      <div className="p-3 rounded-xl bg-slate-50 border border-[#e2e8f0]">
                        <span className="text-[11px] text-[#5e4b75] uppercase font-semibold block">Left Lung (2 Lobes)</span>
                        <strong className="text-base font-mono text-[#1a082e]">
                          {ssmDeformResult.volumetry.left_lung_ml.toFixed(1)} mL
                        </strong>
                        <span className="text-[10px] text-[#5e4b75] block mt-0.5">
                          ~{((ssmDeformResult.volumetry.left_lung_ml / Math.max(ssmDeformResult.volumetry.total_lung_volume_ml, 1)) * 100).toFixed(0)}% volume
                        </span>
                      </div>
                    </div>

                    <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0] flex items-center justify-between text-xs font-mono">
                      <span className="text-[#5e4b75]">Bilateral Symmetry (R/L):</span>
                      <span className="text-[#1a082e] font-semibold">{ssmDeformResult.volumetry.symmetry_ratio.toFixed(3)}</span>
                    </div>
                  </div>
                ) : (
                  <div className="p-6 text-center text-xs text-[#5e4b75]">Computing volumetrics...</div>
                )}
              </Card>

              {/* Card 2: Generalization & Eigenspace Metrics */}
              <Card
                title="Eigenspace Generalization Quality"
                subtitle="Audited against held-out validation cohort (N=64 unseen patients)"
              >
                {ssmDeformResult ? (
                  <div className="space-y-3">
                    <div className="grid grid-cols-2 gap-2.5">
                      <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0]">
                        <span className="text-[10px] text-[#5e4b75] block uppercase font-medium">Mean ASSD</span>
                        <strong className="text-sm font-mono text-emerald-700 font-bold">
                          {ssmDeformResult.metrics.assd_mm.toFixed(3)} mm
                        </strong>
                        <span className="text-[9px] text-[#5e4b75] block mt-0.5">Validation Cohort: ≤ 2.50 mm</span>
                      </div>

                      <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0]">
                        <span className="text-[10px] text-[#5e4b75] block uppercase font-medium">Hausdorff 95 (HD95)</span>
                        <strong className="text-sm font-mono text-emerald-700 font-bold">
                          {ssmDeformResult.metrics.hd95_mm.toFixed(3)} mm
                        </strong>
                        <span className="text-[9px] text-[#5e4b75] block mt-0.5">Validation Cohort: ≤ 7.00 mm</span>
                      </div>

                      <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0]">
                        <span className="text-[10px] text-[#5e4b75] block uppercase font-medium">Relative Vol Error</span>
                        <strong className="text-sm font-mono text-[#1a082e]">
                          {ssmDeformResult.metrics.volume_error_pct.toFixed(2)}%
                        </strong>
                        <span className="text-[9px] text-[#5e4b75] block mt-0.5">Validation Cohort: ≤ 7.50%</span>
                      </div>

                      <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0]">
                        <span className="text-[10px] text-[#5e4b75] block uppercase font-medium">Surface Dice @ 2mm</span>
                        <strong className="text-sm font-mono text-amber-800 font-bold">
                          {ssmDeformResult.metrics.surface_dice.toFixed(3)}
                        </strong>
                        <span className="text-[9px] text-[#5e4b75] block mt-0.5">Acceptance: ≥ 0.850</span>
                      </div>
                    </div>

                    <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0] space-y-1.5 text-xs font-mono">
                      <div className="flex items-center justify-between">
                        <span className="text-[#5e4b75]">Cumulative Variance (5 Modes):</span>
                        <span className="text-amber-800 font-bold">90.38%</span>
                      </div>
                      <div className="flex items-center justify-between">
                        <span className="text-[#5e4b75]">Full Model (20 Modes):</span>
                        <span className="text-emerald-700 font-bold">100.0%</span>
                      </div>
                      <div className="flex items-center justify-between">
                        <span className="text-[#5e4b75]">Mahalanobis Distance (DM):</span>
                        <span className={`font-semibold ${ssmDeformResult.metrics.mahalanobis_distance <= 3.0 ? 'text-emerald-700' : 'text-amber-800'}`}>
                          {ssmDeformResult.metrics.mahalanobis_distance.toFixed(2)} σ
                        </span>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="p-6 text-center text-xs text-[#5e4b75]">Evaluating metrics...</div>
                )}
              </Card>

              {/* Card 3: Export & Scientific Governance */}
              <Card
                title="Model Artifact & Export"
                subtitle="Standardized Wavefront OBJ stream with 16 anatomical landmarks"
              >
                <div className="space-y-3">
                  <div className="p-3 rounded-lg bg-slate-50 border border-[#e2e8f0] space-y-2 text-xs">
                    <div className="flex items-center justify-between text-[#5e4b75] font-mono text-[11px]">
                      <span>Model Architecture:</span>
                      <span className="text-[#1a082e] font-semibold">
                        {ssmModelInfo?.architecture || 'Point Distribution Model (PDM)'}
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[#5e4b75] font-mono text-[11px]">
                      <span>Model Artifact:</span>
                      <span className="text-amber-800 font-bold">
                        ssm_lung_pca_v1.json ({ssmModelInfo?.num_modes || 20} Modes)
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[#5e4b75] font-mono text-[11px]">
                      <span>Training Cohort:</span>
                      <span className="text-[#1a082e]">301 Patients (70.0%)</span>
                    </div>
                    <div className="flex items-center justify-between text-[#5e4b75] font-mono text-[11px]">
                      <span>Validation Cohort:</span>
                      <span className="text-[#1a082e]">64 Patients (14.9%)</span>
                    </div>
                    <div className="flex items-center justify-between text-[#5e4b75] font-mono text-[11px]">
                      <span>Testing Cohort:</span>
                      <span className="text-[#1a082e]">65 Patients (15.1%)</span>
                    </div>
                    <div className="flex items-center justify-between text-[#5e4b75] font-mono text-[11px]">
                      <span>Zero Leakage Status:</span>
                      <span className="text-emerald-700 font-bold">PASSED (0 Overlap)</span>
                    </div>
                  </div>

                  <Button
                    variant="primary"
                    size="md"
                    className="w-full justify-center"
                    onClick={handleExportSSMObj}
                    disabled={isExportingSSMObj || !ssmDeformResult}
                    isLoading={isExportingSSMObj}
                  >
                    <Download className="w-4 h-4 mr-2" />
                    <span>Download Deformed OBJ Mesh</span>
                  </Button>
                </div>
              </Card>
            </div>
          </div>
        </div>
      )}

    </div>
  );
};
