import React, { useEffect, useState, useRef, useCallback, ChangeEvent } from 'react';
import { useNavigate, useSearchParams, useLocation } from 'react-router-dom';
import {
  Box,
  Layers,
  UploadCloud,
  CheckCircle2,
  AlertCircle,
  Crosshair,
  Film,
  Activity,
  Maximize2,
  Sparkles,
  X,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { Badge } from '@/components/common/Badge';
import { DisclaimerBanner } from '@/components/common/DisclaimerBanner';
import { ThreeMeshCanvas } from './ThreeMeshCanvas';
import { CTGuideTip } from './components/CTGuideTip';
import { CTVolumetryAndDensitySidebar } from './components/CTVolumetryAndDensitySidebar';
import { CTMPRPanel } from './components/CTMPRPanel';
import { CTNoduleRegistryPanel } from './components/CTNoduleRegistryPanel';
import { CTDRRStudioPanel } from './components/CTDRRStudioPanel';
import { ctApi } from '@/services/api/ctApi';
import {
  CTAnnotationItem,
  CTDRRScreenResponse,
  CTHUProfileResponse,
  CTMeasurementResponse,
  CTMeshQualityResponse,
  CTMetadataResponse,
  CTSliceResponse,
  DRRProjectionResponse,
} from '@/types/ct';
import { useHistoryStore, HistoryItem } from '@/store/useHistoryStore';
import { useAppStore } from '@/store/useAppStore';
import { ExaminationProvenance } from '@/types/examination';

const ANATOMY_ITEMS = [
  { id: 'lungs', label: 'Bilateral Lungs', tag: '3,4', hint: 'Both left and right lung lobes' },
  { id: 'left_lung', label: 'Left Lung', tag: '3', hint: 'Isolate left lung surface' },
  { id: 'right_lung', label: 'Right Lung', tag: '4', hint: 'Isolate right lung surface' },
  { id: 'heart', label: 'Heart', tag: '2', hint: 'Cardiac reference silhouette' },
  { id: 'airways', label: 'Airways', tag: '5', hint: 'Trachea & main bronchi' },
  { id: 'all_organs', label: 'All Organs', tag: '2-5', hint: 'Combined thoracic anatomy' },
];

export const CTExplorerPage: React.FC = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const rawTab = searchParams.get('tab');
  const initialTab: '3d' | 'mpr' | 'annotations' | 'drr' =
    rawTab === 'mpr' || rawTab === 'annotations' || rawTab === 'drr' ? rawTab : '3d';
  const initialView = (searchParams.get('view') as 'axial' | 'coronal' | 'sagittal') || 'axial';
  const initialStructure = searchParams.get('structure') || 'lungs';
  const initialAudit = searchParams.get('audit') === 'true' || searchParams.get('tab') === 'verification';
  const isDemoParam = searchParams.get('demo') === 'true';

  const restoredState = location.state?.restoredItem as HistoryItem | undefined;

  const [activeScanId, setActiveScanId] = useState<string | null>(
    restoredState?.data?.scanId || (isDemoParam ? 'demo_thoracic_scan' : null)
  );
  const [provenance, setProvenance] = useState<ExaminationProvenance | null>(
    restoredState ? 'RESTORED_EXAMINATION' : isDemoParam ? 'DEMO_EXAMINATION' : null
  );
  const [activeTab, setActiveTab] = useState<'3d' | 'mpr' | 'annotations' | 'drr'>(initialTab);
  const [showScanSpecs, setShowScanSpecs] = useState<boolean>(false);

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

  // DRR Radiographic Bridge States
  const [drrView, setDrrView] = useState<'frontal' | 'lateral'>('frontal');
  const [drrSdd, setDrrSdd] = useState<number>(1800.0);
  const [drrSod, setDrrSod] = useState<number>(1450.0);
  const [drrOverlaySilhouette, setDrrOverlaySilhouette] = useState<boolean>(false);
  const [drrAddNoise, setDrrAddNoise] = useState<boolean>(false);
  const [drrRotationDeg, setDrrRotationDeg] = useState<number>(0);
  const [drrTiltDeg, setDrrTiltDeg] = useState<number>(0);
  const [drrSlabThicknessPct, setDrrSlabThicknessPct] = useState<number>(100);
  const [drrSlabCenterPct, setDrrSlabCenterPct] = useState<number>(50);
  const [drrVirtualPathology, setDrrVirtualPathology] = useState<string>('');
  const [showProjectedNodules, setShowProjectedNodules] = useState<boolean>(true);
  const [drrData, setDrrData] = useState<DRRProjectionResponse | null>(null);
  const [loadingDRR, setLoadingDRR] = useState<boolean>(false);
  const [drrError, setDrrError] = useState<string | null>(null);
  const [isExportingToDualView, setIsExportingToDualView] = useState<boolean>(false);
  const [huProfile, setHuProfile] = useState<CTHUProfileResponse | null>(null);
  const [drrAiResult, setDrrAiResult] = useState<CTDRRScreenResponse | null>(null);
  const [screeningDrrAi, setScreeningDrrAi] = useState<boolean>(false);
  const [exportingTrainingSample, setExportingTrainingSample] = useState<boolean>(false);
  const [ct3dGradCamGrid, setCt3dGradCamGrid] = useState<number[][] | null>(null);
  const [ct3dGradCamDisease, setCt3dGradCamDisease] = useState<string | null>(null);

  const addHistoryItem = useHistoryStore((state) => state.addHistoryItem);
  const lastLoggedScanRef = useRef<string | null>(null);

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
    setHuProfile(null);
    setDrrAiResult(null);
    setCt3dGradCamGrid(null);
    setCt3dGradCamDisease(null);
    setSelectedNoduleId(null);
    setShowScanSpecs(false);
  };

  // 1. Load Scan Metadata, Annotations, Measurements
  useEffect(() => {
    setDrrAiResult(null);
    setCt3dGradCamGrid(null);
    setCt3dGradCamDisease(null);
    if (!activeScanId) {
      setMetadata(null);
      setAnnotations([]);
      setMeasurements(null);
      setMeshQuality(null);
      setHuProfile(null);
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
            const tlVolume =
              meas?.lungs?.total_lung_volume_ml != null
                ? `${meas.lungs.total_lung_volume_ml.toFixed(1)} mL`
                : 'Computed';
            addHistoryItem({
              type: 'ct_session',
              filename: `CT Vol: ${activeScanId}`,
              resultSummary: `SimpleITK Segmentation: ${tlVolume} (L: ${
                meas?.lungs?.left_lung_ml?.toFixed(1) || '0.0'
              } mL, R: ${meas?.lungs?.right_lung_ml?.toFixed(1) || '0.0'} mL)`,
              provenance: provenance || 'NEW_EXAMINATION',
              data: {
                scanId: activeScanId,
                dimensions: meta.dimensions,
                spacing_mm: meta.spacing_mm,
                measurements: meas,
              },
            });
          }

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
    ctApi
      .getMeshQuality(activeScanId, selectedStructure)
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

  // In-memory slice cache to keep 60 FPS PACS scrubbing
  const sliceCacheRef = useRef<Map<string, CTSliceResponse>>(new Map());

  // 2. Load 2D Slice with prefetch
  useEffect(() => {
    if (activeTab !== 'mpr' || !activeScanId) return;

    const cacheKey = `${activeScanId}:${mprView}:${sliceIndex}:${windowPreset}:${overlayMask}:${showNodules}`;
    if (sliceCacheRef.current.has(cacheKey)) {
      setCurrentSlice(sliceCacheRef.current.get(cacheKey)!);
      setLoadingSlice(false);
      return;
    }

    let isCancelled = false;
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

    for (const d of [1, -1, 2, -2]) {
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

    const hasExtendedDrrParams =
      drrRotationDeg !== 0 ||
      drrTiltDeg !== 0 ||
      drrSlabThicknessPct !== 100 ||
      drrSlabCenterPct !== 50 ||
      Boolean(drrVirtualPathology);

    const drrRequest = hasExtendedDrrParams
      ? ctApi.getDRR(
          activeScanId,
          drrView,
          drrSdd,
          drrSod,
          drrOverlaySilhouette,
          drrAddNoise,
          drrRotationDeg,
          drrTiltDeg,
          drrSlabThicknessPct,
          drrSlabCenterPct,
          drrVirtualPathology || undefined
        )
      : ctApi.getDRR(activeScanId, drrView, drrSdd, drrSod, drrOverlaySilhouette, drrAddNoise);

    drrRequest
      .then((data) => {
        if (!isCancelled) setDrrData(data);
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
  }, [
    activeScanId,
    activeTab,
    drrView,
    drrSdd,
    drrSod,
    drrOverlaySilhouette,
    drrAddNoise,
    drrRotationDeg,
    drrTiltDeg,
    drrSlabThicknessPct,
    drrSlabCenterPct,
    drrVirtualPathology,
  ]);

  // Refresh HU density profile when virtual pathology simulator changes
  useEffect(() => {
    if (!activeScanId || typeof ctApi.getHuProfile !== 'function') return;
    let isCancelled = false;
    ctApi
      .getHuProfile(activeScanId, drrVirtualPathology || undefined)
      .then((res) => {
        if (!isCancelled) setHuProfile(res);
      })
      .catch(() => {});
    return () => {
      isCancelled = true;
    };
  }, [activeScanId, drrVirtualPathology]);

  const handleExportToDualView = async () => {
    if (!activeScanId) return;
    setIsExportingToDualView(true);
    try {
      const hasExtendedDrrParams =
        drrRotationDeg !== 0 ||
        drrTiltDeg !== 0 ||
        drrSlabThicknessPct !== 100 ||
        drrSlabCenterPct !== 50 ||
        Boolean(drrVirtualPathology);

      const [frontalDRR, lateralDRR] = await Promise.all([
        drrView === 'frontal' && drrData
          ? Promise.resolve(drrData)
          : hasExtendedDrrParams
          ? ctApi.getDRR(
              activeScanId,
              'frontal',
              drrSdd,
              drrSod,
              false,
              drrAddNoise,
              drrRotationDeg,
              drrTiltDeg,
              drrSlabThicknessPct,
              drrSlabCenterPct,
              drrVirtualPathology || undefined
            )
          : ctApi.getDRR(activeScanId, 'frontal', drrSdd, drrSod, false, drrAddNoise),
        drrView === 'lateral' && drrData
          ? Promise.resolve(drrData)
          : hasExtendedDrrParams
          ? ctApi.getDRR(
              activeScanId,
              'lateral',
              drrSdd,
              drrSod,
              false,
              drrAddNoise,
              drrRotationDeg,
              drrTiltDeg,
              drrSlabThicknessPct,
              drrSlabCenterPct,
              drrVirtualPathology || undefined
            )
          : ctApi.getDRR(activeScanId, 'lateral', drrSdd, drrSod, false, drrAddNoise),
      ]);

      navigate('/xray', {
        state: {
          frontalUrl: frontalDRR.image_base64,
          lateralUrl: lateralDRR.image_base64,
          openTab: '3d',
          sourceScanId: activeScanId,
        },
      });
    } catch (err: any) {
      alert(`Export failed: ${err.message || 'Could not synthesize dual-view projections'}`);
    } finally {
      setIsExportingToDualView(false);
    }
  };

  const handleScreenDrrWithAi = async () => {
    if (!activeScanId || typeof ctApi.screenDRRWithAI !== 'function') return;
    setScreeningDrrAi(true);
    setDrrError(null);
    try {
      const res = await ctApi.screenDRRWithAI(activeScanId, {
        sdd_mm: drrSdd,
        sod_mm: drrSod,
        rotation_deg: drrRotationDeg,
        tilt_deg: drrTiltDeg,
        slab_thickness_pct: drrSlabThicknessPct,
        slab_center_pct: drrSlabCenterPct,
        add_noise: drrAddNoise,
        virtual_pathology: drrVirtualPathology || undefined,
      });
      setDrrAiResult(res);
      if (drrView === 'frontal') {
        setDrrData(res.drr);
      }
      if (res.regional_hu) {
        setHuProfile(res.regional_hu);
      }
      setCt3dGradCamGrid(res.active_gradcam?.heatmap_grid || null);
      setCt3dGradCamDisease(res.active_gradcam?.disease || null);
    } catch (err: any) {
      setDrrError(err.message || 'AI screening of synthesized CT-DRR failed.');
    } finally {
      setScreeningDrrAi(false);
    }
  };

  const handleExportTrainingSample = async () => {
    if (!activeScanId || typeof ctApi.generateTrainingSample !== 'function') return;
    setExportingTrainingSample(true);
    try {
      const bundle = await ctApi.generateTrainingSample(activeScanId, {
        rotation_deg: drrRotationDeg,
        tilt_deg: drrTiltDeg,
        add_noise: drrAddNoise,
        virtual_pathology: drrVirtualPathology || undefined,
      });
      const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${activeScanId}_ml_training_bundle_${Date.now()}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err: any) {
      alert(`Training export failed: ${err.message || 'Could not generate training sample'}`);
    } finally {
      setExportingTrainingSample(false);
    }
  };

  const handleDownloadDRR = () => {
    if (!drrData?.image_base64) return;
    const a = document.createElement('a');
    a.href = drrData.image_base64;
    a.download = `drr_${activeScanId}_${drrView}_${Date.now()}.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const handleUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || !e.target.files[0]) return;
    const file = e.target.files[0];

    setIsUploading(true);
    setUploadError(null);

    try {
      const resp = await ctApi.uploadCT(file);
      setActiveScanId(resp.scan_id);
      setProvenance('NEW_EXAMINATION');
    } catch (err: any) {
      setUploadError(err.message || 'CT volume ingestion failed.');
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const jumpToNodule = useCallback(
    (nodule: CTAnnotationItem, targetView?: 'axial' | 'coronal' | 'sagittal') => {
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
    },
    [mprView, metadata?.dimensions]
  );

  const handleSelectNodule = useCallback(
    (noduleId: string) => {
      setSelectedNoduleId(noduleId);
      const found = annotations.find((n) => n.nodule_id === noduleId);
      if (found) {
        jumpToNodule(found);
        useAppStore.getState().addNotification('info', `Centered MPR slicer on Nodule ${found.nodule_id}`);
      }
    },
    [annotations, jumpToNodule]
  );

  const stepSlice = (delta: number) => {
    setSliceIndex((prev) => Math.max(0, Math.min(prev + delta, maxIndex)));
  };

  const handleMprWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    stepSlice(e.deltaY < 0 ? 1 : -1);
  };

  useEffect(() => {
    if (!isCinePlaying || activeTab !== 'mpr') return;
    const interval = setInterval(() => {
      setSliceIndex((prev) => (prev >= maxIndex ? 0 : prev + 1));
    }, 90);
    return () => clearInterval(interval);
  }, [isCinePlaying, activeTab, maxIndex]);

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

  const isSelectedStructureNative = metadata
    ? selectedStructure === 'lungs' ||
      selectedStructure === 'all_organs' ||
      metadata.labels_present.includes(
        selectedStructure === 'heart'
          ? 2
          : selectedStructure === 'airways'
          ? 5
          : selectedStructure === 'left_lung'
          ? 3
          : selectedStructure === 'right_lung'
          ? 4
          : -1
      )
    : true;

  return (
    <div className="space-y-5">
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
              Interactive 3D &amp; MPR
            </Badge>
          </h2>
          <p className="text-xs text-[#5e4b75] mt-0.5">
            Explore 3D lung anatomy, inspect 2D slices, locate nodules, and simulate chest X-rays.
          </p>
        </div>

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
              <span className="text-[10px] text-[#74688b]">Scan:</span>
              <span className="font-semibold">
                {activeScanId === 'demo_thoracic_scan' ? 'LUNA16 Demo Series' : activeScanId}
              </span>
              <button
                onClick={handleExitDemo}
                title="Close active scan"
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

      {/* Compact Provenance & Scan Summary Strip (technical specs collapsible) */}
      {(provenance || metadata) && (
        <div className="bg-white border border-[#e2e8f0] rounded-xl px-4 py-2.5 shadow-xs space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              {provenance === 'DEMO_EXAMINATION' && (
                <Badge variant="amber" size="sm">
                  Demo Dataset
                </Badge>
              )}
              {provenance === 'RESTORED_EXAMINATION' && (
                <Badge variant="emerald" size="sm">
                  Restored Session
                </Badge>
              )}
              {metadata && (
                <>
                  <Badge variant={metadata.geometry_validation.status === 'PASSED' ? 'emerald' : 'rose'} size="sm">
                    <CheckCircle2 className="w-3 h-3 mr-1" />
                    Geometry {metadata.geometry_validation.status}
                  </Badge>
                  <span className="text-xs text-[#5e4b75]">
                    <strong className="text-[#1a082e]">{metadata.annotation_count}</strong> mapped nodules
                  </span>
                </>
              )}
            </div>

            <div className="flex items-center gap-3">
              {metadata && (
                <button
                  type="button"
                  onClick={() => setShowScanSpecs((v) => !v)}
                  className="text-[11px] font-medium text-[#5e4b75] hover:text-[#1a082e] flex items-center gap-1"
                >
                  <span>{showScanSpecs ? 'Hide Scan Specs' : 'Scan Specs'}</span>
                  {showScanSpecs ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                </button>
              )}
              {provenance === 'DEMO_EXAMINATION' && activeScanId && (
                <button
                  type="button"
                  onClick={handleExitDemo}
                  className="text-amber-800 hover:text-amber-950 text-xs font-semibold underline"
                >
                  Exit Demo
                </button>
              )}
              {provenance === 'RESTORED_EXAMINATION' && activeScanId && (
                <button
                  type="button"
                  onClick={handleExitDemo}
                  className="text-emerald-800 hover:text-emerald-950 text-xs font-semibold underline"
                >
                  Close Session
                </button>
              )}
            </div>
          </div>

          {showScanSpecs && metadata && (
            <div className="pt-2 border-t border-[#f1f5f9] grid grid-cols-2 md:grid-cols-4 gap-2 text-[11px] font-mono text-[#5e4b75]">
              <div>
                <span className="text-[10px] uppercase block text-[#74688b]">Voxel Grid</span>
                <strong className="text-[#1a082e]">
                  {metadata.dimensions.x} × {metadata.dimensions.y} × {metadata.dimensions.z}
                </strong>
              </div>
              <div>
                <span className="text-[10px] uppercase block text-[#74688b]">Slice Spacing</span>
                <strong className="text-[#1a082e]">
                  {(metadata.spacing_mm ?? []).map((s) => (typeof s === 'number' ? s.toFixed(2) : String(s))).join(' × ')} mm
                </strong>
              </div>
              <div>
                <span className="text-[10px] uppercase block text-[#74688b]">Organs Segmented</span>
                <strong className="text-[#1a082e]">
                  {metadata.labels_present.length > 0
                    ? metadata.labels_present
                        .map((l) => (l === 2 ? 'Heart' : l === 3 ? 'Left Lung' : l === 4 ? 'Right Lung' : l === 5 ? 'Airway' : `L${l}`))
                        .filter((v, i, a) => a.indexOf(v) === i)
                        .join(', ')
                    : 'None'}
                </strong>
              </div>
              <div>
                <span className="text-[10px] uppercase block text-[#74688b]">Engine</span>
                <strong className="text-[#1a082e]">SimpleITK</strong>
              </div>
            </div>
          )}
        </div>
      )}

      {uploadError && (
        <div className="p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
          <span>{uploadError}</span>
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
          <span>3D Mesh &amp; Volumetry</span>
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
          <span>DRR Synthesis &amp; 3D Bridge</span>
        </button>
      </div>

      {/* Unified Empty State when no CT scan is loaded */}
      {!activeScanId ? (
        <Card className="border-[#e2e8f0] bg-white shadow-xs p-10 text-center">
          <div className="max-w-lg mx-auto space-y-5">
            <div className="w-16 h-16 rounded-2xl bg-emerald-50 text-emerald-600 border border-emerald-200 mx-auto flex items-center justify-center">
              <Box className="w-8 h-8" />
            </div>
            <div>
              <h3 className="text-lg font-bold text-[#201536]">3D CT Explorer</h3>
              <p className="text-xs text-[#74688b] mt-1 leading-relaxed">
                Upload a CT volume to begin exploring its anatomy, or load the interactive LUNA16 demonstration chest scan.
              </p>
            </div>

            <div className="flex flex-col sm:flex-row items-center justify-center gap-3">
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

            <div className="pt-5 border-t border-[#f1f5f9] grid grid-cols-1 sm:grid-cols-3 gap-3 text-left text-xs text-[#5e4b75]">
              <div className="p-3 rounded-xl bg-slate-50 border border-[#e2e8f0]">
                <strong className="text-[#201536] block font-semibold mb-1">1. 3D Organ Surface</strong>
                Rotate lungs, airways, and detected nodules in interactive 3D.
              </div>
              <div className="p-3 rounded-xl bg-slate-50 border border-[#e2e8f0]">
                <strong className="text-[#201536] block font-semibold mb-1">2. Slice Scrubber</strong>
                Scroll smoothly through Axial, Coronal, and Sagittal views.
              </div>
              <div className="p-3 rounded-xl bg-slate-50 border border-[#e2e8f0]">
                <strong className="text-[#201536] block font-semibold mb-1">3. Virtual X-Ray AI</strong>
                Synthesize DRR X-rays and map AI focus onto 3D lungs.
              </div>
            </div>
          </div>
        </Card>
      ) : (
        <div key={activeTab} className="animate-panel-enter">
          {/* TAB 1: 3D Interactive Mesh & Volumetry */}
          {activeTab === '3d' && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-8 space-y-4">
                <Card
                  title="3D CT Lung & Anatomy Viewer"
                  subtitle="Drag to rotate, scroll to zoom, and click any glowing nodule sphere"
                  headerAction={
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => setViewRendererMode('three')}
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition flex items-center gap-1.5 ${
                          viewRendererMode === 'three'
                            ? 'bg-blue-600 text-white shadow-xs'
                            : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                        }`}
                      >
                        <Box className="w-3.5 h-3.5" />
                        <span>3D Surface</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setViewRendererMode('workstation')}
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition flex items-center gap-1.5 ${
                          viewRendererMode === 'workstation'
                            ? 'bg-blue-600 text-white shadow-xs'
                            : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                        }`}
                      >
                        <Layers className="w-3.5 h-3.5" />
                        <span>Workstation (MPR)</span>
                      </button>
                      {viewRendererMode === 'workstation' && (
                        <a
                          href={ctApi.getInteractiveViewerUrl(activeScanId)}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="ml-1 text-xs text-blue-600 hover:text-blue-800 font-semibold flex items-center gap-1 hover:underline"
                          title="Open workstation in new tab"
                        >
                          <Maximize2 className="w-3.5 h-3.5" />
                        </a>
                      )}
                    </div>
                  }
                >
                  {/* Clean Segmented Organ Selector */}
                  <div className="flex flex-wrap items-center gap-1.5 mb-3 pb-3 border-b border-[#f1f5f9]">
                    <span className="text-[11px] font-semibold text-[#5e4b75] mr-1">Focus Organ:</span>
                    {ANATOMY_ITEMS.map((item) => {
                      const isNativePresent = metadata
                        ? (item.id === 'lungs' && (metadata.labels_present.includes(3) || metadata.labels_present.includes(4))) ||
                          (item.id === 'left_lung' && metadata.labels_present.includes(3)) ||
                          (item.id === 'right_lung' && metadata.labels_present.includes(4)) ||
                          (item.id === 'heart' && metadata.labels_present.includes(2)) ||
                          (item.id === 'airways' && metadata.labels_present.includes(5)) ||
                          item.id === 'all_organs'
                        : true;
                      const isAvailable = isNativePresent || item.id === 'heart' || item.id === 'airways';
                      const isReferenceOnly = !isNativePresent && (item.id === 'heart' || item.id === 'airways');

                      return (
                        <button
                          key={item.id}
                          type="button"
                          disabled={!isAvailable}
                          onClick={() => setSelectedStructure(item.id)}
                          title={`${item.hint}${isReferenceOnly ? ' (Reference anatomy overlay)' : ''}`}
                          className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition-all ${
                            selectedStructure === item.id
                              ? item.id === 'heart'
                                ? 'bg-rose-600 text-white font-semibold shadow-xs'
                                : 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs'
                              : isAvailable
                              ? 'bg-slate-50 text-[#5e4b75] hover:text-[#1a082e] border border-[#e2e8f0]'
                              : 'bg-slate-100 text-slate-400 border border-slate-200 line-through opacity-60 cursor-not-allowed'
                          }`}
                        >
                          {item.label}
                          {isReferenceOnly ? ' (Ref)' : ''}
                        </button>
                      );
                    })}
                  </div>

                  {viewRendererMode === 'three' ? (
                    <div className="h-[520px]">
                      <ThreeMeshCanvas
                        scanId={activeScanId}
                        structure={selectedStructure}
                        annotations={annotations}
                        selectedNoduleId={selectedNoduleId}
                        onSelectNodule={handleSelectNodule}
                        gradCamHeatmap2d={ct3dGradCamGrid}
                        gradCamDiseaseLabel={ct3dGradCamDisease}
                      />
                    </div>
                  ) : (
                    <div className="h-[540px] rounded-xl overflow-hidden border border-slate-200 relative bg-slate-950 shadow-inner">
                      <iframe
                        src={ctApi.getInteractiveViewerUrl(activeScanId)}
                        className="w-full h-full border-0"
                        title="LungVision 3D Thoracic Workstation"
                      />
                    </div>
                  )}

                  {/* Concise 1-line Reference Anatomy Notice + expandable guide */}
                  {metadata && !isSelectedStructureNative && (
                    <div className="mt-3 p-2.5 px-3 rounded-xl bg-blue-50/70 border border-blue-200 text-blue-950 text-xs flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Activity className="w-4 h-4 text-blue-600 shrink-0" />
                        <span>
                          {selectedStructure === 'heart'
                            ? 'Showing Reference Cardiac Anatomy aligned for spatial orientation.'
                            : selectedStructure === 'airways'
                            ? 'Showing Reference Airway Tree aligned for spatial orientation.'
                            : `Structure '${selectedStructure.replace('_', ' ')}' is outside this subvolume.`}
                        </span>
                      </div>
                      <CTGuideTip title="Why Reference Anatomy Appears" buttonLabel="Why?">
                        Targeted nodule scan <code>{activeScanId}</code> primarily segments the lung parenchyma
                        (labels {metadata.labels_present.join(', ')}). A registered reference surface provides anatomical
                        context without altering lung volume measurements.
                      </CTGuideTip>
                    </div>
                  )}

                  {selectedNoduleId && activeNodule && (
                    <div className="mt-3 p-2.5 px-3 rounded-xl bg-amber-50/60 border border-amber-300 flex flex-wrap items-center justify-between gap-2 text-xs font-mono shadow-xs">
                      <div className="flex items-center gap-2">
                        <Crosshair className="w-4 h-4 text-amber-600" />
                        <span>
                          Selected: <strong className="text-[#1a082e]">{activeNodule.nodule_id}</strong>
                        </span>
                        <span className="text-slate-300">·</span>
                        <span className="text-amber-900 font-semibold">
                          {typeof activeNodule.diameter_mm === 'number'
                            ? activeNodule.diameter_mm.toFixed(1)
                            : activeNodule.diameter_mm ?? 'N/A'}{' '}
                          mm
                        </span>
                      </div>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => jumpToNodule(activeNodule)}
                        className="text-amber-900 hover:text-amber-950 hover:bg-amber-100 text-xs py-1 px-2.5 font-semibold"
                      >
                        View in MPR Slice
                      </Button>
                    </div>
                  )}
                </Card>
              </div>

              {/* Right: Clean Volumetry & HU Density Profile */}
              <div className="lg:col-span-4">
                <CTVolumetryAndDensitySidebar
                  measurements={measurements}
                  huProfile={huProfile}
                  meshQuality={meshQuality}
                  showAuditDetails={showAuditDetails}
                  onToggleAuditDetails={() => setShowAuditDetails((prev) => !prev)}
                />
              </div>
            </div>
          )}

          {/* TAB 2: Multi-Planar Reconstruction (MPR) */}
          {activeTab === 'mpr' && (
            <CTMPRPanel
              metadata={metadata}
              mprView={mprView}
              sliceIndex={sliceIndex}
              maxIndex={maxIndex}
              windowPreset={windowPreset}
              overlayMask={overlayMask}
              showNodules={showNodules}
              currentSlice={currentSlice}
              loadingSlice={loadingSlice}
              isCinePlaying={isCinePlaying}
              mprZoom={mprZoom}
              mprInvert={mprInvert}
              selectedNoduleId={selectedNoduleId}
              activeNodule={activeNodule}
              orientation={orientation}
              onSelectView={(view, nextIdx) => {
                setMprView(view);
                setSliceIndex(nextIdx);
              }}
              onSliceChange={setSliceIndex}
              onStepSlice={stepSlice}
              onWheel={handleMprWheel}
              onWindowPresetChange={setWindowPreset}
              onToggleOverlayMask={setOverlayMask}
              onToggleShowNodules={setShowNodules}
              onToggleCine={() => setIsCinePlaying((p) => !p)}
              onToggleInvert={() => setMprInvert((i) => !i)}
              onZoomChange={setMprZoom}
            />
          )}

          {/* TAB 3: LUNA16 Nodule Registry */}
          {activeTab === 'annotations' && (
            <CTNoduleRegistryPanel
              annotations={annotations}
              selectedNoduleId={selectedNoduleId}
              onJumpToNodule={(nodule) => jumpToNodule(nodule)}
            />
          )}

          {/* TAB 4: DRR Synthesis & 3D Bridge */}
          {activeTab === 'drr' && (
            <CTDRRStudioPanel
              drrView={drrView}
              drrSdd={drrSdd}
              drrSod={drrSod}
              drrOverlaySilhouette={drrOverlaySilhouette}
              drrAddNoise={drrAddNoise}
              drrRotationDeg={drrRotationDeg}
              drrTiltDeg={drrTiltDeg}
              drrSlabThicknessPct={drrSlabThicknessPct}
              drrSlabCenterPct={drrSlabCenterPct}
              drrVirtualPathology={drrVirtualPathology}
              showProjectedNodules={showProjectedNodules}
              drrData={drrData}
              loadingDRR={loadingDRR}
              drrError={drrError}
              drrAiResult={drrAiResult}
              screeningDrrAi={screeningDrrAi}
              isExportingToDualView={isExportingToDualView}
              exportingTrainingSample={exportingTrainingSample}
              annotations={annotations}
              onViewChange={setDrrView}
              onSddChange={setDrrSdd}
              onSodChange={setDrrSod}
              onOverlaySilhouetteChange={setDrrOverlaySilhouette}
              onAddNoiseChange={setDrrAddNoise}
              onRotationChange={setDrrRotationDeg}
              onTiltChange={setDrrTiltDeg}
              onSlabThicknessChange={setDrrSlabThicknessPct}
              onSlabCenterChange={setDrrSlabCenterPct}
              onVirtualPathologyChange={setDrrVirtualPathology}
              onShowProjectedNodulesChange={setShowProjectedNodules}
              onResetPose={() => {
                setDrrRotationDeg(0);
                setDrrTiltDeg(0);
                setDrrSlabThicknessPct(100);
                setDrrSlabCenterPct(50);
                setDrrVirtualPathology('');
              }}
              onDownloadDRR={handleDownloadDRR}
              onExportTrainingSample={handleExportTrainingSample}
              onScreenDrrWithAi={handleScreenDrrWithAi}
              onExportToDualView={handleExportToDualView}
              onInspect3dHeatmap={() => {
                setActiveTab('3d');
                setViewRendererMode('three');
              }}
              onJumpToNodule={(nodule) => jumpToNodule(nodule)}
            />
          )}
        </div>
      )}
    </div>
  );
};
