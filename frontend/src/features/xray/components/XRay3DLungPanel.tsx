import React, { useState, useRef, useEffect } from 'react';
import {
  Box,
  Sparkles,
  UploadCloud,
  Sliders,
  Download,
  AlertCircle,
  CheckCircle2,
  Flame,
  Info,
} from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { Badge } from '@/components/common/Badge';
import { SSM3DReconstructionViewer } from '../SSM3DReconstructionViewer';
import { reconstructionApi } from '@/services/api/reconstructionApi';
import {
  DualViewReconstructionResponse,
  SSMModelInfo,
  SSMReconstructionResponse,
} from '@/types/reconstruction';
import { ExaminationProvenance } from '@/types/examination';
import { useHistoryStore } from '@/store/useHistoryStore';

interface XRay3DLungPanelProps {
  frontalFile: File | null;
  frontalDimensions?: { width: number; height: number } | null;
  lateralFile: File | null;
  lateralPreviewUrl: string | null;
  onSelectLateral: (file: File) => void;
  onClearLateral: () => void;
  onLoadDemoLateral: () => void;
  loadingDemoLateral?: boolean;
  gradCamHeatmap2d?: number[][] | null;
  gradCamDiseaseLabel?: string | null;
  provenance?: ExaminationProvenance | null;
  autoReconstructTrigger?: number;
}

const fileToBase64 = (file: File): Promise<string> =>
  new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.readAsDataURL(file);
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = (err) => reject(err);
  });

export const XRay3DLungPanel: React.FC<XRay3DLungPanelProps> = ({
  frontalFile,
  frontalDimensions,
  lateralFile,
  lateralPreviewUrl,
  onSelectLateral,
  onClearLateral,
  onLoadDemoLateral,
  loadingDemoLateral = false,
  gradCamHeatmap2d,
  gradCamDiseaseLabel,
  provenance,
  autoReconstructTrigger = 0,
}) => {
  const lateralInputRef = useRef<HTMLInputElement>(null);
  const addHistoryItem = useHistoryStore((state) => state.addHistoryItem);

  const [patientId, setPatientId] = useState<string>('');
  const [fusionModel, setFusionModel] = useState<string>('dual_view_heteroscedastic');
  const [selectedStructure, setSelectedStructure] = useState<'bilateral' | 'left_lung' | 'right_lung'>('bilateral');
  const [inspiratoryEffort, setInspiratoryEffort] = useState<number>(0.0);
  const [silhouetteScale, setSilhouetteScale] = useState<number>(1.0);
  const [optimizationIterations, setOptimizationIterations] = useState<number>(40);
  const [showAdvancedSSM, setShowAdvancedSSM] = useState<boolean>(false);

  const [isReconstructing, setIsReconstructing] = useState<boolean>(false);
  const [reconstructionError, setReconstructionError] = useState<string | null>(null);
  const [reconstructionResult, setReconstructionResult] = useState<SSMReconstructionResponse | null>(null);
  const [patientReconstructionResult, setPatientReconstructionResult] =
    useState<DualViewReconstructionResponse | null>(null);
  const [ssmModelInfo, setSsmModelInfo] = useState<SSMModelInfo | null>(null);
  const [isExportingObj, setIsExportingObj] = useState<boolean>(false);

  useEffect(() => {
    reconstructionApi
      .getModelInfo()
      .then(setSsmModelInfo)
      .catch(() => {});
  }, []);

  const executeReconstruction = async () => {
    if (!frontalFile) return;
    setIsReconstructing(true);
    setReconstructionError(null);
    try {
      const frontalB64 = await fileToBase64(frontalFile);
      const lateralB64 = lateralFile ? await fileToBase64(lateralFile) : undefined;

      let patientRes: DualViewReconstructionResponse | null = null;
      try {
        patientRes = await reconstructionApi.reconstructPatientSpecific({
          patient_id: patientId || undefined,
          frontal_image_base64: frontalB64,
          lateral_image_base64: lateralB64,
          fusion_model: fusionModel,
          allow_single_view: !lateralB64,
          include_mesh_geometry: true,
          compare_with_reference_ct: true,
        });
        setPatientReconstructionResult(patientRes);
      } catch (pErr) {
        console.warn('Patient-specific 3D reconstruction fallback:', pErr);
      }

      const rawAR =
        frontalDimensions && frontalDimensions.width > 0
          ? frontalDimensions.height / frontalDimensions.width
          : 1.0;
      const frontalAR =
        rawAR < 1.05 ? 1.18 + (rawAR - 0.85) * 0.25 : Math.min(1.5, Math.max(1.05, rawAR));

      const fitRes = await reconstructionApi.fitReconstruction({
        frontal_aspect_ratio: frontalAR,
        lateral_aspect_ratio: lateralFile ? 1.0 : null,
        estimated_inspiratory_effort: inspiratoryEffort,
        silhouette_scale: silhouetteScale,
        n_iterations: optimizationIterations,
        include_mesh_geometry: true,
      });
      setReconstructionResult(fitRes);

      const vol = patientRes?.volumetry || fitRes.volumetry;
      if (provenance !== 'DEMO_EXAMINATION') {
        addHistoryItem({
          type: 'dual_view_ssm',
          filename: `${frontalFile.name}${lateralFile ? ` + ${lateralFile.name}` : ' (Single-View SSM)'}`,
          patientId: patientId || 'ANONYMOUS',
          provenance: provenance || 'NEW_EXAMINATION',
          status: 'COMPLETED',
          resultSummary: `3D SSM Lung Surface: ${vol.total_lung_volume_ml.toFixed(1)} mL (R: ${vol.right_lung_ml.toFixed(1)} mL, L: ${vol.left_lung_ml.toFixed(1)} mL)`,
          data: {
            volumetry: vol,
            iterations: optimizationIterations,
            metrics: fitRes.metrics,
          },
        });
      }
    } catch (err: any) {
      setReconstructionError(
        err.message || '3D SSM reconstruction failed. Verify backend gateway on port 8000.'
      );
    } finally {
      setIsReconstructing(false);
    }
  };

  useEffect(() => {
    if (autoReconstructTrigger > 0 && frontalFile && !isReconstructing) {
      executeReconstruction();
    }
  }, [autoReconstructTrigger, frontalFile]);

  const handleExportObj = async () => {
    if (!reconstructionResult) return;
    setIsExportingObj(true);
    try {
      const objText = await reconstructionApi.exportReconstructedObj(
        reconstructionResult.optimal_coefficients
      );
      const blob = new Blob([objText], { type: 'text/plain' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `lungvision_3d_ssm_${Date.now()}.obj`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err: any) {
      alert(`Failed to export OBJ: ${err.message}`);
    } finally {
      setIsExportingObj(false);
    }
  };

  const activeVolumetry = patientReconstructionResult?.volumetry || reconstructionResult?.volumetry;

  return (
    <div className="space-y-4">
      {/* Control Header & Optional Lateral Pairing */}
      <Card
        title="3D Statistical Shape Model (SSM) & AI Attention Lab"
        subtitle="Synthesize an estimated 3D bilateral lung surface from your Frontal view (+ optional Lateral projection) and project 2D Grad-CAM attention onto it"
        headerAction={
          <div className="flex items-center gap-2">
            <Badge variant={lateralFile ? 'emerald' : 'amber'} size="sm">
              {lateralFile ? 'Bi-Planar Dual-View (PA + LL)' : 'Single-View Frontal SSM'}
            </Badge>
            <Button
              variant="primary"
              size="sm"
              onClick={executeReconstruction}
              disabled={!frontalFile || isReconstructing}
              isLoading={isReconstructing}
              className="bg-amber-500 hover:bg-amber-600 text-white font-semibold"
            >
              <Box className="w-3.5 h-3.5 mr-1.5" />
              <span>{isReconstructing ? 'Synthesizing 3D...' : 'Reconstruct 3D Lung Surface'}</span>
            </Button>
          </div>
        }
      >
        <div className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-12 gap-4 text-xs">
            {/* Optional Lateral Projection Upload */}
            <div className="md:col-span-5 p-3 rounded-xl border border-[#e2e8f0] bg-slate-50/70 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-[#201536]">
                  Optional Orthogonal Lateral X-Ray
                </span>
                {lateralFile ? (
                  <button
                    type="button"
                    onClick={onClearLateral}
                    className="text-[11px] font-semibold text-rose-700 hover:underline"
                  >
                    Clear Lateral
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={onLoadDemoLateral}
                    disabled={loadingDemoLateral}
                    className="text-[11px] font-semibold text-amber-800 hover:underline flex items-center gap-1"
                  >
                    <Sparkles className="w-3 h-3 text-amber-600" />
                    <span>{loadingDemoLateral ? 'Loading...' : 'Try Demo Lateral'}</span>
                  </button>
                )}
              </div>

              <input
                type="file"
                ref={lateralInputRef}
                onChange={(e) => {
                  if (e.target.files?.[0]) onSelectLateral(e.target.files[0]);
                }}
                accept="image/png,image/jpeg,image/webp"
                className="hidden"
              />

              {lateralPreviewUrl ? (
                <div className="flex items-center gap-3 p-2 bg-white rounded-lg border border-[#e2e8f0]">
                  <img
                    src={lateralPreviewUrl}
                    alt="Lateral radiograph preview"
                    className="w-14 h-14 object-cover rounded border border-slate-200 bg-slate-900 shrink-0"
                  />
                  <div className="min-w-0">
                    <div className="font-mono text-[11px] font-semibold text-[#201536] truncate">
                      {lateralFile?.name || 'lateral_projection.png'}
                    </div>
                    <div className="text-[10px] text-emerald-700 flex items-center gap-1 mt-0.5">
                      <CheckCircle2 className="w-3 h-3" />
                      <span>Constraining anteroposterior depth</span>
                    </div>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => lateralInputRef.current?.click()}
                  className="w-full py-3 px-3 rounded-lg border border-dashed border-[#cbd5e1] hover:border-amber-500 bg-white text-[#5e4b75] hover:text-[#201536] flex items-center justify-center gap-2 transition-colors"
                >
                  <UploadCloud className="w-4 h-4 text-amber-600" />
                  <span>Add Lateral View for Higher 3D Depth Accuracy (Optional)</span>
                </button>
              )}
            </div>

            {/* Grad-CAM Readiness & Collapsible Model/Fitting Options */}
            <div className="md:col-span-7 p-3 rounded-xl border border-[#e2e8f0] bg-slate-50/70 flex flex-col justify-between gap-2">
              <div className="flex items-start gap-2.5">
                <Flame
                  className={`w-4 h-4 mt-0.5 shrink-0 ${gradCamHeatmap2d ? 'text-rose-600' : 'text-amber-500'}`}
                />
                <div className="text-xs">
                  <span className="font-semibold text-[#201536] block">
                    {gradCamHeatmap2d
                      ? `2D AI Attention Ready (${gradCamDiseaseLabel || 'Target'})`
                      : '3D Shape + AI Overlay Pipeline'}
                  </span>
                  <span className="text-[11px] text-[#5e4b75]">
                    {gradCamHeatmap2d
                      ? 'Automatically maps highlighted AI disease regions onto the reconstructed 3D lung lobes.'
                      : 'Synthesizes bilateral lung meshes from your X-ray; run "Analyze Chest X-ray" to overlay AI focus.'}
                  </span>
                </div>
              </div>
              <div className="flex items-center justify-between pt-1 border-t border-[#e2e8f0]/80">
                <span className="text-[11px] text-[#74688b]">
                  Model: <strong className="text-[#201536]">{fusionModel.replace(/_/g, ' ')}</strong>
                </span>
                <button
                  type="button"
                  onClick={() => setShowAdvancedSSM((p) => !p)}
                  className="text-[11px] font-medium text-amber-800 hover:underline flex items-center gap-1 shrink-0"
                >
                  <Sliders className="w-3 h-3" />
                  <span>{showAdvancedSSM ? 'Hide Advanced Settings' : 'Advanced SSM Settings'}</span>
                </button>
              </div>
            </div>
          </div>

          {showAdvancedSSM && (
            <div className="p-3.5 rounded-xl border border-[#e2e8f0] bg-white space-y-3 text-xs animate-panel-enter">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pb-3 border-b border-[#f1f5f9]">
                <div>
                  <label className="text-[11px] font-semibold text-[#5e4b75] block mb-1">
                    3D Shape Fusion Model
                  </label>
                  <select
                    value={fusionModel}
                    onChange={(e) => setFusionModel(e.target.value)}
                    className="w-full px-2.5 py-1.5 rounded-lg border border-[#cbd5e1] bg-white text-xs text-[#201536]"
                  >
                    <option value="dual_view_heteroscedastic">
                      Dual-View Heteroscedastic Uncertainty (Recommended)
                    </option>
                    <option value="dual_view_attention">Dual-View Cross-Attention Fusion</option>
                    <option value="dual_view_concat">Dual-View Concatenation</option>
                    <option value="frontal_only">Frontal-Only Baseline</option>
                  </select>
                </div>
                <div>
                  <label className="text-[11px] font-semibold text-[#5e4b75] block mb-1">
                    Patient Cohort Identifier (Optional)
                  </label>
                  <input
                    type="text"
                    value={patientId}
                    onChange={(e) => setPatientId(e.target.value)}
                    placeholder="e.g. LIDC-IDRI-0002"
                    className="w-full px-2.5 py-1.5 rounded-lg border border-[#cbd5e1] bg-white text-xs font-mono text-[#201536]"
                  />
                </div>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div>
                <label className="text-[#74688b] block font-medium mb-1">
                  Inspiratory Effort: <strong className="font-mono text-[#201536]">{inspiratoryEffort.toFixed(1)}</strong>
                </label>
                <input
                  type="range"
                  min="-2.0"
                  max="2.0"
                  step="0.1"
                  value={inspiratoryEffort}
                  onChange={(e) => setInspiratoryEffort(parseFloat(e.target.value))}
                  className="w-full accent-amber-500"
                />
              </div>
              <div>
                <label className="text-[#74688b] block font-medium mb-1">
                  Scale Factor: <strong className="font-mono text-[#201536]">{silhouetteScale.toFixed(2)}×</strong>
                </label>
                <input
                  type="range"
                  min="0.75"
                  max="1.35"
                  step="0.05"
                  value={silhouetteScale}
                  onChange={(e) => setSilhouetteScale(parseFloat(e.target.value))}
                  className="w-full accent-amber-500"
                />
              </div>
              <div>
                <label className="text-[#74688b] block font-medium mb-1">
                  Iterations: <strong className="font-mono text-[#201536]">{optimizationIterations}</strong>
                </label>
                <input
                  type="range"
                  min="10"
                  max="80"
                  step="5"
                  value={optimizationIterations}
                  onChange={(e) => setOptimizationIterations(parseInt(e.target.value, 10))}
                  className="w-full accent-amber-500"
                />
              </div>
            </div>
            </div>
          )}

          {reconstructionError && (
            <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
              <span>{reconstructionError}</span>
            </div>
          )}

          {/* 3D Canvas & Volumetry */}
          {patientReconstructionResult || reconstructionResult ? (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-8 h-[480px]">
                <SSM3DReconstructionViewer
                  initialMode="live"
                  leftLungMesh={patientReconstructionResult?.left_lung_mesh}
                  rightLungMesh={patientReconstructionResult?.right_lung_mesh}
                  volumetry={activeVolumetry}
                  selectedStructure={selectedStructure}
                  onSelectStructure={setSelectedStructure}
                  vertices={
                    patientReconstructionResult?.surface_mesh?.vertices ||
                    reconstructionResult?.surface_mesh?.vertices
                  }
                  faces={
                    patientReconstructionResult?.surface_mesh?.faces ||
                    reconstructionResult?.surface_mesh?.faces
                  }
                  referenceVertices={patientReconstructionResult?.reference_ct_mesh?.vertices}
                  referenceFaces={patientReconstructionResult?.reference_ct_mesh?.faces}
                  vertexErrors={patientReconstructionResult?.comparison_metrics?.vertex_errors}
                  uncertainties={patientReconstructionResult?.surface_mesh?.uncertainties_mm}
                  cardiacMesh={reconstructionResult?.cardiac_mesh}
                  landmarks={
                    patientReconstructionResult?.surface_mesh?.landmarks ||
                    reconstructionResult?.surface_mesh?.landmarks
                  }
                  onExportObj={handleExportObj}
                  isExporting={isExportingObj}
                  meshVerificationStatus={patientReconstructionResult?.mesh_verification_status}
                  topologyAudit={patientReconstructionResult?.surface_mesh?.topology_audit}
                  provenance={
                    patientReconstructionResult?.provenance || reconstructionResult?.provenance
                  }
                  gradCamHeatmap2d={gradCamHeatmap2d || null}
                  gradCamDiseaseLabel={gradCamDiseaseLabel || null}
                />
              </div>

              <div className="lg:col-span-4 space-y-3 text-xs">
                {activeVolumetry && (
                  <div className="p-3.5 rounded-xl border border-[#e2e8f0] bg-slate-50 space-y-2.5">
                    <div className="font-bold text-[#201536] flex items-center justify-between">
                      <span>Estimated 3D Volumetry</span>
                      <Badge variant="silver" size="sm">
                        {ssmModelInfo?.num_modes || 20}-Mode SSM
                      </Badge>
                    </div>
                    <div className="p-2.5 rounded-lg bg-white border border-[#e2e8f0] space-y-2 font-mono">
                      <div className="flex justify-between">
                        <span className="text-[#5e4b75]">Total Lung Volume:</span>
                        <strong className="text-[#201536]">
                          {activeVolumetry.total_lung_volume_ml.toFixed(1)} mL
                        </strong>
                      </div>
                      {(() => {
                        const sum = activeVolumetry.left_lung_ml + activeVolumetry.right_lung_ml;
                        const leftPct = sum > 0 ? (activeVolumetry.left_lung_ml / sum) * 100 : 50;
                        return (
                          <div className="h-1.5 w-full rounded-full bg-slate-200 overflow-hidden flex">
                            <div
                              className="h-full bg-amber-500 transition-all duration-300"
                              style={{ width: `${100 - leftPct}%` }}
                            />
                            <div
                              className="h-full bg-sky-500 transition-all duration-300"
                              style={{ width: `${leftPct}%` }}
                            />
                          </div>
                        );
                      })()}
                    </div>
                    <div className="grid grid-cols-2 gap-2 font-mono">
                      <div className="p-2 rounded-lg bg-white border border-[#e2e8f0]">
                        <span className="text-[10px] text-[#74688b] block">Right Lung</span>
                        <strong className="text-amber-800">{activeVolumetry.right_lung_ml.toFixed(1)} mL</strong>
                      </div>
                      <div className="p-2 rounded-lg bg-white border border-[#e2e8f0]">
                        <span className="text-[10px] text-[#74688b] block">Left Lung</span>
                        <strong className="text-sky-800">{activeVolumetry.left_lung_ml.toFixed(1)} mL</strong>
                      </div>
                    </div>
                  </div>
                )}

                {(patientReconstructionResult?.comparison_metrics || reconstructionResult?.metrics) && (
                  <div className="p-3.5 rounded-xl border border-[#e2e8f0] bg-white space-y-2 font-mono text-[11px]">
                    <span className="font-sans font-bold text-[#201536] block">
                      Surface Fit & Uncertainty
                    </span>
                    <div className="flex justify-between">
                      <span className="text-[#5e4b75]">Surface Dice:</span>
                      <strong className="text-emerald-700">
                        {(
                          ((patientReconstructionResult?.comparison_metrics?.surface_dice ??
                            reconstructionResult?.metrics?.estimated_dice_score ??
                            0) *
                            100)
                        ).toFixed(1)}
                        %
                      </strong>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[#5e4b75]">Mean Surface Error (ASSD):</span>
                      <strong className="text-[#201536]">
                        {(
                          patientReconstructionResult?.comparison_metrics?.assd_mm ??
                          reconstructionResult?.metrics?.estimated_assd_mm ??
                          0
                        ).toFixed(2)}{' '}
                        mm
                      </strong>
                    </div>
                  </div>
                )}

                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleExportObj}
                  disabled={!reconstructionResult || isExportingObj}
                  isLoading={isExportingObj}
                  className="w-full"
                >
                  <Download className="w-3.5 h-3.5 mr-1.5" />
                  <span>Export 3D Lung Mesh (.OBJ)</span>
                </Button>

                <div className="p-2.5 rounded-lg bg-amber-50 border border-amber-200 text-[11px] text-amber-900 flex items-start gap-2">
                  <Info className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
                  <span>
                    Estimated macroscopic 3D boundary from 2D radiograph projections. Not a diagnostic CT scan.
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <div className="h-72 rounded-xl border border-dashed border-[#cbd5e1] bg-slate-950/95 flex flex-col items-center justify-center p-6 text-center space-y-3">
              <div className="w-12 h-12 rounded-2xl bg-amber-500/15 border border-amber-400/30 flex items-center justify-center text-amber-400">
                <Box className="w-6 h-6" />
              </div>
              <div>
                <h4 className="text-sm font-semibold text-white">
                  3D Lung Reconstruction Ready
                </h4>
                <p className="text-xs text-slate-300 mt-1 max-w-md">
                  {frontalFile
                    ? 'Click "Reconstruct 3D Lung Surface" above to synthesize the 3D lung mesh and project any active AI Grad-CAM heatmap onto the lung surface.'
                    : 'Upload a Frontal Chest X-ray on the left (and optional Lateral view above) to reconstruct a 3D lung surface.'}
                </p>
              </div>
            </div>
          )}
        </div>
      </Card>
    </div>
  );
};
