import React, { useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  Brain,
  ChevronDown,
  ChevronUp,
  Database,
  Download,
  Film,
  Flame,
  SlidersHorizontal,
} from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { Badge } from '@/components/common/Badge';
import { CTAnnotationItem, CTDRRScreenResponse, DRRProjectionResponse } from '@/types/ct';
import { CTGuideTip } from './CTGuideTip';

interface CTDRRStudioPanelProps {
  drrView: 'frontal' | 'lateral';
  drrSdd: number;
  drrSod: number;
  drrOverlaySilhouette: boolean;
  drrAddNoise: boolean;
  drrRotationDeg: number;
  drrTiltDeg: number;
  drrSlabThicknessPct: number;
  drrSlabCenterPct: number;
  drrVirtualPathology: string;
  showProjectedNodules: boolean;
  drrData: DRRProjectionResponse | null;
  loadingDRR: boolean;
  drrError: string | null;
  drrAiResult: CTDRRScreenResponse | null;
  screeningDrrAi: boolean;
  isExportingToDualView: boolean;
  exportingTrainingSample: boolean;
  annotations: CTAnnotationItem[];
  onViewChange: (v: 'frontal' | 'lateral') => void;
  onSddChange: (v: number) => void;
  onSodChange: (v: number) => void;
  onOverlaySilhouetteChange: (v: boolean) => void;
  onAddNoiseChange: (v: boolean) => void;
  onRotationChange: (v: number) => void;
  onTiltChange: (v: number) => void;
  onSlabThicknessChange: (v: number) => void;
  onSlabCenterChange: (v: number) => void;
  onVirtualPathologyChange: (v: string) => void;
  onShowProjectedNodulesChange: (v: boolean) => void;
  onResetPose: () => void;
  onDownloadDRR: () => void;
  onExportTrainingSample: () => void;
  onScreenDrrWithAi: () => void;
  onExportToDualView: () => void;
  onInspect3dHeatmap: () => void;
  onJumpToNodule: (nodule: CTAnnotationItem) => void;
}

const VIRTUAL_PATHOLOGY_INFO: Record<string, string> = {
  '': 'Renders the unmodified native CT density volume.',
  focal_consolidation: 'Injects localized high-density opacity (+50 HU) into the right lower lung zone to test consolidation sensitivity.',
  pleural_effusion: 'Adds dependent basal fluid density (+15 HU) simulating pleural fluid accumulation.',
  pneumothorax_apex: 'Creates an air-pocket lucency (-1000 HU) at the upper lung apex with absent lung markings.',
};

export const CTDRRStudioPanel: React.FC<CTDRRStudioPanelProps> = ({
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
  showProjectedNodules,
  drrData,
  loadingDRR,
  drrError,
  drrAiResult,
  screeningDrrAi,
  isExportingToDualView,
  exportingTrainingSample,
  annotations,
  onViewChange,
  onSddChange,
  onSodChange,
  onOverlaySilhouetteChange,
  onAddNoiseChange,
  onRotationChange,
  onTiltChange,
  onSlabThicknessChange,
  onSlabCenterChange,
  onVirtualPathologyChange,
  onShowProjectedNodulesChange,
  onResetPose,
  onDownloadDRR,
  onExportTrainingSample,
  onScreenDrrWithAi,
  onExportToDualView,
  onInspect3dHeatmap,
  onJumpToNodule,
}) => {
  const [showBeamGeometry, setShowBeamGeometry] = useState(false);
  const [showPoseSandbox, setShowPoseSandbox] = useState(false);
  const [showRadiometryStats, setShowRadiometryStats] = useState(false);

  const magnification = (drrSdd / Math.max(1, drrSod)).toFixed(3);
  const hasCustomPose =
    drrRotationDeg !== 0 || drrTiltDeg !== 0 || drrSlabThicknessPct < 100 || Boolean(drrVirtualPathology);

  return (
    <div className="space-y-5">
      {/* Compact Header Action Strip */}
      <div className="bg-white border border-[#e2e8f0] rounded-2xl p-4 flex flex-col lg:flex-row items-start lg:items-center justify-between gap-4 shadow-xs">
        <div className="flex items-start gap-3">
          <div className="p-2.5 rounded-xl bg-amber-50 border border-amber-200 text-amber-700 mt-0.5 shadow-xs shrink-0">
            <Film className="w-5 h-5" />
          </div>
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-sm font-semibold text-[#1a082e]">
                CT-to-DRR Radiographic Synthesis &amp; Dual-View 3D Bridge
              </h3>
              <CTGuideTip title="How CT-to-DRR Synthesis Works" buttonLabel="Physics guide">
                Computes simulated chest X-rays via Beer-Lambert attenuation (<code>μ = μ_water · (1 + HU/1000)</code>)
                along camera rays through the CT volume. Use <strong>Screen DRR with AI</strong> to test 2D disease
                models on this CT and project Grad-CAM back onto the 3D lung mesh.
              </CTGuideTip>
            </div>
            <p className="text-xs text-[#5e4b75] max-w-2xl">
              Generate simulated chest X-rays directly from this 3D CT scan, run AI disease screening, or transfer both
              views to the X-Ray &amp; 3D Studio.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 w-full lg:w-auto">
          <Button
            variant="outline"
            size="sm"
            onClick={onDownloadDRR}
            disabled={!drrData}
            className="border-[#e2e8f0] bg-white hover:bg-slate-50 text-xs text-[#1a082e] shadow-xs"
            title="Download synthesized PNG radiograph"
          >
            <Download className="w-3.5 h-3.5 mr-1" />
            <span>Save Radiograph</span>
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={onExportTrainingSample}
            disabled={loadingDRR || exportingTrainingSample}
            isLoading={exportingTrainingSample}
            className="border-emerald-300 bg-emerald-50 hover:bg-emerald-100 text-xs text-emerald-900 shadow-xs"
            title="Download paired PA/LL DRRs, segmentation masks, projected 2D nodule labels & 3D HU targets for ML training"
          >
            <Database className="w-3.5 h-3.5 mr-1" />
            <span>Export ML Bundle</span>
          </Button>
          <Button
            variant="primary"
            size="sm"
            onClick={onScreenDrrWithAi}
            disabled={loadingDRR || screeningDrrAi}
            isLoading={screeningDrrAi}
            className="bg-rose-600 hover:bg-rose-700 text-white font-semibold text-xs shadow-xs"
            title="Run calibrated multi-model screening on this CT-DRR & map 2D Grad-CAM onto the 3D CT mesh"
          >
            <Brain className="w-3.5 h-3.5 mr-1" />
            <span>Screen DRR with AI</span>
          </Button>
          <Button
            variant="primary"
            size="sm"
            onClick={onExportToDualView}
            disabled={loadingDRR || isExportingToDualView}
            isLoading={isExportingToDualView}
            className="bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold text-xs shadow-xs border border-amber-600"
          >
            <span>Open in X-Ray &amp; 3D Studio</span>
            <ArrowRight className="w-3.5 h-3.5 ml-1" />
          </Button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Clean Progressive Controls (4 Cols) */}
        <div className="lg:col-span-4 space-y-4">
          <Card
            title="Projection Controls"
            subtitle="Choose X-ray angle, simulation & overlays"
            headerAction={
              <span className="px-2 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800 font-mono text-[11px] font-bold">
                {magnification}×
              </span>
            }
          >
            <div className="space-y-4 text-xs">
              {/* Step 1: Projection Angle */}
              <div>
                <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block mb-2">
                  1. X-Ray Camera Angle
                </label>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => onViewChange('frontal')}
                    className={`p-2.5 rounded-xl border text-center transition-all ${
                      drrView === 'frontal'
                        ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border-amber-600'
                        : 'bg-white text-[#5e4b75] border-[#e2e8f0] hover:text-[#1a082e] hover:bg-slate-50'
                    }`}
                  >
                    <div className="text-xs font-bold">Frontal (PA)</div>
                    <div className={`text-[10px] mt-0.5 ${drrView === 'frontal' ? 'text-amber-100' : 'text-[#74688b]'}`}>
                      Front chest view
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={() => onViewChange('lateral')}
                    className={`p-2.5 rounded-xl border text-center transition-all ${
                      drrView === 'lateral'
                        ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border-amber-600'
                        : 'bg-white text-[#5e4b75] border-[#e2e8f0] hover:text-[#1a082e] hover:bg-slate-50'
                    }`}
                  >
                    <div className="text-xs font-bold">Lateral (LL)</div>
                    <div className={`text-[10px] mt-0.5 ${drrView === 'lateral' ? 'text-amber-100' : 'text-[#74688b]'}`}>
                      Side chest view
                    </div>
                  </button>
                </div>
              </div>

              {/* Step 2: Condition Simulator */}
              <div className="pt-3 border-t border-[#f1f5f9]">
                <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block mb-1.5">
                  2. Virtual 3D Pathology Simulator
                </label>
                <select
                  value={drrVirtualPathology}
                  onChange={(e) => onVirtualPathologyChange(e.target.value)}
                  className="w-full px-2.5 py-2 rounded-xl border border-[#cbd5e1] bg-white text-xs font-medium text-[#1a082e] focus:outline-none focus:border-amber-500"
                >
                  <option value="">Baseline Native CT Volume</option>
                  <option value="focal_consolidation">Simulated Focal Consolidation (+50 HU RLL)</option>
                  <option value="pleural_effusion">Simulated Basal Pleural Effusion (+15 HU)</option>
                  <option value="pneumothorax_apex">Simulated Apical Pneumothorax (-1000 HU)</option>
                </select>
                <p className="text-[11px] text-[#5e4b75] mt-1.5 bg-slate-50 px-2.5 py-1.5 rounded-lg border border-[#f1f5f9]">
                  {VIRTUAL_PATHOLOGY_INFO[drrVirtualPathology] || VIRTUAL_PATHOLOGY_INFO['']}
                </p>
              </div>

              {/* Step 3: Clean Display Overlays */}
              <div className="pt-3 border-t border-[#f1f5f9] space-y-2.5">
                <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block">
                  3. Display &amp; Realism Options
                </label>

                <label className="flex items-start gap-2.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showProjectedNodules}
                    onChange={(e) => onShowProjectedNodulesChange(e.target.checked)}
                    className="accent-amber-500 rounded mt-0.5"
                  />
                  <div>
                    <span className="text-[#1a082e] block font-medium">Projected 3D Nodule Targets</span>
                    <span className="text-[10px] text-[#74688b] block">Click pins on the X-ray to jump straight to that CT slice</span>
                  </div>
                </label>

                <label className="flex items-start gap-2.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={drrOverlaySilhouette}
                    onChange={(e) => onOverlaySilhouetteChange(e.target.checked)}
                    className="accent-amber-500 rounded mt-0.5"
                  />
                  <div>
                    <span className="text-[#1a082e] block font-medium">Lung Boundary Silhouette</span>
                    <span className="text-[10px] text-[#74688b] block">Outline the projected segmented lung edges</span>
                  </div>
                </label>

                <label className="flex items-start gap-2.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={drrAddNoise}
                    onChange={(e) => onAddNoiseChange(e.target.checked)}
                    className="accent-amber-500 rounded mt-0.5"
                  />
                  <div>
                    <span className="text-[#1a082e] block font-medium">Quantum Photon Poisson Noise</span>
                    <span className="text-[10px] text-[#74688b] block">Simulate real X-ray detector grain for robustness checks</span>
                  </div>
                </label>
              </div>

              {/* Collapsible Accordion A: Beam & Camera Distance */}
              <div className="pt-3 border-t border-[#f1f5f9]">
                <button
                  type="button"
                  onClick={() => setShowBeamGeometry((v) => !v)}
                  className="w-full flex items-center justify-between py-1.5 text-left text-[11px] font-semibold text-[#5e4b75] hover:text-[#1a082e]"
                >
                  <span className="flex items-center gap-1.5">
                    <SlidersHorizontal className="w-3.5 h-3.5 text-amber-600" />
                    <span>Beam Distance &amp; Magnification</span>
                  </span>
                  <span className="flex items-center gap-1 font-mono text-[10px]">
                    <span>{drrSdd}/{drrSod}mm</span>
                    {showBeamGeometry ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                  </span>
                </button>

                {showBeamGeometry && (
                  <div className="mt-2.5 space-y-3 p-3 rounded-xl bg-slate-50 border border-[#e2e8f0]">
                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <label className="text-[10px] font-semibold text-[#5e4b75]">Source-to-Detector (SDD)</label>
                        <span className="font-mono text-amber-800 font-bold text-[11px]">{drrSdd.toFixed(0)} mm</span>
                      </div>
                      <input
                        type="range"
                        min={1200}
                        max={2200}
                        step={50}
                        value={drrSdd}
                        onChange={(e) => onSddChange(parseFloat(e.target.value))}
                        className="w-full accent-amber-500 cursor-pointer"
                      />
                    </div>
                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <label className="text-[10px] font-semibold text-[#5e4b75]">Source-to-Object (SOD)</label>
                        <span className="font-mono text-amber-800 font-bold text-[11px]">{drrSod.toFixed(0)} mm</span>
                      </div>
                      <input
                        type="range"
                        min={1000}
                        max={1800}
                        step={50}
                        value={drrSod}
                        onChange={(e) => onSodChange(parseFloat(e.target.value))}
                        className="w-full accent-amber-500 cursor-pointer"
                      />
                    </div>
                  </div>
                )}
              </div>

              {/* Collapsible Accordion B: 3D Pose & Slab Morphing */}
              <div className="pt-2 border-t border-[#f1f5f9]">
                <div className="flex items-center justify-between">
                  <button
                    type="button"
                    onClick={() => setShowPoseSandbox((v) => !v)}
                    className="flex-1 flex items-center justify-between py-1.5 text-left text-[11px] font-semibold text-[#5e4b75] hover:text-[#1a082e]"
                  >
                    <span>3D Rotation &amp; Slab Morph</span>
                    <span className="flex items-center gap-1 font-mono text-[10px]">
                      <span>{drrRotationDeg}° / {drrSlabThicknessPct}%</span>
                      {showPoseSandbox ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                    </span>
                  </button>
                  {hasCustomPose && (
                    <button
                      type="button"
                      onClick={onResetPose}
                      className="ml-2 text-[10px] font-mono text-amber-800 hover:underline"
                    >
                      Reset
                    </button>
                  )}
                </div>

                {showPoseSandbox && (
                  <div className="mt-2.5 space-y-3 p-3 rounded-xl bg-slate-50 border border-[#e2e8f0]">
                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <label className="text-[10px] font-semibold text-[#5e4b75]">Yaw Rotation</label>
                        <span className="font-mono text-[11px] text-[#1a082e] font-bold">{drrRotationDeg}°</span>
                      </div>
                      <input
                        type="range"
                        min={-25}
                        max={25}
                        step={5}
                        value={drrRotationDeg}
                        onChange={(e) => onRotationChange(parseFloat(e.target.value))}
                        className="w-full accent-amber-500 cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <label className="text-[10px] font-semibold text-[#5e4b75]">Cranio-Caudal Tilt</label>
                        <span className="font-mono text-[11px] text-[#1a082e] font-bold">{drrTiltDeg}°</span>
                      </div>
                      <input
                        type="range"
                        min={-20}
                        max={20}
                        step={5}
                        value={drrTiltDeg}
                        onChange={(e) => onTiltChange(parseFloat(e.target.value))}
                        className="w-full accent-amber-500 cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <label className="text-[10px] font-semibold text-[#5e4b75]">CT Slab Thickness</label>
                        <span className="font-mono text-[11px] text-[#1a082e] font-bold">
                          {drrSlabThicknessPct === 100 ? '100% (Full)' : `${drrSlabThicknessPct}%`}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={10}
                        max={100}
                        step={10}
                        value={drrSlabThicknessPct}
                        onChange={(e) => onSlabThicknessChange(parseFloat(e.target.value))}
                        className="w-full accent-amber-500 cursor-pointer"
                      />
                    </div>

                    {drrSlabThicknessPct < 100 && (
                      <div>
                        <div className="flex items-center justify-between mb-1">
                          <label className="text-[10px] font-semibold text-[#5e4b75]">Slab Depth Center</label>
                          <span className="font-mono text-[11px] text-[#1a082e] font-bold">{drrSlabCenterPct}%</span>
                        </div>
                        <input
                          type="range"
                          min={10}
                          max={90}
                          step={5}
                          value={drrSlabCenterPct}
                          onChange={(e) => onSlabCenterChange(parseFloat(e.target.value))}
                          className="w-full accent-amber-500 cursor-pointer"
                        />
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Collapsible Accordion C: Projection Radiometry Stats */}
              {drrData && (
                <div className="pt-2 border-t border-[#f1f5f9]">
                  <button
                    type="button"
                    onClick={() => setShowRadiometryStats((v) => !v)}
                    className="w-full flex items-center justify-between py-1.5 text-left text-[11px] font-semibold text-[#5e4b75] hover:text-[#1a082e]"
                  >
                    <span>Projection Matrix &amp; Timing</span>
                    <span className="flex items-center gap-1 font-mono text-[10px]">
                      <span>{drrData.computation_latency_ms.toFixed(0)} ms</span>
                      {showRadiometryStats ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                    </span>
                  </button>

                  {showRadiometryStats && (
                    <div className="mt-2 grid grid-cols-2 gap-2 text-[11px] font-mono">
                      <div className="p-2 bg-slate-50 rounded-lg border border-[#e2e8f0]">
                        <span className="text-[#5e4b75] text-[10px] block">Mean Attenuation</span>
                        <span className="text-[#1a082e] font-semibold">
                          {drrData.attenuation_stats.mean_line_integral.toFixed(3)}
                        </span>
                      </div>
                      <div className="p-2 bg-slate-50 rounded-lg border border-[#e2e8f0]">
                        <span className="text-[#5e4b75] text-[10px] block">Max Integral</span>
                        <span className="text-[#1a082e] font-semibold">
                          {drrData.attenuation_stats.max_line_integral.toFixed(2)}
                        </span>
                      </div>
                      <div className="p-2 bg-slate-50 rounded-lg border border-[#e2e8f0]">
                        <span className="text-[#5e4b75] text-[10px] block">Resolution</span>
                        <span className="text-[#1a082e] font-semibold">
                          {drrData.dimensions.width} × {drrData.dimensions.height}
                        </span>
                      </div>
                      <div className="p-2 bg-slate-50 rounded-lg border border-[#e2e8f0]">
                        <span className="text-[#5e4b75] text-[10px] block">Runtime</span>
                        <span className="text-[#1a082e] font-semibold">
                          {drrData.computation_latency_ms.toFixed(1)} ms
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </Card>
        </div>

        {/* Right: Synthesized Radiograph Light-Box Viewport (8 Cols) */}
        <div className="lg:col-span-8 space-y-4">
          <Card
            title={`Synthesized ${drrData?.view_name || (drrView === 'frontal' ? 'Frontal (PA)' : 'Lateral (LL)')} Radiograph`}
            subtitle="Virtual chest X-ray projected directly from the CT volume"
            headerAction={
              drrData && (
                <Badge variant="silver" size="sm">
                  FOV: {drrData.physical_fov_mm.width_mm.toFixed(1)} × {drrData.physical_fov_mm.height_mm.toFixed(1)} mm
                </Badge>
              )
            }
          >
            <div className="relative min-h-[480px] bg-[#120720] rounded-xl border border-[#e2e8f0] flex items-center justify-center overflow-hidden select-none shadow-inner pt-8 pb-8 px-12">
              <div className="absolute top-2.5 left-1/2 -translate-x-1/2 z-20 px-2.5 py-0.5 rounded bg-white/90 text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                S (Superior)
              </div>
              <div className="absolute bottom-2.5 left-1/2 -translate-x-1/2 z-20 px-2.5 py-0.5 rounded bg-white/90 text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                I (Inferior)
              </div>
              <div className="absolute left-2.5 top-1/2 -translate-y-1/2 z-20 px-2.5 py-0.5 rounded bg-white/90 text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                {drrView === 'frontal' ? 'R (Right)' : 'A (Anterior)'}
              </div>
              <div className="absolute right-2.5 top-1/2 -translate-y-1/2 z-20 px-2.5 py-0.5 rounded bg-white/90 text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
                {drrView === 'frontal' ? 'L (Left)' : 'P (Posterior)'}
              </div>

              {loadingDRR && (
                <div className="absolute inset-0 bg-[#1a082e]/70 backdrop-blur-xs flex flex-col items-center justify-center z-30 gap-2">
                  <Film className="w-8 h-8 text-amber-400 animate-pulse" />
                  <span className="text-xs font-mono text-amber-300 animate-pulse">
                    Generating simulated radiograph...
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
                <div className="relative inline-flex items-center justify-center p-2">
                  <div className="relative">
                    <img
                      src={drrData.image_base64}
                      alt={`Synthesized ${drrView} DRR`}
                      style={
                        drrData.physical_fov_mm?.width_mm && drrData.physical_fov_mm?.height_mm
                          ? { aspectRatio: `${drrData.physical_fov_mm.width_mm} / ${drrData.physical_fov_mm.height_mm}` }
                          : undefined
                      }
                      className="h-[380px] max-h-[460px] w-auto max-w-full object-fill rounded shadow-2xl border border-slate-800 block"
                    />
                    {showProjectedNodules &&
                      drrData.projected_nodules &&
                      drrData.projected_nodules.map((nod) => (
                        <button
                          key={nod.nodule_id}
                          type="button"
                          onClick={() => {
                            const match = annotations.find((a) => a.nodule_id === nod.nodule_id);
                            if (match) onJumpToNodule(match);
                          }}
                          title={`${nod.nodule_id} (${nod.diameter_mm.toFixed(1)} mm) — Click to open CT MPR slice`}
                          style={{
                            left: `${(nod.x_norm * 100).toFixed(2)}%`,
                            top: `${(nod.y_norm * 100).toFixed(2)}%`,
                          }}
                          className="absolute -translate-x-1/2 -translate-y-1/2 w-3.5 h-3.5 rounded-full border-2 border-amber-400 bg-amber-400/30 hover:bg-rose-500/50 hover:border-rose-300 shadow-sm pointer-events-auto cursor-pointer transition-transform hover:scale-125"
                        />
                      ))}
                  </div>
                </div>
              ) : null}

              <div className="absolute top-2.5 left-2.5 text-[10px] font-mono text-[#1a082e] bg-white/90 px-2.5 py-0.5 rounded z-20 shadow-xs font-semibold">
                {drrView.toUpperCase()} · DRR
              </div>
            </div>
          </Card>

          {/* Integrated CT-DRR Multi-Model AI Screening + 3D Grad-CAM Bridge Result */}
          {drrAiResult && (
            <Card
              title="CT-to-DRR Multi-Model AI Screening & 3D Attention Bridge"
              subtitle={drrAiResult.screening_supporting_text}
              headerAction={
                <div className="flex flex-wrap items-center gap-2">
                  <Badge variant={drrAiResult.screening_status === 'abnormal' ? 'amber' : 'emerald'} size="sm">
                    {drrAiResult.screening_headline}
                  </Badge>
                  {drrAiResult.active_gradcam?.heatmap_grid && (
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={onInspect3dHeatmap}
                      className="text-xs border-rose-300 bg-rose-50 text-rose-800 hover:bg-rose-100"
                    >
                      <Flame className="w-3.5 h-3.5 mr-1" />
                      <span>Inspect 3D AI Map on CT Mesh</span>
                    </Button>
                  )}
                </div>
              }
            >
              <div className="grid grid-cols-1 md:grid-cols-12 gap-4 text-xs">
                <div className="md:col-span-7 space-y-2">
                  {drrAiResult.evaluated_findings.length === 0 ? (
                    <div className="p-3 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-800">
                      No multi-model consensus disease threshold exceeded on the synthesized DRR projection.
                    </div>
                  ) : (
                    drrAiResult.evaluated_findings.map((finding: any) => (
                      <div
                        key={finding.disease}
                        className="p-2.5 rounded-xl border border-[#e2e8f0] bg-white flex items-center justify-between"
                      >
                        <div>
                          <span className="font-bold text-[#1a082e]">{finding.disease}</span>
                          <span className="block text-[10px] text-[#5e4b75] font-mono">
                            {finding.agreement_text || `${finding.positive_votes}/3 models`}
                          </span>
                        </div>
                        <Badge
                          variant={finding.finding_tier === 'multi_model_agreement' ? 'amber' : 'silver'}
                          size="sm"
                        >
                          {finding.status_label}
                        </Badge>
                      </div>
                    ))
                  )}
                </div>
                <div className="md:col-span-5 flex flex-col items-center justify-center p-3 rounded-xl bg-slate-50 border border-[#e2e8f0]">
                  {drrAiResult.active_gradcam?.overlay_base64 ? (
                    <>
                      <img
                        src={drrAiResult.active_gradcam.overlay_base64}
                        alt="DRR Grad-CAM Overlay"
                        className="max-h-44 w-auto rounded-lg border border-slate-300"
                      />
                      <span className="text-[10px] font-mono text-[#5e4b75] mt-1.5 text-center">
                        2D AI Focus ({drrAiResult.active_gradcam.disease}) · Mapped to 3D Mesh
                      </span>
                    </>
                  ) : (
                    <span className="text-[11px] text-[#5e4b75]">Grad-CAM attention grid ready</span>
                  )}
                </div>
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
};
