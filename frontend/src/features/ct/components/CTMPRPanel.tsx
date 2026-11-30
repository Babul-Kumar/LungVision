import React from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Maximize2,
  Pause,
  Play,
  Sun,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { CTAnnotationItem, CTMetadataResponse, CTSliceResponse } from '@/types/ct';
import { CTGuideTip } from './CTGuideTip';

interface CTMPRPanelProps {
  metadata: CTMetadataResponse | null;
  mprView: 'axial' | 'coronal' | 'sagittal';
  sliceIndex: number;
  maxIndex: number;
  windowPreset: string;
  overlayMask: boolean;
  showNodules: boolean;
  currentSlice: CTSliceResponse | null;
  loadingSlice: boolean;
  isCinePlaying: boolean;
  mprZoom: number;
  mprInvert: boolean;
  selectedNoduleId: string | null;
  activeNodule?: CTAnnotationItem;
  orientation: { top: string; bottom: string; left: string; right: string };
  onSelectView: (view: 'axial' | 'coronal' | 'sagittal', nextIndex: number) => void;
  onSliceChange: (nextIndex: number) => void;
  onStepSlice: (delta: number) => void;
  onWheel: (e: React.WheelEvent<HTMLDivElement>) => void;
  onWindowPresetChange: (preset: string) => void;
  onToggleOverlayMask: (checked: boolean) => void;
  onToggleShowNodules: (checked: boolean) => void;
  onToggleCine: () => void;
  onToggleInvert: () => void;
  onZoomChange: (nextZoom: number) => void;
}

const VIEW_PLANES: Array<{ id: 'axial' | 'coronal' | 'sagittal'; label: string; hint: string }> = [
  { id: 'axial', label: 'Axial', hint: 'Top-Down' },
  { id: 'coronal', label: 'Coronal', hint: 'Front-Back' },
  { id: 'sagittal', label: 'Sagittal', hint: 'Side Profile' },
];

const WINDOW_PRESETS: Array<{ id: string; label: string; hu: string; help: string }> = [
  { id: 'lung', label: 'Lung', hu: '-600 / 1500 HU', help: 'Best for lung tissue, airways, and pulmonary nodules.' },
  { id: 'mediastinum', label: 'Soft Tissue', hu: '50 / 350 HU', help: 'Focuses on heart, great vessels, and lymph nodes.' },
  { id: 'bone', label: 'Bone', hu: '400 / 1800 HU', help: 'Highlights ribs, sternum, and thoracic spine.' },
  { id: 'abdomen', label: 'Abdomen', hu: '40 / 400 HU', help: 'Shows diaphragm border, liver dome, and soft organs.' },
];

export const CTMPRPanel: React.FC<CTMPRPanelProps> = ({
  metadata,
  mprView,
  sliceIndex,
  maxIndex,
  windowPreset,
  overlayMask,
  showNodules,
  currentSlice,
  loadingSlice,
  isCinePlaying,
  mprZoom,
  mprInvert,
  selectedNoduleId,
  activeNodule,
  orientation,
  onSelectView,
  onSliceChange,
  onStepSlice,
  onWheel,
  onWindowPresetChange,
  onToggleOverlayMask,
  onToggleShowNodules,
  onToggleCine,
  onToggleInvert,
  onZoomChange,
}) => {
  const activePresetMeta = WINDOW_PRESETS.find((w) => w.id === windowPreset) || WINDOW_PRESETS[0];

  const physCoord =
    currentSlice?.physical_coordinate_mm ??
    (metadata?.origin_mm && metadata?.spacing_mm
      ? mprView === 'axial'
        ? metadata.origin_mm[2] + sliceIndex * metadata.spacing_mm[2]
        : mprView === 'coronal'
        ? metadata.origin_mm[1] + sliceIndex * metadata.spacing_mm[1]
        : metadata.origin_mm[0] + sliceIndex * metadata.spacing_mm[0]
      : null);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Controls Panel (4 Cols) */}
      <div className="lg:col-span-4 space-y-4">
        <Card title="Slice & Contrast Controls" subtitle="Browse 2D CT planes and adjust tissue contrast">
          <div className="space-y-5 text-xs">
            <CTGuideTip title="Using the Slice Slicer" buttonLabel="How MPR slicing works">
              Scroll with your mouse wheel inside the dark image box or press ↑/↓ arrow keys to move slice by slice.
              Press <strong>Space</strong> to auto-play slices like a video loop.
            </CTGuideTip>

            {/* View Plane Selector */}
            <div>
              <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block mb-2">
                Viewing Angle
              </label>
              <div className="grid grid-cols-3 gap-2">
                {VIEW_PLANES.map((plane) => (
                  <button
                    key={plane.id}
                    type="button"
                    onClick={() => {
                      const dim =
                        plane.id === 'axial'
                          ? metadata?.dimensions.z || 64
                          : plane.id === 'coronal'
                          ? metadata?.dimensions.y || 128
                          : metadata?.dimensions.x || 128;
                      onSelectView(plane.id, Math.floor(dim / 2));
                    }}
                    className={`p-2 rounded-xl border text-center transition-all ${
                      mprView === plane.id
                        ? 'bg-gradient-to-r from-amber-500 to-amber-600 text-white font-bold shadow-xs border-amber-600'
                        : 'bg-white text-[#5e4b75] border-[#e2e8f0] hover:text-[#1a082e] hover:bg-slate-50'
                    }`}
                  >
                    <span className="block text-xs">{plane.label}</span>
                    <span className={`block text-[10px] mt-0.5 ${mprView === plane.id ? 'text-amber-100' : 'text-[#74688b]'}`}>
                      {plane.hint}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {/* Slice Slider with Step Buttons */}
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider">
                  Slice Position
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
                onChange={(e) => onSliceChange(parseInt(e.target.value, 10))}
                className="w-full accent-amber-500 cursor-pointer"
              />

              <div className="flex items-center justify-between mt-2 pt-2 border-t border-[#f1f5f9] text-[11px]">
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => onStepSlice(-5)}
                    disabled={sliceIndex <= 0}
                    className="px-2 py-0.5 rounded-lg bg-white border border-[#e2e8f0] text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-50 disabled:opacity-30 shadow-xs"
                  >
                    -5
                  </button>
                  <button
                    type="button"
                    onClick={() => onStepSlice(-1)}
                    disabled={sliceIndex <= 0}
                    className="px-2 py-0.5 rounded-lg bg-white border border-[#e2e8f0] text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-50 disabled:opacity-30 flex items-center shadow-xs"
                  >
                    <ChevronLeft className="w-3 h-3" />
                  </button>
                </div>

                {physCoord != null && (
                  <span className="text-[10px] text-[#5e4b75] font-mono">
                    Coord: <strong className="text-[#1a082e]">{Number(physCoord).toFixed(2)} mm</strong>
                  </span>
                )}

                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => onStepSlice(1)}
                    disabled={sliceIndex >= maxIndex}
                    className="px-2 py-0.5 rounded-lg bg-white border border-[#e2e8f0] text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-50 disabled:opacity-30 flex items-center shadow-xs"
                  >
                    <ChevronRight className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    onClick={() => onStepSlice(5)}
                    disabled={sliceIndex >= maxIndex}
                    className="px-2 py-0.5 rounded-lg bg-white border border-[#e2e8f0] text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-50 disabled:opacity-30 shadow-xs"
                  >
                    +5
                  </button>
                </div>
              </div>
            </div>

            {/* Visual Contrast Window Presets */}
            <div>
              <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block mb-2">
                Tissue Contrast Preset
              </label>
              <div className="grid grid-cols-2 gap-1.5">
                {WINDOW_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => onWindowPresetChange(preset.id)}
                    className={`px-2.5 py-2 rounded-xl border text-left transition-all ${
                      windowPreset === preset.id
                        ? 'bg-amber-50 border-amber-400 text-amber-950 font-semibold shadow-xs'
                        : 'bg-white border-[#e2e8f0] text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-50'
                    }`}
                  >
                    <span className="block text-xs">{preset.label}</span>
                    <span className="block text-[10px] font-mono text-[#74688b] mt-0.5">{preset.hu}</span>
                  </button>
                ))}
              </div>
              <p className="text-[11px] text-[#5e4b75] mt-2 bg-slate-50 px-2.5 py-1.5 rounded-lg border border-[#f1f5f9]">
                {activePresetMeta.help}
              </p>
            </div>

            {/* Overlays */}
            <div className="pt-3 border-t border-[#f1f5f9] space-y-2.5">
              <label className="text-[11px] font-semibold text-[#5e4b75] uppercase tracking-wider block">
                Highlight Overlays
              </label>
              <label className="flex items-start gap-2.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={overlayMask}
                  onChange={(e) => onToggleOverlayMask(e.target.checked)}
                  className="accent-amber-500 rounded mt-0.5"
                />
                <span>
                  <span className="text-[#1a082e] block font-medium">Lung &amp; Airway Color Mask</span>
                  <span className="text-[10px] text-[#74688b] block">Tints segmented regions onto the CT slice</span>
                </span>
              </label>
              <label className="flex items-start gap-2.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showNodules}
                  onChange={(e) => onToggleShowNodules(e.target.checked)}
                  className="accent-amber-500 rounded mt-0.5"
                />
                <span>
                  <span className="text-[#1a082e] block font-medium">LUNA16 Nodule Crosshairs</span>
                  <span className="text-[10px] text-[#74688b] block">Marks annotated nodules near this slice</span>
                </span>
              </label>
            </div>

            {/* Active Nodule Jumper */}
            {selectedNoduleId && activeNodule && (
              <div className="pt-3 border-t border-[#f1f5f9]">
                <span className="text-[10px] text-[#5e4b75] uppercase tracking-wider block mb-1.5 font-semibold">
                  Focused Nodule
                </span>
                <div className="p-2.5 bg-amber-50/70 border border-amber-300 rounded-xl space-y-1 text-[11px]">
                  <div className="flex justify-between">
                    <span className="text-[#5e4b75]">ID</span>
                    <span className="font-mono font-bold text-[#1a082e]">{activeNodule.nodule_id}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#5e4b75]">Diameter</span>
                    <span className="font-mono text-amber-800 font-bold">
                      {typeof activeNodule.diameter_mm === 'number'
                        ? activeNodule.diameter_mm.toFixed(1)
                        : activeNodule.diameter_mm ?? 'N/A'}{' '}
                      mm
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#5e4b75]">Voxel Position</span>
                    <span className="font-mono text-[#1a082e]">
                      ({activeNodule.voxel_x}, {activeNodule.voxel_y}, {activeNodule.voxel_z})
                    </span>
                  </div>
                </div>
              </div>
            )}
          </div>
        </Card>
      </div>

      {/* Slice Viewport (8 Cols) */}
      <div className="lg:col-span-8">
        <Card
          title={`${mprView.toUpperCase()} Orthogonal Viewport`}
          subtitle={`Contrast: ${activePresetMeta.label} · Slice ${sliceIndex} of ${maxIndex} · ${
            currentSlice?.nodules_on_slice?.length || 0
          } nodule(s) here`}
          headerAction={
            <div className="flex items-center gap-2">
              <Button
                variant="outline"
                size="sm"
                onClick={onToggleCine}
                className={`text-xs py-1 px-2.5 transition-colors ${
                  isCinePlaying ? 'border-amber-300 bg-amber-50 text-amber-900 font-semibold' : 'border-[#e2e8f0] bg-white text-[#1a082e]'
                }`}
                title={isCinePlaying ? 'Pause Cine Playback' : 'Start Auto Cine Loop'}
              >
                {isCinePlaying ? <Pause className="w-3.5 h-3.5 mr-1 text-amber-600" /> : <Play className="w-3.5 h-3.5 mr-1 text-amber-600" />}
                <span>{isCinePlaying ? 'Pause' : 'Play Loop'}</span>
              </Button>

              <Button
                variant="ghost"
                size="sm"
                onClick={onToggleInvert}
                className={`p-1.5 h-auto transition-colors ${
                  mprInvert ? 'text-amber-800 bg-amber-50 font-semibold' : 'text-[#5e4b75] hover:text-[#1a082e]'
                }`}
                title="Invert CT Grayscale"
              >
                <Sun className="w-3.5 h-3.5" />
              </Button>

              <div className="flex items-center gap-1 bg-white border border-[#e2e8f0] rounded-lg p-0.5 shadow-xs">
                <button
                  type="button"
                  onClick={() => onZoomChange(Math.max(mprZoom - 0.25, 0.75))}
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
                  type="button"
                  onClick={() => onZoomChange(Math.min(mprZoom + 0.25, 2.5))}
                  disabled={mprZoom >= 2.5}
                  className="p-1 text-[#5e4b75] hover:text-[#1a082e] disabled:opacity-30 transition-colors"
                  title="Zoom In"
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => onZoomChange(1.0)}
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
            role="region"
            aria-label="MPR Slice Viewport"
            tabIndex={0}
            onWheel={onWheel}
            onDoubleClick={() => onZoomChange(1.0)}
            onKeyDown={(e) => {
              if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {
                e.preventDefault();
                onStepSlice(1);
              } else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {
                e.preventDefault();
                onStepSlice(-1);
              } else if (e.key === ' ') {
                e.preventDefault();
                onToggleCine();
              }
            }}
            className="relative min-h-[470px] bg-[#120720] rounded-xl border border-[#e2e8f0] flex items-center justify-center overflow-hidden select-none cursor-ns-resize group shadow-inner focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-500 pt-8 pb-8 px-12"
            title="Scroll wheel or press ↑/↓ keys to scrub slices · Space toggles Cine · Double-click resets zoom"
          >
            {/* Cardinal Orientation Tags */}
            <div className="absolute top-2.5 left-1/2 -translate-x-1/2 z-20 px-2 py-0.5 rounded bg-white/90 text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
              {orientation.top}
            </div>
            <div className="absolute bottom-2.5 left-1/2 -translate-x-1/2 z-20 px-2 py-0.5 rounded bg-white/90 text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
              {orientation.bottom}
            </div>
            <div className="absolute left-2.5 top-1/2 -translate-y-1/2 z-20 px-2 py-0.5 rounded bg-white/90 text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
              {orientation.left}
            </div>
            <div className="absolute right-2.5 top-1/2 -translate-y-1/2 z-20 px-2 py-0.5 rounded bg-white/90 text-[10px] font-mono font-bold text-[#1a082e] shadow-xs">
              {orientation.right}
            </div>

            {loadingSlice && !currentSlice && (
              <div className="absolute inset-0 bg-[#1a082e]/70 flex items-center justify-center z-30">
                <span className="text-xs font-mono text-amber-300 animate-pulse">Loading CT slice...</span>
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
                  className="max-h-[420px] w-auto object-contain select-none pointer-events-none"
                />
              </div>
            ) : (
              <div className="text-xs text-[#74688b]">Loading orthogonal slice...</div>
            )}

            {/* Compact corner HUDs */}
            <div className="absolute top-2.5 left-2.5 text-[10px] font-mono text-[#1a082e] bg-white/90 px-2 py-0.5 rounded z-20 flex items-center gap-1.5 shadow-xs font-semibold">
              <span className={`w-1.5 h-1.5 rounded-full ${loadingSlice ? 'bg-amber-500 animate-ping' : 'bg-emerald-500'}`} />
              <span>{mprView.toUpperCase()} {sliceIndex}/{maxIndex}</span>
            </div>

            <div className="absolute bottom-2.5 left-2.5 text-[10px] font-mono text-[#5e4b75] bg-white/90 px-2 py-0.5 rounded opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none shadow-xs">
              Wheel / ↑↓: Scrub · Space: Play · Double-click: Reset Zoom
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
};
