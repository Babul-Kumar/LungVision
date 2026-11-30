import React, { useState } from 'react';
import { Activity, ChevronDown, ChevronUp } from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Badge } from '@/components/common/Badge';
import { CTHUProfileResponse, CTMeasurementResponse, CTMeshQualityResponse } from '@/types/ct';
import { CTGuideTip } from './CTGuideTip';

interface CTVolumetryAndDensitySidebarProps {
  measurements: CTMeasurementResponse | null;
  huProfile: CTHUProfileResponse | null;
  meshQuality: CTMeshQualityResponse | null;
  showAuditDetails: boolean;
  onToggleAuditDetails: () => void;
}

const describeHuStatus = (meanHu: number, densePct: number, emphysemaPct: number) => {
  if (densePct > 8) return { label: 'Dense Change', variant: 'amber' as const };
  if (emphysemaPct > 25 || meanHu < -950) return { label: 'Air-Trapped', variant: 'slate' as const };
  return { label: 'Normal Aeration', variant: 'emerald' as const };
};

export const CTVolumetryAndDensitySidebar: React.FC<CTVolumetryAndDensitySidebarProps> = ({
  measurements,
  huProfile,
  meshQuality,
  showAuditDetails,
  onToggleAuditDetails,
}) => {
  const [showVoxelDetails, setShowVoxelDetails] = useState(false);

  const leftMl = measurements?.lungs?.left_lung_ml ?? 0;
  const rightMl = measurements?.lungs?.right_lung_ml ?? 0;
  const totalMl = measurements?.lungs?.total_lung_volume_ml ?? 0;
  const splitSum = leftMl + rightMl;
  const leftSharePct = splitSum > 0 ? (leftMl / splitSum) * 100 : 50;
  const rightSharePct = splitSum > 0 ? 100 - leftSharePct : 50;

  const symmetryDisplay =
    measurements?.lungs?.lung_symmetry_ratio != null
      ? measurements.lungs.lung_symmetry_ratio.toFixed(3)
      : measurements?.lungs?.volume_balance?.relative_difference_pct != null
      ? `${(100 - measurements.lungs.volume_balance.relative_difference_pct).toFixed(1)}%`
      : '1.000';

  return (
    <div className="space-y-4">
      {/* Quantitative Lung Volumetry */}
      <Card
        title="Quantitative Lung Volumetry"
        subtitle="Measured air space of segmented lungs"
        headerAction={
          <Badge variant="emerald" size="sm">
            {totalMl.toFixed(1)} mL Total
          </Badge>
        }
      >
        {measurements ? (
          <div className="space-y-3 text-xs">
            <CTGuideTip title="Reading Lung Volumes" buttonLabel="How to read">
              Volumes reflect physical segmented space in milliliters (mL). A symmetry ratio close to{' '}
              <strong>1.0</strong> (or &gt;85% balance) means left and right lungs occupy similar volume.
            </CTGuideTip>

            {/* Primary Total & Visual Left/Right Split Bar */}
            <div className="p-3 bg-slate-50/80 rounded-xl border border-[#e2e8f0] space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[#5e4b75] font-medium">Total Segmented Volume</span>
                <strong className="text-base font-mono text-[#1a082e]">{totalMl.toFixed(1)} mL</strong>
              </div>

              <div className="space-y-1">
                <div className="h-2 w-full rounded-full bg-slate-200 overflow-hidden flex">
                  <div
                    className="h-full bg-blue-500 transition-all duration-300"
                    style={{ width: `${leftSharePct}%` }}
                    title={`Left Lung: ${leftSharePct.toFixed(1)}%`}
                  />
                  <div
                    className="h-full bg-amber-500 transition-all duration-300"
                    style={{ width: `${rightSharePct}%` }}
                    title={`Right Lung: ${rightSharePct.toFixed(1)}%`}
                  />
                </div>
                <div className="flex justify-between text-[10px] text-[#5e4b75] font-mono">
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full bg-blue-500 inline-block" />
                    Left {leftSharePct.toFixed(0)}%
                  </span>
                  <span className="flex items-center gap-1">
                    Right {rightSharePct.toFixed(0)}%
                    <span className="w-2 h-2 rounded-full bg-amber-500 inline-block" />
                  </span>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="p-2.5 bg-blue-50/40 border border-blue-200/70 rounded-xl">
                <span className="text-[10px] text-blue-900 uppercase font-semibold block">Left Lung</span>
                <strong className="text-sm font-mono text-[#1a082e] mt-0.5 block">
                  {leftMl.toFixed(1)} mL
                </strong>
              </div>

              <div className="p-2.5 bg-amber-50/60 border border-amber-200/80 rounded-xl">
                <span className="text-[10px] text-amber-900 uppercase font-semibold block">Right Lung</span>
                <strong className="text-sm font-mono text-amber-950 mt-0.5 block font-bold">
                  {rightMl.toFixed(1)} mL
                </strong>
              </div>
            </div>

            <div className="space-y-1.5 pt-1 text-[11px]">
              <div className="flex justify-between py-1 border-b border-[#f1f5f9]">
                <span className="text-[#5e4b75]">Trachea &amp; Airway</span>
                <span className="font-mono text-amber-800 font-bold">
                  {(
                    measurements.airway?.trachea_volume_ml ??
                    measurements.lungs?.trachea_airway_ml ??
                    0
                  ).toFixed(1)}{' '}
                  mL
                </span>
              </div>

              {(measurements as any).heart?.heart_volume_ml != null && (
                <div className="flex justify-between py-1 border-b border-[#f1f5f9]">
                  <span className="text-[#5e4b75]">Heart Silhouette</span>
                  <span className="font-mono text-rose-700 font-bold">
                    {(measurements as any).heart.heart_volume_ml.toFixed(1)} mL
                  </span>
                </div>
              )}

              <div className="flex justify-between py-1">
                <span className="text-[#5e4b75]">Left / Right Symmetry</span>
                <span className="font-mono text-[#1a082e] font-semibold">{symmetryDisplay}</span>
              </div>

              <button
                type="button"
                onClick={() => setShowVoxelDetails((v) => !v)}
                className="text-[10px] text-[#74688b] hover:text-[#1a082e] flex items-center gap-1 pt-0.5"
              >
                {showVoxelDetails ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                <span>{showVoxelDetails ? 'Hide voxel calibration' : 'Voxel calibration details'}</span>
              </button>

              {showVoxelDetails && (
                <div className="p-2 rounded-lg bg-slate-50 border border-[#e2e8f0] flex justify-between text-[11px]">
                  <span className="text-[#5e4b75]">Voxel Unit Volume</span>
                  <span className="font-mono text-[#1a082e]">
                    {(
                      measurements.physical_voxel_volume_mm3 ??
                      measurements.voxel_volume_mm3 ??
                      0
                    ).toFixed(4)}{' '}
                    mm³
                  </span>
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="py-6 text-center text-xs text-[#5e4b75]">Loading volume metrics...</div>
        )}
      </Card>

      {/* Six-Zone Regional HU Density Matrix */}
      {huProfile && huProfile.zones.length > 0 && (
        <Card
          title="Regional Lung HU Density Profile"
          subtitle="Tissue density across Upper, Middle & Lower zones"
          headerAction={
            <Badge
              variant={
                huProfile.virtual_pathology
                  ? 'amber'
                  : describeHuStatus(
                      huProfile.mean_lung_hu,
                      huProfile.high_attenuation_pct,
                      huProfile.emphysema_pct
                    ).variant
              }
              size="sm"
            >
              {huProfile.virtual_pathology
                ? `Sim: ${huProfile.virtual_pathology}`
                : describeHuStatus(
                    huProfile.mean_lung_hu,
                    huProfile.high_attenuation_pct,
                    huProfile.emphysema_pct
                  ).label}
            </Badge>
          }
        >
          <div className="space-y-3 text-[11px]">
            <CTGuideTip title="Hounsfield Units (HU) Explained" buttonLabel="What is HU?">
              Healthy aerated lung tissue measures around <strong>-900 to -700 HU</strong>. Higher density (
              <strong>&gt;-350 HU</strong>) indicates fluid or consolidation; excess air (
              <strong>&lt;-950 HU</strong>) indicates air-trapping or emphysema.
            </CTGuideTip>

            {/* Quick Summary Strip */}
            <div className="grid grid-cols-3 gap-1.5 font-mono text-[10px] text-[#5e4b75]">
              <div className="p-2 rounded-lg bg-slate-50 border border-[#e2e8f0]">
                <span className="block font-sans">Avg Density</span>
                <strong className="text-[#1a082e] text-xs">{huProfile.mean_lung_hu.toFixed(0)} HU</strong>
              </div>
              <div className="p-2 rounded-lg bg-amber-50/70 border border-amber-200">
                <span className="block font-sans">Dense (&gt;-350)</span>
                <strong className="text-amber-900 text-xs">{huProfile.high_attenuation_pct.toFixed(1)}%</strong>
              </div>
              <div className="p-2 rounded-lg bg-sky-50/70 border border-sky-200">
                <span className="block font-sans">Airy (&lt;-950)</span>
                <strong className="text-sky-900 text-xs">{huProfile.emphysema_pct.toFixed(1)}%</strong>
              </div>
            </div>

            {/* Visual Zone Breakdown */}
            <div className="divide-y divide-[#f1f5f9] border border-[#e2e8f0] rounded-xl overflow-hidden bg-white">
              {huProfile.zones.map((z) => {
                const isDense = z.high_attenuation_pct > 8;
                const isAiry = z.emphysema_pct > 25;
                const barWidth = Math.min(100, Math.max(4, Math.round(z.high_attenuation_pct * 4)));
                return (
                  <div key={z.zone_id} className="px-2.5 py-2 space-y-1">
                    <div className="flex items-center justify-between font-mono text-[10px]">
                      <span className="text-[#201536] font-sans font-medium">{z.label}</span>
                      <div className="flex items-center gap-2">
                        <span className="text-[#5e4b75]">{z.mean_hu.toFixed(0)} HU</span>
                        <span
                          className={`px-1.5 py-0.5 rounded font-semibold ${
                            isDense
                              ? 'bg-rose-100 text-rose-800'
                              : isAiry
                              ? 'bg-sky-100 text-sky-800'
                              : 'bg-emerald-50 text-emerald-700'
                          }`}
                        >
                          {z.high_attenuation_pct.toFixed(1)}% dense
                        </span>
                      </div>
                    </div>
                    <div className="h-1 w-full rounded-full bg-slate-100 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          isDense ? 'bg-rose-500' : isAiry ? 'bg-sky-500' : 'bg-emerald-500'
                        }`}
                        style={{ width: `${barWidth}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </Card>
      )}

      {/* Collapsible Technical Mesh Quality & Verification Audit */}
      <div className="pt-1">
        <button
          type="button"
          onClick={onToggleAuditDetails}
          className="w-full py-2.5 px-3.5 rounded-xl border border-[#e2e8f0] bg-white hover:bg-slate-50 text-xs font-semibold text-[#1a082e] flex items-center justify-between shadow-xs transition"
        >
          <span className="flex items-center gap-2">
            <Activity className="w-3.5 h-3.5 text-amber-600" />
            <span>3D Mesh Geometry &amp; Quality Audit</span>
          </span>
          <span className="text-[11px] font-mono text-[#5e4b75] flex items-center gap-1">
            <span>{showAuditDetails ? 'Hide' : 'Inspect'}</span>
            {showAuditDetails ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </span>
        </button>

        {showAuditDetails && (
          <div className="space-y-4 mt-3">
            <Card title="Trimesh Quality & Topology Audit" subtitle="Checks whether 3D surfaces form closed, valid geometry">
              {meshQuality ? (
                <div className="space-y-2 text-xs">
                  <div className="flex items-center justify-between py-1 border-b border-[#e2e8f0]">
                    <span className="text-[#5e4b75]">Watertight Status:</span>
                    <Badge
                      variant={
                        meshQuality.watertight
                          ? 'emerald'
                          : meshQuality.surface_area_mm2 === 0 || (meshQuality.voxel_volume_ml ?? 0) === 0
                          ? 'slate'
                          : 'rose'
                      }
                      size="sm"
                    >
                      {meshQuality.watertight
                        ? 'Watertight Closed'
                        : meshQuality.surface_area_mm2 === 0 || (meshQuality.voxel_volume_ml ?? 0) === 0
                        ? 'N/A (Outside Subvolume)'
                        : 'Open Boundaries'}
                    </Badge>
                  </div>

                  <div className="flex items-center justify-between py-1 border-b border-[#e2e8f0]">
                    <span className="text-[#5e4b75]">Euler Characteristic (χ):</span>
                    <span className={`font-mono font-bold ${meshQuality.surface_area_mm2 === 0 ? 'text-slate-400' : 'text-emerald-700'}`}>
                      {meshQuality.surface_area_mm2 !== 0 && meshQuality.euler_number !== 0 && meshQuality.euler_number != null
                        ? meshQuality.euler_number
                        : 'N/A'}
                    </span>
                  </div>

                  <div className="flex items-center justify-between py-1 border-b border-[#e2e8f0]">
                    <span className="text-[#5e4b75]">Winding Consistency:</span>
                    <Badge
                      variant={
                        ((meshQuality as any).winding_consistent ?? meshQuality.is_winding_consistent)
                          ? 'emerald'
                          : meshQuality.surface_area_mm2 === 0 || (meshQuality.voxel_volume_ml ?? 0) === 0
                          ? 'slate'
                          : 'rose'
                      }
                      size="sm"
                    >
                      {((meshQuality as any).winding_consistent ?? meshQuality.is_winding_consistent)
                        ? 'Consistent (Outward)'
                        : meshQuality.surface_area_mm2 === 0 || (meshQuality.voxel_volume_ml ?? 0) === 0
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
                      {meshQuality.surface_area_mm2 === 0
                        ? 'N/A'
                        : `${((meshQuality as any).volume_difference_pct ?? meshQuality.volume_discrepancy_percent ?? 0.0).toFixed(2)}%`}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="py-6 text-center text-xs text-[#5e4b75]">Evaluating mesh topology...</div>
              )}
            </Card>

            <Card title="Anatomical & Geometric Verification Matrix" subtitle="Validation across 7 spatial and volumetric checks">
              {meshQuality?.granular_statuses ? (
                <div className="space-y-2 text-xs">
                  {Object.entries(meshQuality.granular_statuses).map(([key, item]) => (
                    <div key={key} className="p-2 rounded-lg bg-slate-50 border border-[#e2e8f0]">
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
  );
};
