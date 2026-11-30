import React from 'react';
import { Crosshair } from 'lucide-react';
import { Card } from '@/components/common/Card';
import { Button } from '@/components/common/Button';
import { Badge } from '@/components/common/Badge';
import { CTAnnotationItem } from '@/types/ct';
import { CTGuideTip } from './CTGuideTip';

interface CTNoduleRegistryPanelProps {
  annotations: CTAnnotationItem[];
  selectedNoduleId: string | null;
  onJumpToNodule: (nodule: CTAnnotationItem) => void;
}

const getDiameterBadge = (diameterMm?: number) => {
  const val = typeof diameterMm === 'number' ? diameterMm : 0;
  if (val >= 10) return { label: 'Prominent', variant: 'rose' as const };
  if (val >= 6) return { label: 'Moderate', variant: 'amber' as const };
  return { label: 'Small', variant: 'emerald' as const };
};

export const CTNoduleRegistryPanel: React.FC<CTNoduleRegistryPanelProps> = ({
  annotations,
  selectedNoduleId,
  onJumpToNodule,
}) => {
  return (
    <Card
      title="Mapped LUNA16 Nodule Coordinates"
      subtitle="Annotated pulmonary nodules matched to this CT scan"
      headerAction={
        <CTGuideTip title="About Nodule Coordinates" buttonLabel="Column guide">
          <strong>Physical (mm)</strong> gives real-world patient space coordinates used in LUNA16, while{' '}
          <strong>Voxel (X, Y, Z)</strong> gives the exact pixel index inside this CT matrix. Click{' '}
          <strong>Jump to Slice</strong> to open the matching 2D slice immediately.
        </CTGuideTip>
      }
    >
      {annotations.length === 0 ? (
        <div className="py-10 text-center text-xs text-[#5e4b75]">
          No LUNA16 pulmonary nodule annotations are mapped to this scan volume.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="bg-slate-50 border-b border-[#e2e8f0] text-[#5e4b75] uppercase text-[10px]">
              <tr>
                <th className="p-3">Nodule ID</th>
                <th className="p-3">Size Class</th>
                <th className="p-3">Diameter</th>
                <th className="p-3">Voxel (X, Y, Z)</th>
                <th className="p-3">Physical Center (mm)</th>
                <th className="p-3">Bounds</th>
                <th className="p-3">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#e2e8f0]">
              {annotations.map((nodule) => {
                const sizeMeta = getDiameterBadge(nodule.diameter_mm);
                return (
                  <tr
                    key={nodule.nodule_id}
                    className={`hover:bg-amber-50/30 transition-colors ${
                      selectedNoduleId === nodule.nodule_id ? 'bg-amber-50/60' : ''
                    }`}
                  >
                    <td className="p-3 font-semibold text-[#1a082e]">{nodule.nodule_id}</td>
                    <td className="p-3">
                      <Badge variant={sizeMeta.variant} size="sm">
                        {sizeMeta.label}
                      </Badge>
                    </td>
                    <td className="p-3 text-amber-800 font-bold">
                      {typeof nodule.diameter_mm === 'number'
                        ? nodule.diameter_mm.toFixed(1)
                        : nodule.diameter_mm ?? '0.0'}{' '}
                      mm
                    </td>
                    <td className="p-3 text-[#1a082e]">
                      ({nodule.voxel_x}, {nodule.voxel_y}, {nodule.voxel_z})
                    </td>
                    <td className="p-3 text-[#5e4b75]">
                      ({typeof nodule.coordX_mm === 'number' ? nodule.coordX_mm.toFixed(1) : nodule.coordX_mm ?? '0.0'},{' '}
                      {typeof nodule.coordY_mm === 'number' ? nodule.coordY_mm.toFixed(1) : nodule.coordY_mm ?? '0.0'},{' '}
                      {typeof nodule.coordZ_mm === 'number' ? nodule.coordZ_mm.toFixed(1) : nodule.coordZ_mm ?? '0.0'})
                    </td>
                    <td className="p-3">
                      <Badge variant={nodule.inside_volume ? 'emerald' : 'rose'} size="sm">
                        {nodule.inside_volume ? 'Inside Scan' : 'Outside'}
                      </Badge>
                    </td>
                    <td className="p-3">
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => onJumpToNodule(nodule)}
                        className="text-amber-900 border-amber-300 bg-amber-50 hover:bg-amber-100 text-xs py-1 px-2.5 flex items-center gap-1.5 transition-all shadow-xs font-semibold"
                      >
                        <Crosshair className="w-3.5 h-3.5 text-amber-600" />
                        <span>Jump to Slice</span>
                      </Button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
};
