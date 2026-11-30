import React from 'react';
import { Flame } from 'lucide-react';

interface HeatmapLegendBadgeProps {
  diseaseLabel?: string | null;
}

/**
 * Compact floating color-scale pill explaining 3D Grad-CAM intensity colors.
 */
export const HeatmapLegendBadge: React.FC<HeatmapLegendBadgeProps> = ({ diseaseLabel }) => {
  return (
    <div className="bg-rose-950/90 backdrop-blur-md px-2.5 py-1.5 rounded-lg border border-rose-400/50 text-[10px] font-mono text-rose-100 shadow-md max-w-xs space-y-1">
      <div className="flex items-center gap-1.5">
        <Flame className="w-3 h-3 text-amber-400 shrink-0" />
        <span>
          AI Focus: <strong>{diseaseLabel || 'Target Finding'}</strong>
        </span>
      </div>
      <div className="flex items-center gap-1.5 text-[9px] text-rose-200/90">
        <span>Low</span>
        <div
          className="h-1.5 flex-1 rounded-full border border-white/15"
          style={{
            background:
              'linear-gradient(90deg, #3b82f6 0%, #38bdf8 30%, #fbbf24 65%, #ef4444 100%)',
          }}
        />
        <span>High</span>
      </div>
    </div>
  );
};
