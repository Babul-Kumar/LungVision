import React from 'react';
import { Loader2 } from 'lucide-react';

export const RouteLoadingSkeleton: React.FC = () => {
  return (
    <div className="w-full space-y-6 py-2 animate-panel-enter" role="status" aria-label="Loading module">
      {/* Header Skeleton Banner */}
      <div className="bg-white border border-[#e2e8f0] rounded-2xl p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4 shadow-xs">
        <div className="space-y-2.5 flex-1">
          <div className="h-4 w-36 rounded-md skeleton-shimmer" />
          <div className="h-7 w-72 max-w-full rounded-lg skeleton-shimmer" />
          <div className="h-3.5 w-96 max-w-full rounded-md skeleton-shimmer" />
        </div>
        <div className="flex items-center gap-2.5 px-3.5 py-2 rounded-xl bg-amber-50 border border-amber-200 text-amber-900 shrink-0 self-start sm:self-center">
          <Loader2 className="w-4 h-4 text-amber-600 animate-spin" />
          <div className="text-left">
            <p className="text-[11px] font-mono uppercase tracking-wider font-semibold">
              Initializing Workstation
            </p>
            <p className="text-[10px] text-[#5e4b75]">Loading diagnostic module & dynamic assets...</p>
          </div>
        </div>
      </div>

      {/* Metric Cards Skeleton Row */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {[0, 1, 2].map((idx) => (
          <div
            key={idx}
            className="bg-white border border-[#e2e8f0] rounded-2xl p-5 space-y-3 shadow-xs"
          >
            <div className="flex items-center justify-between">
              <div className="w-10 h-10 rounded-xl skeleton-shimmer" />
              <div className="h-5 w-20 rounded-full skeleton-shimmer" />
            </div>
            <div className="h-5 w-40 rounded-md skeleton-shimmer" />
            <div className="h-3.5 w-full rounded-md skeleton-shimmer" />
            <div className="h-3.5 w-4/5 rounded-md skeleton-shimmer" />
          </div>
        ))}
      </div>

      {/* Main Content Split Skeleton */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 bg-white border border-[#e2e8f0] rounded-2xl p-6 h-64 space-y-4 shadow-xs">
          <div className="h-5 w-44 rounded-md skeleton-shimmer" />
          <div className="h-36 w-full rounded-xl skeleton-shimmer" />
        </div>
        <div className="lg:col-span-7 bg-white border border-[#e2e8f0] rounded-2xl p-6 h-64 space-y-4 shadow-xs">
          <div className="h-5 w-52 rounded-md skeleton-shimmer" />
          <div className="space-y-2.5">
            <div className="h-10 w-full rounded-xl skeleton-shimmer" />
            <div className="h-10 w-full rounded-xl skeleton-shimmer" />
            <div className="h-10 w-11/12 rounded-xl skeleton-shimmer" />
          </div>
        </div>
      </div>
    </div>
  );
};

export default RouteLoadingSkeleton;
