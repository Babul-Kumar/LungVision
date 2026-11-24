import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  AlertCircle,
  Clock,
  XCircle,
  Loader2,
  RefreshCw,
} from 'lucide-react';
import { Button } from './Button';

export type ProcessingLifecycleState =
  | 'IDLE'
  | 'FILE_SELECTED'
  | 'VALIDATING'
  | 'UPLOADING'
  | 'UPLOAD_ACCEPTED'
  | 'PROCESSING'
  | 'FINALIZING'
  | 'COMPLETED'
  | 'FAILED'
  | 'CANCELLED';

export interface StageDefinition {
  id: string;
  label: string;
  description: string;
}

export interface ProcessingStatusPanelProps {
  state: ProcessingLifecycleState;
  currentStageIndex: number;
  stages: StageDefinition[];
  progressPercent?: number; // 0 to 100, or undefined for indeterminate
  errorMessage?: string | null;
  startTime?: number | null; // Date.now() timestamp when processing began
  onCancel?: () => void;
  onRetry?: () => void;
  onReset?: () => void;
  compact?: boolean;
}

export const ProcessingStatusPanel: React.FC<ProcessingStatusPanelProps> = ({
  state,
  currentStageIndex,
  stages,
  progressPercent,
  errorMessage,
  startTime,
  onCancel,
  onRetry,
  onReset,
  compact = false,
}) => {
  const [elapsedSeconds, setElapsedSeconds] = useState<number>(0);

  // Real-time elapsed timer
  useEffect(() => {
    if (!startTime || state === 'IDLE' || state === 'COMPLETED' || state === 'FAILED' || state === 'CANCELLED') {
      return;
    }

    const interval = setInterval(() => {
      setElapsedSeconds(Math.max(0, Math.floor((Date.now() - startTime) / 1000)));
    }, 200);

    return () => clearInterval(interval);
  }, [startTime, state]);

  // Format mm:ss
  const formatTime = (secs: number) => {
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  };

  const isWorking =
    state === 'VALIDATING' ||
    state === 'UPLOADING' ||
    state === 'UPLOAD_ACCEPTED' ||
    state === 'PROCESSING' ||
    state === 'FINALIZING';

  const activeStage = stages[currentStageIndex] || stages[0];

  return (
    <div
      className={`rounded-xl border transition-all duration-300 ${
        state === 'FAILED'
          ? 'bg-rose-50/90 border-rose-300 text-rose-950'
          : state === 'CANCELLED'
          ? 'bg-slate-50 border-slate-300 text-slate-800'
          : state === 'COMPLETED'
          ? 'bg-emerald-50/70 border-emerald-300 text-emerald-950'
          : 'bg-white/95 border-[#e2e8f0] text-[#201536] shadow-xs'
      } ${compact ? 'p-3' : 'p-5'}`}
      role="region"
      aria-live="polite"
    >
      {/* Top Header: State Badge, Stage Counter, and Timer */}
      <div className="flex items-center justify-between gap-3 mb-3 pb-2.5 border-b border-[#e2e8f0]/80">
        <div className="flex items-center gap-2">
          {isWorking ? (
            <Loader2 className="w-4 h-4 text-amber-600 animate-spin shrink-0" />
          ) : state === 'COMPLETED' ? (
            <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
          ) : state === 'FAILED' ? (
            <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
          ) : state === 'CANCELLED' ? (
            <XCircle className="w-4 h-4 text-slate-500 shrink-0" />
          ) : (
            <div className="w-2.5 h-2.5 rounded-full bg-slate-400 shrink-0" />
          )}

          <div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-bold tracking-tight uppercase font-mono">
                {state.replace('_', ' ')}
              </span>
              {isWorking && (
                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-100 text-amber-900 border border-amber-300 font-semibold">
                  Step {Math.min(currentStageIndex + 1, stages.length)} of {stages.length}
                </span>
              )}
            </div>
            <p className="text-[11px] text-[#74688b] mt-0.5 font-medium">
              {state === 'FAILED'
                ? errorMessage || 'Processing failed. Please check file format and try again.'
                : state === 'CANCELLED'
                ? 'Processing was cancelled by user.'
                : state === 'COMPLETED'
                ? 'Analysis complete. Verified findings rendered below.'
                : activeStage?.description || 'Awaiting file input.'}
            </p>
          </div>
        </div>

        {/* Right side: Timer and Cancel Button */}
        <div className="flex items-center gap-3 shrink-0">
          {startTime && (
            <div className="flex items-center gap-1.5 font-mono text-xs text-[#74688b] bg-slate-100 px-2 py-1 rounded border border-[#e2e8f0]">
              <Clock className="w-3 h-3 text-amber-600" />
              <span>{formatTime(elapsedSeconds)}</span>
            </div>
          )}

          {isWorking && onCancel && (
            <Button
              variant="outline"
              size="sm"
              onClick={onCancel}
              className="text-xs py-1 px-2.5 text-slate-600 hover:text-rose-700 hover:border-rose-300 hover:bg-rose-50"
            >
              Cancel
            </Button>
          )}

          {state === 'FAILED' && onRetry && (
            <Button
              variant="outline"
              size="sm"
              onClick={onRetry}
              className="text-xs py-1 px-2.5 text-rose-700 border-rose-300 hover:bg-rose-100"
            >
              <RefreshCw className="w-3 h-3 mr-1" />
              Retry
            </Button>
          )}

          {(state === 'COMPLETED' || state === 'CANCELLED') && onReset && (
            <Button
              variant="ghost"
              size="sm"
              onClick={onReset}
              className="text-xs py-1 px-2.5 text-[#74688b] hover:text-[#201536]"
            >
              Reset
            </Button>
          )}
        </div>
      </div>

      {/* Progress Bar */}
      {isWorking && (
        <div className="space-y-1.5 mb-3">
          <div className="flex justify-between text-[11px] font-mono">
            <span className="text-[#201536] font-semibold">{activeStage?.label}</span>
            <span className="text-amber-800 font-bold">
              {progressPercent !== undefined ? `${Math.round(progressPercent)}%` : 'In progress...'}
            </span>
          </div>
          <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden border border-[#e2e8f0]">
            {progressPercent !== undefined ? (
              <div
                className="h-full bg-gradient-to-r from-amber-500 to-amber-600 rounded-full transition-all duration-300"
                style={{ width: `${Math.max(4, Math.min(progressPercent, 100))}%` }}
              />
            ) : (
              <div className="h-full bg-gradient-to-r from-amber-500 via-amber-400 to-amber-600 rounded-full animate-pulse w-3/4" />
            )}
          </div>
        </div>
      )}

      {/* Multi-Stage Stepper Track */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2">
        {stages.map((stage, idx) => {
          const isDone = currentStageIndex > idx || state === 'COMPLETED';
          const isCurrent = currentStageIndex === idx && isWorking;

          return (
            <div
              key={stage.id}
              className={`p-2 rounded-lg border text-left transition-all ${
                isCurrent
                  ? 'bg-amber-50/80 border-amber-400 shadow-xs'
                  : isDone
                  ? 'bg-emerald-50/50 border-emerald-200 text-emerald-900'
                  : 'bg-slate-50/60 border-slate-200/80 text-slate-500 opacity-70'
              }`}
            >
              <div className="flex items-center gap-1.5 mb-0.5">
                {isDone ? (
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                ) : isCurrent ? (
                  <Loader2 className="w-3.5 h-3.5 text-amber-600 animate-spin shrink-0" />
                ) : (
                  <div className="w-3.5 h-3.5 rounded-full border border-slate-300 flex items-center justify-center text-[9px] font-mono font-bold text-slate-400">
                    {idx + 1}
                  </div>
                )}
                <span
                  className={`text-[11px] font-semibold truncate ${
                    isCurrent ? 'text-amber-950 font-bold' : isDone ? 'text-emerald-950' : 'text-slate-600'
                  }`}
                >
                  {stage.label}
                </span>
              </div>
              <p className="text-[10px] text-[#74688b] leading-tight line-clamp-2">
                {stage.description}
              </p>
            </div>
          );
        })}
      </div>
    </div>
  );
};
