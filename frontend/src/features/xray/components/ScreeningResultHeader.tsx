import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  HelpCircle,
  Printer,
  FileText,
  Stethoscope,
  UserCheck,
} from 'lucide-react';
import { ScreeningStatus, XRayOrchestrationResponse } from '@/types/xray';
import { Button } from '@/components/common/Button';
import { deriveScreeningState } from '../utils/screeningState';

interface ScreeningResultHeaderProps {
  result: XRayOrchestrationResponse;
  fileName: string;
  isPatient: boolean;
  onChangeMode: (mode: 'patient' | 'doctor') => void;
  onPrint: () => void;
  onOpenReportPreview: () => void;
}

export const ScreeningResultHeader: React.FC<ScreeningResultHeaderProps> = ({
  result,
  fileName,
  isPatient,
  onChangeMode,
  onPrint,
  onOpenReportPreview,
}) => {
  const state = deriveScreeningState(result);
  const status: ScreeningStatus = state.screeningStatus;

  const statusStyles: Record<
    ScreeningStatus,
    {
      container: string;
      accentBar: string;
      pill: string;
      iconColor: string;
      Icon: React.FC<{ className?: string }>;
    }
  > = {
    abnormal: {
      container: 'border-amber-300/90 bg-amber-50/55',
      accentBar: 'border-t-amber-500',
      pill: 'bg-amber-100 text-amber-900 border-amber-300',
      iconColor: 'text-amber-600',
      Icon: AlertTriangle,
    },
    no_abnormal_pattern: {
      container: 'border-emerald-200 bg-emerald-50/40',
      accentBar: 'border-t-emerald-500',
      pill: 'bg-emerald-50 text-emerald-800 border-emerald-200',
      iconColor: 'text-emerald-600',
      Icon: CheckCircle2,
    },
    inconclusive: {
      container: 'border-slate-300 bg-slate-50/80',
      accentBar: 'border-t-slate-400',
      pill: 'bg-slate-100 text-slate-700 border-slate-300',
      iconColor: 'text-slate-600',
      Icon: HelpCircle,
    },
  };

  const style = statusStyles[status];
  const StatusIcon = style.Icon;

  return (
    <div
      className={`bg-white rounded-2xl border border-[#e2e8f0] border-t-4 ${style.accentBar} p-5 sm:p-6 shadow-[0_4px_20px_-4px_rgba(26,8,46,0.06)] space-y-5`}
      data-testid="overall-screening-card"
    >
      {/* Clean Header & Utility Toolbar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-[#e2e8f0]">
        <div>
          <span className="text-[11px] font-semibold uppercase tracking-wider text-[#74688b]">
            {isPatient ? 'Screening Summary' : 'Clinical Screening Assessment'}
          </span>
          <h3 className="text-2xl font-bold tracking-tight text-[#201536] mt-0.5">
            Chest X-ray Analysis
          </h3>
          <p className="text-xs text-[#74688b] mt-1">
            Image: <span className="font-mono text-[#201536]">{fileName}</span>
            <span className="mx-1.5 text-slate-300">·</span>
            Study ID: <span className="font-mono text-[#201536]">{result.request_id.slice(0, 8)}</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 print:hidden">
          <div className="flex items-center bg-slate-100 p-1 rounded-xl border border-[#e2e8f0]">
            <button
              type="button"
              onClick={() => onChangeMode('patient')}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                isPatient
                  ? 'bg-white text-[#201536] shadow-xs border border-[#e2e8f0]'
                  : 'text-[#74688b] hover:text-[#201536]'
              }`}
            >
              <UserCheck className="w-3.5 h-3.5 text-emerald-600" />
              <span>Patient</span>
            </button>
            <button
              type="button"
              onClick={() => onChangeMode('doctor')}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                !isPatient
                  ? 'bg-white text-[#201536] shadow-xs border border-[#e2e8f0]'
                  : 'text-[#74688b] hover:text-[#201536]'
              }`}
            >
              <Stethoscope className="w-3.5 h-3.5 text-amber-600" />
              <span>Doctor / Researcher</span>
            </button>
          </div>

          <Button
            variant="secondary"
            size="sm"
            onClick={onOpenReportPreview}
            className="text-xs text-[#201536] bg-white"
            title="Open printable screening report preview"
          >
            <FileText className="w-3.5 h-3.5 text-amber-600" />
            <span>Report Preview</span>
          </Button>

          <Button
            variant="secondary"
            size="sm"
            onClick={onPrint}
            className="text-xs text-[#201536] bg-white"
            title="Print or save screening report as PDF"
          >
            <Printer className="w-3.5 h-3.5 text-[#74688b]" />
            <span>Print Report</span>
          </Button>
        </div>
      </div>

      {/* Level 1 Prominent Screening Outcome Box */}
      <div
        className={`rounded-xl border p-5 transition-colors ${style.container}`}
        data-testid="screening-status-banner"
        data-screening-status={status}
      >
        <div className="flex items-start gap-3.5">
          <div className="w-10 h-10 rounded-xl bg-white border border-[#e2e8f0] flex items-center justify-center shrink-0 shadow-xs">
            <StatusIcon className={`w-5 h-5 ${style.iconColor}`} />
          </div>
          <div className="space-y-1.5 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full border ${style.pill}`}
              >
                {status === 'abnormal'
                  ? 'Screening Flag'
                  : status === 'no_abnormal_pattern'
                  ? 'Screening Complete'
                  : 'Inconclusive'}
              </span>
              {!isPatient && state.decisionBasis && (
                <span className="text-[11px] text-[#74688b]">
                  {result.models_succeeded} of {result.models_executed} models succeeded
                </span>
              )}
              {result.hybrid_evidence && (
                <span
                  data-testid="hybrid-provider-status-pill"
                  className={`text-[11px] font-medium px-2.5 py-0.5 rounded-full border ${
                    result.hybrid_evidence.provider_status?.is_simulated
                      ? 'bg-rose-50 text-rose-800 border-rose-300'
                      : result.hybrid_evidence.provider_status?.status === 'SUCCESS'
                      ? 'bg-sky-50 text-sky-900 border-sky-200'
                      : result.hybrid_evidence.provider_status?.status === 'DISABLED'
                      ? 'bg-slate-50 text-slate-700 border-slate-300'
                      : 'bg-amber-50 text-amber-900 border-amber-300'
                  }`}
                >
                  {result.hybrid_evidence.provider_status?.is_simulated
                    ? 'Simulated Sandbox Secondary AI (Non-Clinical Test Only)'
                    : result.hybrid_evidence.provider_status?.status === 'SUCCESS'
                    ? 'Hybrid Evidence Compared · Not Confirmed Diagnosis'
                    : result.hybrid_evidence.provider_status?.status === 'DISABLED'
                    ? 'ML Screening Only · Secondary Clinical AI Disabled'
                    : 'ML Screening Preserved · Secondary AI Unavailable'}
                </span>
              )}
            </div>

            <h4 className="text-xl sm:text-2xl font-bold text-[#201536] leading-snug">
              {state.screeningHeadline}
            </h4>

            <p className="text-sm text-[#4c3a63] leading-relaxed max-w-2xl">
              {state.screeningSupportingText}
            </p>
          </div>
        </div>
      </div>

      {/* Restrained review caveat */}
      <p className="text-xs text-[#74688b] leading-relaxed">
        {isPatient
          ? 'Automated screening results support clinical review and do not replace evaluation by a licensed physician or radiologist.'
          : `Decision provenance: ${state.decisionBasis || 'Verified capability-driven model thresholds.'} Evaluates ${state.evaluatedDiseases.length} supported pathologies; outputs are non-diagnostic.`}
      </p>
    </div>
  );
};
