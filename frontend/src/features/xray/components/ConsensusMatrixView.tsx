import React, { useState } from 'react';
import {
  Printer,
  ChevronDown,
  ChevronUp,
  Stethoscope,
  UserCheck,
  Cpu,
  HelpCircle,
  CheckCircle2,
  AlertTriangle,
} from 'lucide-react';
import {
  CANONICAL_14_DISEASES,
  DiseaseConsensusItem,
  XRayOrchestrationResponse,
} from '@/types/xray';
import { Card } from '@/components/common/Card';
import { Badge } from '@/components/common/Badge';
import { Button } from '@/components/common/Button';
import { useAppStore } from '@/store/useAppStore';

interface ConsensusMatrixViewProps {
  result: XRayOrchestrationResponse;
  fileName: string;
  onOpenExplain?: (disease: string) => void;
}

export const ConsensusMatrixView: React.FC<ConsensusMatrixViewProps> = ({
  result,
  fileName,
  onOpenExplain,
}) => {
  const { userExperienceMode, setUserExperienceMode } = useAppStore();
  const [showTechnicalDetails, setShowTechnicalDetails] = useState<boolean>(false);

  const { summary, consensus_matrix, model_results, total_latency_ms } = result;

  const handlePrint = () => {
    window.print();
  };

  const primaryCount = summary.primary_consensus_findings.length;
  const splitCount = summary.additional_findings.length + summary.disagreements.length;
  const isPatient = userExperienceMode === 'patient';

  return (
    <div className="space-y-6">
      {/* Workstation Header Bar */}
      <Card className="border-t-4 border-t-amber-500 bg-white">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-[#e2e8f0]">
          <div>
            <div className="flex items-center gap-2 mb-1.5">
              <span className="text-[10px] font-mono uppercase tracking-wider text-amber-900 bg-amber-100 px-2 py-0.5 rounded font-semibold border border-amber-300">
                {isPatient ? 'AI Health Screening' : 'Multi-Model Consensus Engine'}
              </span>
              <span className="text-slate-300">·</span>
              <span className="text-xs text-[#74688b]">
                {result.models_succeeded} of {result.models_executed} Models Succeeded ({total_latency_ms} ms)
              </span>
            </div>
            <h3 className="text-xl font-bold text-[#201536]">
              {isPatient ? 'Chest Radiograph Health Summary' : '14-Pathology Multi-Model Consensus Matrix'}
            </h3>
            <p className="text-xs text-[#74688b] mt-0.5">
              Source file: <span className="font-mono text-slate-800">{fileName}</span> · Study ID: <span className="font-mono text-slate-800">{result.request_id.slice(0, 8)}</span>
            </p>
          </div>

          <div className="flex items-center gap-2">
            <div className="flex items-center bg-slate-100 p-1 rounded-xl border border-slate-200">
              <button
                type="button"
                onClick={() => setUserExperienceMode('doctor')}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  userExperienceMode === 'doctor'
                    ? 'bg-white text-[#201536] shadow-xs border border-slate-200'
                    : 'text-[#74688b] hover:text-[#201536]'
                }`}
              >
                <Stethoscope className="w-3.5 h-3.5 text-amber-600" />
                Doctor View
              </button>
              <button
                type="button"
                onClick={() => setUserExperienceMode('patient')}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  userExperienceMode === 'patient'
                    ? 'bg-white text-[#201536] shadow-xs border border-slate-200'
                    : 'text-[#74688b] hover:text-[#201536]'
                }`}
              >
                <UserCheck className="w-3.5 h-3.5 text-emerald-600" />
                Patient View
              </button>
            </div>

            <Button
              variant="outline"
              size="sm"
              onClick={handlePrint}
              className="flex items-center gap-1.5 text-xs text-slate-700 bg-white"
            >
              <Printer className="w-3.5 h-3.5" />
              Print Report
            </Button>
          </div>
        </div>

        {/* Study Risk Classification Banner */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 pt-4">
          <div className="md:col-span-3 p-4 rounded-xl border border-[#e2e8f0] bg-slate-50/60 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-bold uppercase tracking-wider text-[#74688b]">
                  {isPatient ? 'Analysis Overview' : 'Consensus Classification'}
                </span>
                <Badge
                  variant={primaryCount > 0 ? 'rose' : splitCount > 0 ? 'amber' : 'emerald'}
                  size="md"
                >
                  {isPatient
                    ? (primaryCount > 0 ? 'Findings Detected' : splitCount > 0 ? 'Borderline Finding' : 'Normal Screening')
                    : summary.overall_clinical_status}
                </Badge>
              </div>

              {isPatient ? (
                <div className="space-y-2">
                  <p className="text-sm text-slate-800 leading-relaxed font-medium">
                    {summary.patient_friendly_summary}
                  </p>
                  <p className="text-xs text-slate-500">
                    Important: This automated screening report is provided for informational and clinical decision-support purposes and must be interpreted by your treating physician.
                  </p>
                </div>
              ) : (
                <div className="space-y-1.5">
                  <p className="text-xs font-mono text-slate-800 whitespace-pre-line leading-relaxed">
                    {summary.doctor_technical_summary}
                  </p>
                </div>
              )}
            </div>
          </div>

          <div className="p-4 rounded-xl border border-[#e2e8f0] bg-white flex flex-col justify-center items-center text-center">
            <span className="text-[11px] font-semibold text-[#74688b] uppercase tracking-wider mb-1">
              Estimated Normal Probability
            </span>
            <div className="text-3xl font-extrabold text-[#201536]">
              {(summary.normal_study_probability * 100).toFixed(1)}%
            </div>
            <div className="w-full bg-slate-100 rounded-full h-2 mt-3 overflow-hidden">
              <div
                className={`h-2 rounded-full transition-all ${
                  summary.normal_study_probability >= 0.80
                    ? 'bg-emerald-500'
                    : summary.normal_study_probability >= 0.40
                    ? 'bg-amber-500'
                    : 'bg-rose-500'
                }`}
                style={{ width: `${summary.normal_study_probability * 100}%` }}
              />
            </div>
            <span className="text-[10px] text-slate-600 mt-2">
              Based on {result.models_succeeded} independent architectures
            </span>
          </div>
        </div>
      </Card>

      {/* 14-Disease Consensus Matrix Grid */}
      <Card className="bg-white">
        <div className="flex items-center justify-between pb-3 border-b border-[#e2e8f0]">
          <div>
            <h4 className="text-base font-bold text-[#201536]">
              {isPatient ? 'Evaluated Thoracic Conditions' : 'Canonical 14-Pathology Screening Results'}
            </h4>
            <p className="text-xs text-[#74688b]">
              {isPatient
                ? 'All 14 standard conditions screened across independent models'
                : 'Independent model evaluations; activations are never averaged across models.'}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-slate-500">
              Showing {CANONICAL_14_DISEASES.length} standard pathologies
            </span>
          </div>
        </div>

        <div className="divide-y divide-slate-100 mt-2">
          {CANONICAL_14_DISEASES.map((disease) => {
            const item: DiseaseConsensusItem = consensus_matrix[disease] || {
              disease,
              eligible_models_count: 0,
              positive_models_count: 0,
              agreement_score: 0.0,
              mean_probability: 0.0,
              consensus_status: 'NOT_EVALUATED',
              contributing_models: {},
              clinical_significance: 'NONE',
              narrative_summary: 'Not evaluated by current model set.',
            };

            const isPrimary = item.consensus_status === 'PRIMARY_CONSENSUS';
            const isSplit =
              item.consensus_status === 'ADDITIONAL_FINDINGS' ||
              item.consensus_status === 'DISAGREEMENT';
            const isNeg = item.consensus_status === 'CONCURRENCE_NEGATIVE';
            const isNotEval = item.consensus_status === 'NOT_EVALUATED';

            return (
              <div
                key={disease}
                className={`py-3.5 px-3 rounded-lg transition-colors ${
                  isPrimary
                    ? 'bg-rose-50/50 hover:bg-rose-50'
                    : isSplit
                    ? 'bg-amber-50/40 hover:bg-amber-50'
                    : 'hover:bg-slate-50/60'
                }`}
              >
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                  {/* Disease Info */}
                  <div className="min-w-[200px]">
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-bold text-[#201536]">{disease}</span>
                      {onOpenExplain && (
                        <button
                          type="button"
                          onClick={() => onOpenExplain(disease)}
                          className="text-slate-400 hover:text-amber-600 transition-colors"
                          title={`Explain ${disease}`}
                        >
                          <HelpCircle className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                    <span className="text-[11px] text-[#74688b]">
                      {isPatient ? (
                        isNotEval
                          ? 'Not evaluated by standard model set'
                          : isNeg
                          ? 'No abnormal signs detected'
                          : isPrimary
                          ? 'Multiple models detected potential signs'
                          : 'Borderline or isolated detection'
                      ) : (
                        isNotEval
                          ? 'Requires extended 14-disease classifier'
                          : `${item.positive_models_count} of ${item.eligible_models_count} models positive`
                      )}
                    </span>
                  </div>

                  {/* Agreement / Activation Bar (Doctor Mode) or Visual Gauge (Patient Mode) */}
                  <div className="flex-1 max-w-xs">
                    {!isNotEval && (
                      isPatient ? (
                        <div className="flex items-center gap-2">
                          {isNeg ? (
                            <span className="flex items-center gap-1.5 text-xs text-emerald-700 font-medium">
                              <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                              Normal / Negative
                            </span>
                          ) : (
                            <span className="flex items-center gap-1.5 text-xs text-amber-700 font-medium">
                              <AlertTriangle className="w-4 h-4 text-amber-600" />
                              Review with Doctor
                            </span>
                          )}
                        </div>
                      ) : (
                        <div className="space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-slate-500 font-medium">Mean Activation:</span>
                            <span className="font-mono font-bold text-slate-800">
                              {(item.mean_probability * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="w-full bg-slate-200 rounded-full h-1.5 overflow-hidden">
                            <div
                              className={`h-1.5 rounded-full ${
                                isPrimary
                                  ? 'bg-rose-500'
                                  : isSplit
                                  ? 'bg-amber-500'
                                  : 'bg-emerald-500'
                              }`}
                              style={{ width: `${Math.max(item.mean_probability * 100, 2)}%` }}
                            />
                          </div>
                        </div>
                      )
                    )}
                  </div>

                  {/* Consensus Status Badge */}
                  <div className="min-w-[170px] text-right">
                    {isPatient ? (
                      isPrimary ? (
                        <Badge variant="rose" size="sm">Positive Finding</Badge>
                      ) : isSplit ? (
                        <Badge variant="amber" size="sm">Possible Finding</Badge>
                      ) : isNeg ? (
                        <Badge variant="emerald" size="sm">Normal</Badge>
                      ) : (
                        <Badge variant="slate" size="sm">Not Evaluated</Badge>
                      )
                    ) : (
                      <>
                        {isPrimary && (
                          <Badge variant="rose" size="sm">
                            Primary Consensus ({item.positive_models_count}/{item.eligible_models_count})
                          </Badge>
                        )}
                        {item.consensus_status === 'ADDITIONAL_FINDINGS' && (
                          <Badge variant="amber" size="sm">
                            Isolated Finding ({item.positive_models_count}/{item.eligible_models_count})
                          </Badge>
                        )}
                        {item.consensus_status === 'DISAGREEMENT' && (
                          <Badge variant="amber" size="sm">
                            Model Disagreement ({item.positive_models_count}/{item.eligible_models_count})
                          </Badge>
                        )}
                        {isNeg && (
                          <Badge variant="emerald" size="sm">
                            Unanimous Negative (0/{item.eligible_models_count})
                          </Badge>
                        )}
                        {isNotEval && (
                          <Badge variant="slate" size="sm">
                            Not Evaluated
                          </Badge>
                        )}
                      </>
                    )}
                  </div>
                </div>

                {/* Individual Model Badges (Doctor Mode Only) */}
                {!isPatient && Object.keys(item.contributing_models).length > 0 && (
                  <div className="flex flex-wrap gap-1.5 mt-2.5 pt-2 border-t border-slate-200/60">
                    {Object.entries(item.contributing_models).map(([mId, c]) => (
                      <span
                        key={mId}
                        className={`text-[10px] font-mono px-2 py-0.5 rounded border ${
                          c.is_positive
                            ? 'bg-rose-50 text-rose-800 border-rose-200 font-semibold'
                            : 'bg-slate-50 text-slate-600 border-slate-200'
                        }`}
                      >
                        {c.model_name.split(' ')[0]}: {(c.probability * 100).toFixed(1)}% (
                        {c.is_positive ? 'Above' : 'Below'} threshold {(c.threshold * 100).toFixed(0)}%)
                      </span>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </Card>

      {/* Level 3: Advanced Technical Telemetry Collapsible (Doctor Mode Only) */}
      {!isPatient && (
        <Card className="bg-white">
          <button
            type="button"
            onClick={() => setShowTechnicalDetails(!showTechnicalDetails)}
            className="w-full flex items-center justify-between text-left text-xs font-semibold text-[#201536]"
          >
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-amber-500" />
              <span>Level 3: Research Architecture Lineage & Model Execution Telemetry</span>
            </div>
            {showTechnicalDetails ? (
              <ChevronUp className="w-4 h-4 text-slate-400" />
            ) : (
              <ChevronDown className="w-4 h-4 text-slate-400" />
            )}
          </button>

          {showTechnicalDetails && (
            <div className="mt-4 pt-3 border-t border-slate-100 space-y-3">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {Object.entries(model_results).map(([mId, m]) => (
                  <div key={mId} className="p-3 rounded-lg border border-slate-200 bg-slate-50/50">
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-xs font-bold text-[#201536]">{m.display_name}</span>
                      <Badge variant={m.status === 'SUCCESS' ? 'emerald' : 'rose'} size="sm">
                        {m.status} ({m.latency_ms} ms)
                      </Badge>
                    </div>
                    <div className="text-[11px] font-mono text-slate-600 space-y-0.5">
                      <div>Architecture: {m.architecture} ({m.parameters.toLocaleString()} params)</div>
                      <div>SHA-256: {m.checkpoint_sha256 ? `${m.checkpoint_sha256.slice(0, 16)}...` : 'N/A'}</div>
                      {m.binary_classification && (
                        <div className="font-semibold text-slate-800">
                          Binary Classification: {m.binary_classification} ({((m.binary_probability ?? 0) * 100).toFixed(1)}%)
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>

              <div className="p-3 bg-amber-50 rounded-lg border border-amber-200 text-xs text-amber-900 leading-relaxed">
                <span className="font-semibold">Clinical Research Disclaimer:</span> {result.disclaimer}
              </div>
            </div>
          )}
        </Card>
      )}
    </div>
  );
};
