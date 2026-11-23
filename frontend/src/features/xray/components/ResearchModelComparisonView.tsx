import React from 'react';
import {
  Download,
  Printer,
  HelpCircle,
  Clock,
  Layers,
  ArrowRight,
  TrendingUp,
  TrendingDown,
  Minus,
  CheckCircle2,
  AlertTriangle,
  Info,
  ShieldCheck,
} from 'lucide-react';
import {
  EXPECTED_6_DISEASES,
  DiseaseName,
  XRayComparisonResponse,
} from '@/types/xray';
import { Badge } from '@/components/common/Badge';

interface ResearchModelComparisonViewProps {
  fileName?: string;
  fileSize?: number;
  comparisonResult: XRayComparisonResponse | null;
  isLoading: boolean;
  onOpenExplainability: (disease?: DiseaseName) => void;
  onOpenGlossary: () => void;
}

export const ResearchModelComparisonView: React.FC<ResearchModelComparisonViewProps> = ({
  fileName,
  fileSize,
  comparisonResult,
  isLoading,
  onOpenExplainability,
  onOpenGlossary,
}) => {
  if (isLoading) {
    return (
      <div className="p-12 text-center border border-[#e2e8f0] rounded-2xl bg-white space-y-4 shadow-xs">
        <div className="w-12 h-12 rounded-full border-4 border-amber-500 border-t-transparent animate-spin mx-auto" />
        <h4 className="text-base font-semibold text-[#1a082e]">Executing Dual Model Inference</h4>
        <p className="text-xs text-[#5e4b75] max-w-md mx-auto">
          Running independent forward passes through Phase 7 Baseline and Phase 10A Fine-Tuned checkpoints.
          Neither model output is averaged.
        </p>
      </div>
    );
  }

  if (!comparisonResult) {
    return (
      <div className="p-10 text-center border border-dashed border-[#cbd5e1] rounded-2xl bg-white space-y-3 shadow-xs">
        <Layers className="w-10 h-10 text-amber-600 mx-auto" />
        <h4 className="text-base font-semibold text-[#1a082e]">Research Model Comparison Standby</h4>
        <p className="text-xs text-[#5e4b75] max-w-md mx-auto">
          Upload a frontal thoracic radiograph and click &quot;Compare Models&quot; to evaluate Phase 7 (Baseline)
          and Phase 10A (Fine-Tuned) side-by-side with independent activations and delta probabilities.
        </p>
      </div>
    );
  }

  const p7 = comparisonResult.primary_baseline_model || (comparisonResult as any).phase7_baseline;
  const p10a = comparisonResult.fine_tuned_candidate_model || (comparisonResult as any).phase10a_comparison;
  const deltas = comparisonResult.delta_probabilities || {};
  const isSourceValidated = Boolean(comparisonResult.is_source_validated);

  const handleExportJson = () => {
    const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(comparisonResult, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute('href', dataStr);
    downloadAnchor.setAttribute('download', `lungvision_model_comparison_${Date.now()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  return (
    <div className="space-y-5 animate-in fade-in duration-300">
      {/* Top Telemetry & Export Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-4 rounded-xl bg-white border border-[#e2e8f0] shadow-xs">
        <div className="flex items-center gap-3">
          <Badge variant="amber" size="md">
            Dual-Model Research Comparison
          </Badge>
          <span className="text-xs font-mono text-[#5e4b75]">
            {fileName ? `${fileName} (${fileSize ? (fileSize / (1024 * 1024)).toFixed(2) : '0'} MB) · ` : ''}
            Validation Source: <strong className="text-[#1a082e] font-semibold">{comparisonResult.image_source}</strong>
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={handleExportJson}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#e2e8f0] hover:border-amber-400 text-[#1a082e] hover:text-amber-800 transition-all shadow-xs"
            title="Download Comparison JSON"
          >
            <Download className="w-3.5 h-3.5 text-slate-500" />
            <span>Export Comparison</span>
          </button>
          <button
            onClick={() => window.print()}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#e2e8f0] hover:border-slate-400 text-[#1a082e] transition-all shadow-xs"
            title="Print or Save Report"
          >
            <Printer className="w-3.5 h-3.5 text-slate-500" />
            <span>Print Report</span>
          </button>
          <button
            onClick={onOpenGlossary}
            className="p-1.5 rounded-lg text-[#5e4b75] hover:text-[#1a082e] hover:bg-slate-50 bg-white border border-[#e2e8f0] shadow-xs"
            title="Terminology Glossary"
          >
            <HelpCircle className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Mandatory Non-Averaging Banner */}
      <div className="p-3.5 rounded-xl bg-amber-50/80 border border-amber-300 text-xs text-amber-950 flex items-start gap-2.5 shadow-xs">
        <ShieldCheck className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
        <div className="space-y-0.5 leading-relaxed">
          <div className="font-bold text-amber-900 uppercase tracking-wide text-[11px]">
            Strict Non-Averaging Research Guarantee
          </div>
          <div>
            Model outputs are strictly evaluated independently from their respective frozen checkpoints and are{' '}
            <strong>never averaged</strong>. Each neural network calculates its own independent feature representations,
            logits, and probabilities.
          </div>
        </div>
      </div>

      {/* Validation Source Status Banner */}
      <div
        className={`p-3.5 rounded-xl border text-xs flex items-start gap-2.5 shadow-xs ${
          isSourceValidated
            ? 'bg-emerald-50/80 border-emerald-300 text-emerald-950'
            : 'bg-slate-50 border-slate-300 text-slate-800'
        }`}
      >
        {isSourceValidated ? (
          <CheckCircle2 className="w-5 h-5 text-emerald-700 shrink-0 mt-0.5" />
        ) : (
          <Info className="w-5 h-5 text-slate-600 shrink-0 mt-0.5" />
        )}
        <div className="space-y-0.5 leading-relaxed">
          <div className="font-bold uppercase tracking-wide text-[11px]">
            {isSourceValidated
              ? `Source-Validated Context: ${comparisonResult.image_source}`
              : 'Unvalidated Upload Source Context'}
          </div>
          <div className="text-[11px]">
            {isSourceValidated
              ? 'The radiograph was declared from a validated benchmark source cohort. Dataset-calibrated operating points are applied.'
              : 'This image is an unvalidated/arbitrary upload. Decision thresholds are displayed as experimental research cutoffs; activations are continuous sigmoid probabilities and do not constitute a clinically validated diagnosis.'}
          </div>
        </div>
      </div>

      {/* Side-by-Side Model Specification Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Phase 7 Baseline Card */}
        <div className="p-4 rounded-xl bg-white border border-[#e2e8f0] space-y-2 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-mono uppercase tracking-wider text-amber-900 font-semibold">
              Default Baseline Model
            </span>
            <Badge variant="amber" size="sm">Phase 7 Baseline</Badge>
          </div>
          <h4 className="text-sm font-bold text-[#1a082e]">Phase 7 MultiScaleDenseNet121</h4>
          <div className="text-[11px] font-mono text-[#5e4b75] space-y-1">
            <div><strong>Weights:</strong> <code>msd121_224_weighted_bce_direct.pth</code></div>
            <div><strong>SHA-256:</strong> <code>{p7.checkpoint_sha256.substring(0, 16)}...</code></div>
            <div><strong>Parameters:</strong> 8,071,942 trainable</div>
            <div><strong>Profile:</strong> <code>{p7.threshold_profile_id}</code></div>
            <div className="flex items-center gap-1 text-amber-800 font-semibold">
              <Clock className="w-3.5 h-3.5" /> Latency: {p7.inference_time_ms.toFixed(1)} ms
            </div>
          </div>
        </div>

        {/* Phase 10A Candidate Card */}
        <div className="p-4 rounded-xl bg-white border border-[#e2e8f0] space-y-2 shadow-xs">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-mono uppercase tracking-wider text-purple-900 font-semibold">
              Fine-Tuned Candidate
            </span>
            <Badge variant="purple" size="sm">Phase 10A Fine-Tuned</Badge>
          </div>
          <h4 className="text-sm font-bold text-[#1a082e]">Phase 10A MultiScaleDenseNet121</h4>
          <div className="text-[11px] font-mono text-[#5e4b75] space-y-1">
            <div><strong>Weights:</strong> <code>phase10A_best.pth</code></div>
            <div><strong>SHA-256:</strong> <code>{p10a.checkpoint_sha256.substring(0, 16)}...</code></div>
            <div><strong>Parameters:</strong> 8,071,942 trainable</div>
            <div><strong>Profile:</strong> <code>{p10a.threshold_profile_id}</code></div>
            <div className="flex items-center gap-1 text-purple-800 font-semibold">
              <Clock className="w-3.5 h-3.5" /> Latency: {p10a.inference_time_ms.toFixed(1)} ms
            </div>
          </div>
        </div>
      </div>

      {/* Side-by-Side 6 Pathology Comparative Table */}
      <div className="p-4 rounded-xl bg-white border border-[#e2e8f0] space-y-3 shadow-xs">
        <div className="flex items-center justify-between">
          <h4 className="text-xs font-bold uppercase tracking-wider text-[#1a082e]">
            Pathology Comparative Grid (Strict 6-Disease Order)
          </h4>
          <span className="text-[11px] font-mono text-[#5e4b75]">
            Delta = <span className="font-semibold text-purple-900">P(Phase 10A)</span> − <span className="font-semibold text-amber-900">P(Phase 7)</span>
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse font-mono">
            <thead>
              <tr className="border-b border-[#e2e8f0] text-[#5e4b75] bg-slate-50 font-semibold uppercase text-[10px] tracking-wider">
                <th className="py-2.5 px-3">Pathology</th>
                <th className="py-2.5 px-3">Phase 7 Baseline</th>
                <th className="py-2.5 px-3">Phase 7 Status</th>
                <th className="py-2.5 px-3">Phase 10A Fine-Tuned</th>
                <th className="py-2.5 px-3">Phase 10A Status</th>
                <th className="py-2.5 px-3 text-right">Probability Delta (ΔP)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#e2e8f0] text-[#1a082e]">
              {EXPECTED_6_DISEASES.map((disease) => {
                const pred7 = p7.predictions[disease];
                const pred10a = p10a.predictions[disease];
                const delta = deltas[disease] ?? 0;
                const deltaPercent = (delta * 100).toFixed(2);

                const status7 = pred7?.classification_status ?? (pred7?.experimental_flag ? 'POSITIVE' : 'NEGATIVE');
                const status10a = pred10a?.classification_status ?? (pred10a?.experimental_flag ? 'POSITIVE' : 'NEGATIVE');

                return (
                  <tr key={disease} className="hover:bg-amber-50/30 transition-colors">
                    <td className="py-3 px-3 font-semibold text-[#1a082e]">
                      <button
                        onClick={() => onOpenExplainability(disease)}
                        className="text-left hover:text-amber-700 hover:underline transition-colors"
                      >
                        {disease}
                      </button>
                    </td>

                    {/* Phase 7 Prob */}
                    <td className="py-3 px-3">
                      <div className="font-bold text-amber-900">
                        {((pred7?.probability ?? 0) * 100).toFixed(2)}%
                      </div>
                      <div className="text-[10px] text-[#5e4b75]">
                        Cutoff: {((pred7?.threshold ?? 0) * 100).toFixed(2)}%
                      </div>
                    </td>

                    {/* Phase 7 Status */}
                    <td className="py-3 px-3">
                      {status7 === 'POSITIVE' ? (
                        <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-amber-100 text-amber-900 border border-amber-300">
                          POSITIVE
                        </span>
                      ) : status7 === 'NEGATIVE' ? (
                        <span className="px-2 py-0.5 rounded text-[10px] font-medium bg-slate-100 text-slate-700 border border-slate-300">
                          NEGATIVE
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 rounded text-[10px] font-medium bg-amber-50 text-amber-800 border border-amber-200">
                          UNVALIDATED REF
                        </span>
                      )}
                    </td>

                    {/* Phase 10A Prob */}
                    <td className="py-3 px-3">
                      <div className="font-bold text-purple-900">
                        {((pred10a?.probability ?? 0) * 100).toFixed(2)}%
                      </div>
                      <div className="text-[10px] text-[#5e4b75]">
                        Cutoff: {((pred10a?.threshold ?? 0) * 100).toFixed(2)}%
                      </div>
                    </td>

                    {/* Phase 10A Status */}
                    <td className="py-3 px-3">
                      {status10a === 'POSITIVE' ? (
                        <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-purple-100 text-purple-900 border border-purple-300">
                          POSITIVE
                        </span>
                      ) : status10a === 'NEGATIVE' ? (
                        <span className="px-2 py-0.5 rounded text-[10px] font-medium bg-slate-100 text-slate-700 border border-slate-300">
                          NEGATIVE
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 rounded text-[10px] font-medium bg-purple-50 text-purple-800 border border-purple-200">
                          UNVALIDATED REF
                        </span>
                      )}
                    </td>

                    {/* Delta P */}
                    <td className="py-3 px-3 text-right">
                      <div
                        className={`font-mono font-bold flex items-center justify-end gap-1 ${
                          delta > 0.05
                            ? 'text-emerald-700'
                            : delta < -0.05
                            ? 'text-rose-700'
                            : 'text-slate-600'
                        }`}
                      >
                        {delta > 0.005 ? (
                          <TrendingUp className="w-3.5 h-3.5" />
                        ) : delta < -0.005 ? (
                          <TrendingDown className="w-3.5 h-3.5" />
                        ) : (
                          <Minus className="w-3.5 h-3.5" />
                        )}
                        <span>{delta >= 0 ? `+${deltaPercent}%` : `${deltaPercent}%`}</span>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Classroom Demonstration Explanatory Note */}
      <div className="p-4 rounded-xl bg-white border border-[#e2e8f0] space-y-2 text-xs text-[#5e4b75] leading-relaxed shadow-xs">
        <h5 className="font-bold text-[#1a082e] uppercase text-[11px] tracking-wider">
          Classroom Demonstration & Research Commentary
        </h5>
        <p>
          <strong>Phase 7 (Default Baseline)</strong> was trained with weighted binary cross-entropy on the NIH ChestX-ray14 dataset.
          It provides high baseline specificity on frontal PA views.
        </p>
        <p>
          <strong>Phase 10A (Fine-Tuned Candidate)</strong> incorporates multi-source transfer learning with CheXpert co-training.
          In conditions such as Atelectasis and Cardiomegaly, Phase 10A demonstrates higher sensitivity to subtle pleural, basilar,
          and cardiac enlargement patterns without suppressing specificity.
        </p>
      </div>
    </div>
  );
};
