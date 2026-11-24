import React, { useState, useEffect } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Cpu,
  Eye,
  ShieldAlert,
  Sliders,
  AlertCircle,
  RefreshCw,
} from 'lucide-react';
import {
  EXPECTED_6_DISEASES,
  OrchestratedModelResult,
  XRayOrchestrationResponse,
} from '@/types/xray';
import { xrayApi } from '@/services/api/xrayApi';
import { formatShortModelName } from '../utils/helpers';
import { deriveScreeningState } from '../utils/screeningState';

interface AdvancedModelAnalysisProps {
  result: XRayOrchestrationResponse;
  isPatient: boolean;
  initialExpanded?: boolean;
  sourceFile?: File | null;
  sourcePreviewUrl?: string | null;
}

export const AdvancedModelAnalysis: React.FC<AdvancedModelAnalysisProps> = ({
  result,
  isPatient,
  initialExpanded = false,
  sourceFile,
  sourcePreviewUrl,
}) => {
  const [isExpanded, setIsExpanded] = useState<boolean>(initialExpanded);
  const state = deriveScreeningState(result);

  const defaultCamDisease =
    state.evaluatedFindings[0]?.disease ||
    state.evaluatedDiseases[0] ||
    EXPECTED_6_DISEASES[0];

  const [selectedCamDisease, setSelectedCamDisease] = useState<string>(defaultCamDisease);
  const [customGradCams, setCustomGradCams] = useState<
    Record<string, NonNullable<OrchestratedModelResult['gradcam']>>
  >({});
  const [loadingCam, setLoadingCam] = useState<boolean>(false);
  const [camError, setCamError] = useState<string | null>(null);

  useEffect(() => {
    setIsExpanded(initialExpanded);
  }, [initialExpanded]);

  useEffect(() => {
    setSelectedCamDisease(defaultCamDisease);
    setCustomGradCams({});
    setCamError(null);
  }, [result.request_id, defaultCamDisease]);

  // Strictly hide raw logits, hashes, parameters, and technical tables in Patient Mode
  if (isPatient) {
    return null;
  }

  const allModels = Object.values(result.model_results || {});
  const multilabelModels = allModels.filter(
    (m) =>
      m.model_type === 'MULTILABEL_DISEASE_CLASSIFIER' ||
      (m.model_type === undefined && !m.binary_classification)
  );
  const binaryModels = allModels.filter(
    (m) =>
      m.model_type === 'BINARY_NORMAL_ABNORMAL_CLASSIFIER' ||
      m.model_id.includes('resnet18')
  );

  const handleSelectCamDisease = async (disease: string) => {
    setSelectedCamDisease(disease);
    setCamError(null);

    if (!sourceFile) {
      return;
    }

    const succeededMulti = multilabelModels.filter((m) => m.status === 'SUCCESS');
    const alreadyMatches = succeededMulti.every(
      (m) => (customGradCams[m.model_id]?.disease || m.gradcam?.disease) === disease
    );
    if (alreadyMatches) {
      return;
    }

    setLoadingCam(true);
    try {
      const updates: Record<string, NonNullable<OrchestratedModelResult['gradcam']>> = {};
      await Promise.all(
        succeededMulti.map(async (m) => {
          try {
            const resp = await xrayApi.generateModelGradCam(sourceFile, m.model_id, disease);
            if (resp.gradcam) {
              updates[m.model_id] = resp.gradcam;
            }
          } catch {
            // Keep individual model failure isolated
          }
        })
      );
      setCustomGradCams((prev) => ({ ...prev, ...updates }));
    } catch (err: any) {
      setCamError(err?.message || 'Unable to compute Grad-CAM overlays for selected pathology.');
    } finally {
      setLoadingCam(false);
    }
  };

  const sourceImageSrc = result.source_image_preview_base64 || sourcePreviewUrl || null;

  return (
    <div
      className="bg-white rounded-2xl border border-[#e2e8f0] shadow-[0_4px_20px_-4px_rgba(26,8,46,0.06)] overflow-hidden"
      data-testid="advanced-model-analysis"
    >
      {/* Collapsed Header Trigger */}
      <button
        type="button"
        onClick={() => setIsExpanded((prev) => !prev)}
        aria-expanded={isExpanded}
        data-testid="advanced-analysis-toggle"
        className="w-full p-5 flex items-center justify-between text-left hover:bg-slate-50/70 transition-colors"
      >
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-amber-50 border border-amber-200 flex items-center justify-center text-amber-700 shrink-0">
            <Cpu className="w-4 h-4" />
          </div>
          <div>
            <h4 className="text-sm font-bold text-[#201536]">Advanced Model Analysis</h4>
            <p className="text-xs text-[#74688b]">
              Individual model probabilities, thresholds, consensus voting, calibration provenance & Grad-CAM explainability
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="text-[11px] font-mono text-[#74688b]">
            {isExpanded ? 'Collapse' : `${result.models_succeeded}/${result.models_executed} Models`}
          </span>
          {isExpanded ? (
            <ChevronUp className="w-4 h-4 text-[#74688b]" />
          ) : (
            <ChevronDown className="w-4 h-4 text-[#74688b]" />
          )}
        </div>
      </button>

      {/* Expandable Technical Evidence Content */}
      {isExpanded && (
        <div
          className="p-5 pt-4 border-t border-[#e2e8f0] bg-[#f8fafc]/60 space-y-6 text-xs"
          data-testid="advanced-analysis-content"
        >
          {/* 1. Model-Level Evidence */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h5 className="text-xs font-bold uppercase tracking-wider text-[#201536]">
                1. Model-Level Evidence
              </h5>
              <span className="text-[11px] font-mono text-[#74688b]">
                Total orchestration latency: {result.total_latency_ms.toFixed(1)} ms
              </span>
            </div>

            <div className="overflow-x-auto bg-white rounded-xl border border-[#e2e8f0]">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-[#e2e8f0] bg-slate-50 text-[10px] font-semibold uppercase tracking-wider text-[#74688b]">
                    <th className="py-2.5 px-3">Model / Architecture</th>
                    <th className="py-2.5 px-3">Status</th>
                    <th className="py-2.5 px-3">Eligibility</th>
                    <th className="py-2.5 px-3">Validation Metric</th>
                    <th className="py-2.5 px-3">SHA / Version</th>
                    <th className="py-2.5 px-3">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#e2e8f0]">
                  {allModels.map((m) => (
                    <tr key={m.model_id} className="hover:bg-slate-50/60">
                      <td className="py-2.5 px-3">
                        <div className="font-semibold text-[#201536]">{m.display_name}</div>
                        <div className="text-[10px] font-mono text-[#74688b]">
                          {m.architecture} ({m.model_id})
                        </div>
                        {m.status === 'FAILED' && m.error && (
                          <div className="text-[10px] text-rose-700 mt-1 flex items-center gap-1">
                            <AlertCircle className="w-3 h-3 shrink-0" />
                            <span>Failure: {m.error}</span>
                          </div>
                        )}
                      </td>
                      <td className="py-2.5 px-3 font-mono">
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                            m.status === 'SUCCESS'
                              ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                              : 'bg-rose-50 text-rose-800 border-rose-200'
                          }`}
                        >
                          {m.status}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-[11px] text-[#4c3a63]">
                        {m.is_consensus_eligible !== false &&
                        m.model_type !== 'BINARY_NORMAL_ABNORMAL_CLASSIFIER'
                          ? 'Disease Consensus Eligible'
                          : 'Binary Screener Only'}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-[11px] text-[#201536]">
                        {m.validation_metrics?.macro_auroc
                          ? `Macro AUROC ${m.validation_metrics.macro_auroc}`
                          : m.validation_metrics?.validation_auc
                          ? `ROC AUC ${m.validation_metrics.validation_auc}`
                          : 'Verified Checkpoint'}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-[10px] text-[#74688b]">
                        {m.checkpoint_sha256 ? `${m.checkpoint_sha256.slice(0, 12)}...` : 'N/A'}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-[#201536]">
                        {m.latency_ms.toFixed(1)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Per-Disease Probabilities & Thresholds per Multi-Label Model */}
            {state.evaluatedDiseases.length > 0 && multilabelModels.length > 0 && (
              <div className="overflow-x-auto bg-white rounded-xl border border-[#e2e8f0]">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-[#e2e8f0] bg-slate-50 text-[10px] font-semibold uppercase tracking-wider text-[#74688b]">
                      <th className="py-2.5 px-3">Evaluated Pathology</th>
                      {multilabelModels.map((m) => (
                        <th key={m.model_id} className="py-2.5 px-3">
                          {formatShortModelName(m.display_name, m.model_id)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#e2e8f0]">
                    {state.evaluatedDiseases.map((disease) => (
                      <tr key={disease} className="hover:bg-slate-50/50">
                        <td className="py-2.5 px-3 font-semibold text-[#201536]">{disease}</td>
                        {multilabelModels.map((m) => {
                          if (m.status !== 'SUCCESS' || !m.predictions?.[disease]) {
                            return (
                              <td
                                key={`${disease}-${m.model_id}`}
                                className="py-2.5 px-3 font-mono text-[11px] text-[#74688b]"
                              >
                                Unavailable ({m.status === 'FAILED' ? 'Failed' : 'Not emitted'})
                              </td>
                            );
                          }
                          const pred = m.predictions[disease];
                          const isPos =
                            pred.is_above_threshold !== undefined
                              ? pred.is_above_threshold
                              : pred.probability >= pred.threshold;
                          return (
                            <td key={`${disease}-${m.model_id}`} className="py-2.5 px-3 font-mono text-[11px]">
                              <div className="flex items-center gap-1.5">
                                <span
                                  className={`font-bold ${
                                    isPos ? 'text-amber-700' : 'text-[#201536]'
                                  }`}
                                >
                                  {(pred.probability * 100).toFixed(1)}%
                                </span>
                                <span className="text-[#74688b]">
                                  vs {(pred.threshold * 100).toFixed(1)}%
                                </span>
                                <span
                                  className={`px-1.5 py-0.2 rounded text-[10px] border ${
                                    isPos
                                      ? 'bg-amber-50 text-amber-900 border-amber-300 font-semibold'
                                      : 'bg-slate-50 text-[#74688b] border-[#e2e8f0]'
                                  }`}
                                >
                                  {isPos ? 'Positive' : 'Negative'}
                                </span>
                              </div>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Binary Normal/Abnormal Classifiers Breakdown */}
            {binaryModels.length > 0 && (
              <div className="bg-white rounded-xl border border-[#e2e8f0] p-3.5 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#201536]">
                    Binary Normal/Abnormal Screening Classifiers
                  </span>
                  <span className="text-[11px] text-[#74688b]">
                    Excluded from individual disease denominators
                  </span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  {binaryModels.map((m) => (
                    <div
                      key={m.model_id}
                      className="p-2.5 rounded-lg border border-[#e2e8f0] bg-slate-50/60 flex items-center justify-between"
                    >
                      <div>
                        <div className="font-semibold text-[#201536] text-xs">{m.display_name}</div>
                        <div className="text-[10px] font-mono text-[#74688b]">
                          {m.status === 'SUCCESS'
                            ? `Score ${(Number(m.binary_probability ?? 0) * 100).toFixed(1)}% vs Threshold ${((m.thresholds?.Abnormal ?? 0) * 100).toFixed(1)}%`
                            : m.error || 'Execution failed'}
                        </div>
                      </div>
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                          m.status !== 'SUCCESS'
                            ? 'bg-rose-50 text-rose-800 border-rose-200'
                            : m.binary_classification?.toLowerCase() === 'abnormal'
                            ? 'bg-amber-50 text-amber-900 border-amber-300'
                            : 'bg-emerald-50 text-emerald-800 border-emerald-200'
                        }`}
                      >
                        {m.status === 'SUCCESS' ? m.binary_classification : 'FAILED'}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>

          {/* 2. Consensus Evidence */}
          {state.evaluatedDiseases.length > 0 && (
            <section className="space-y-2.5">
              <div>
                <h5 className="text-xs font-bold uppercase tracking-wider text-[#201536]">
                  2. Consensus Evidence
                </h5>
                <p className="text-[11px] text-[#74688b]">
                  Agreement reflects independent model votes over successful eligible classifiers for each pathology—never a clinical disease probability.
                </p>
              </div>
              <div className="overflow-x-auto bg-white rounded-xl border border-[#e2e8f0]">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-[#e2e8f0] bg-slate-50 text-[10px] font-semibold uppercase tracking-wider text-[#74688b]">
                      <th className="py-2.5 px-3">Pathology</th>
                      <th className="py-2.5 px-3">Positive Votes</th>
                      <th className="py-2.5 px-3">Negative Votes</th>
                      <th className="py-2.5 px-3">Eligible Models</th>
                      <th className="py-2.5 px-3">Agreement Ratio</th>
                      <th className="py-2.5 px-3">Consensus Tier</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#e2e8f0]">
                    {state.evaluatedDiseases.map((disease) => {
                      const item = result.consensus_matrix?.[disease];
                      if (!item) return null;
                      const negVotes = Math.max(
                        item.eligible_models_count - item.positive_models_count,
                        0
                      );
                      return (
                        <tr key={disease} className="hover:bg-slate-50/50">
                          <td className="py-2 px-3 font-semibold text-[#201536]">{disease}</td>
                          <td className="py-2 px-3 font-mono text-[#201536]">
                            {item.positive_models_count}
                          </td>
                          <td className="py-2 px-3 font-mono text-[#74688b]">{negVotes}</td>
                          <td className="py-2 px-3 font-mono text-[#201536]">
                            {item.eligible_models_count}
                          </td>
                          <td className="py-2 px-3 font-mono text-[#201536]">
                            {item.positive_models_count} of {item.eligible_models_count} (
                            {(item.agreement_score * 100).toFixed(1)}%)
                          </td>
                          <td className="py-2 px-3">
                            <span
                              className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                                item.positive_models_count > 0
                                  ? 'bg-amber-50 text-amber-900 border-amber-300'
                                  : 'bg-slate-50 text-[#74688b] border-[#e2e8f0]'
                              }`}
                            >
                              {item.consensus_status}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* 3. Calibration, Threshold Provenance & Model Limitations */}
          <section className="space-y-2.5">
            <div className="flex items-center gap-1.5">
              <Sliders className="w-3.5 h-3.5 text-amber-600" />
              <h5 className="text-xs font-bold uppercase tracking-wider text-[#201536]">
                3. Calibration, Threshold Provenance & Limitations
              </h5>
            </div>

            <div className="bg-white rounded-xl border border-[#e2e8f0] p-4 space-y-3">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {allModels.map((m) => (
                  <div
                    key={`cal-${m.model_id}`}
                    className="p-3 rounded-lg border border-[#e2e8f0] bg-slate-50/50 space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-[#201536]">{m.display_name}</span>
                      <span
                        className={`text-[10px] px-2 py-0.5 rounded border font-mono ${
                          m.is_source_validated
                            ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                            : 'bg-amber-50 text-amber-900 border-amber-200'
                        }`}
                      >
                        {m.validation_status || 'UNSPECIFIED'}
                      </span>
                    </div>
                    <div className="text-[11px] text-[#4c3a63]">
                      <strong>Calibration:</strong>{' '}
                      {m.calibration_status || 'Standard uncalibrated model output'}
                    </div>
                    <div className="text-[11px] text-[#4c3a63]">
                      <strong>Threshold profile:</strong>{' '}
                      <code className="font-mono text-[#201536]">
                        {m.threshold_profile_id || 'default'}
                      </code>{' '}
                      ({m.dataset_validation_context || 'Context not declared'})
                    </div>
                    {m.model_limitations && (
                      <div className="text-[11px] text-[#74688b]">
                        <strong>Limitations:</strong> {m.model_limitations}
                      </div>
                    )}
                  </div>
                ))}
              </div>

              {result.excluded_capabilities && result.excluded_capabilities.length > 0 && (
                <div className="p-3 rounded-lg bg-slate-50 border border-[#e2e8f0] text-[11px] text-[#4c3a63] flex items-start gap-2">
                  <ShieldAlert className="w-4 h-4 text-[#74688b] shrink-0 mt-0.5" />
                  <div>
                    <strong className="text-[#201536]">Excluded Categories Governance:</strong>{' '}
                    {result.excluded_capabilities.length} labels from the 14-disease NIH reference taxonomy (
                    {result.excluded_capabilities.map((c) => c.disease).join(', ')}) have zero verified heads in
                    loaded production models and are excluded from screening results.
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* 4. Explainability: Model-Specific Grad-CAM */}
          <section className="space-y-3" data-testid="gradcam-explainability-section">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <Eye className="w-3.5 h-3.5 text-amber-600" />
                <h5 className="text-xs font-bold uppercase tracking-wider text-[#201536]">
                  4. Explainability (Model-Specific Grad-CAM)
                </h5>
              </div>

              {state.evaluatedDiseases.length > 0 && (
                <div className="flex items-center gap-2">
                  <label
                    htmlFor="gradcam-disease-select"
                    className="text-[11px] font-medium text-[#74688b]"
                  >
                    Target Pathology:
                  </label>
                  <select
                    id="gradcam-disease-select"
                    value={selectedCamDisease}
                    onChange={(e) => handleSelectCamDisease(e.target.value)}
                    disabled={loadingCam || !sourceFile}
                    className="text-xs font-mono bg-white border border-[#cbd5e1] rounded-lg px-2.5 py-1 text-[#201536] focus:outline-none focus:ring-1 focus:ring-amber-500"
                  >
                    {state.evaluatedDiseases.map((d) => (
                      <option key={d} value={d}>
                        {d}
                      </option>
                    ))}
                  </select>
                  {loadingCam && <RefreshCw className="w-3.5 h-3.5 animate-spin text-amber-600" />}
                </div>
              )}
            </div>

            {camError && (
              <div className="p-2.5 rounded-lg bg-rose-50 border border-rose-200 text-rose-800 text-[11px]">
                {camError}
              </div>
            )}

            <div className="bg-white rounded-xl border border-[#e2e8f0] p-4 space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {/* Source Image Card */}
                <div className="rounded-lg border border-[#e2e8f0] bg-slate-50/60 p-2.5 space-y-2 flex flex-col">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-bold text-[#201536]">Source Radiograph</span>
                    <span className="font-mono text-[10px] text-[#74688b]">Input</span>
                  </div>
                  <div className="bg-[#120720] rounded-lg h-40 flex items-center justify-center overflow-hidden">
                    {sourceImageSrc ? (
                      <img
                        src={sourceImageSrc}
                        alt="Analyzed source chest X-ray"
                        className="max-h-full max-w-full object-contain"
                      />
                    ) : (
                      <span className="text-[11px] text-slate-400">Preview unavailable</span>
                    )}
                  </div>
                  <p className="text-[10px] text-[#74688b]">
                    Reference input radiograph without overlay.
                  </p>
                </div>

                {/* Individual Model-Specific Heatmaps (Strict Isolation) */}
                {multilabelModels.map((m) => {
                  const camObj = customGradCams[m.model_id] || m.gradcam;
                  const camMatchesDisease = !camObj || camObj.disease === selectedCamDisease || !customGradCams[m.model_id];
                  return (
                    <div
                      key={`cam-${m.model_id}`}
                      className="rounded-lg border border-[#e2e8f0] bg-slate-50/60 p-2.5 space-y-2 flex flex-col"
                      data-testid={`gradcam-card-${m.model_id}`}
                    >
                      <div className="flex items-center justify-between gap-1 text-[11px]">
                        <span className="font-bold text-[#201536] truncate">
                          {formatShortModelName(m.display_name, m.model_id)}
                        </span>
                        <span className="font-mono text-[10px] text-amber-800 shrink-0">
                          {camObj?.disease || selectedCamDisease}
                        </span>
                      </div>

                      <div className="bg-[#120720] rounded-lg h-40 flex items-center justify-center overflow-hidden">
                        {camObj?.overlay_base64 && camMatchesDisease ? (
                          <img
                            src={camObj.overlay_base64}
                            alt={`Grad-CAM heatmap generated specifically by ${m.display_name} for ${camObj.disease}`}
                            className="max-h-full max-w-full object-contain"
                          />
                        ) : (
                          <span className="text-[11px] text-slate-400 text-center px-3">
                            {m.status === 'FAILED'
                              ? 'Model failed'
                              : 'Heatmap unavailable for this restored entry'}
                          </span>
                        )}
                      </div>

                      <div className="text-[10px] font-mono text-[#74688b] space-y-0.5">
                        <div className="truncate">Model: {m.model_id}</div>
                        <div>Layer: {camObj?.target_layer || 'Model feature map'}</div>
                      </div>
                    </div>
                  );
                })}
              </div>

              <p className="text-[11px] text-[#74688b] leading-relaxed pt-1 border-t border-[#e2e8f0]">
                <strong className="text-[#201536]">Explainability Limitation:</strong> Each heatmap is computed
                exclusively from its corresponding neural network weights and is never shared across architectures.
                Grad-CAM depicts relative spatial salience for model interpretability only and is not a clinically
                validated lesion segmentation or anatomical localization.
              </p>
            </div>
          </section>

          {/* 5. Hybrid Evidence Comparison & Traceable Provenance */}
          {result.hybrid_evidence && (
            <section className="space-y-2.5" data-testid="hybrid-evidence-audit-section">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h5 className="text-xs font-bold uppercase tracking-wider text-[#201536]">
                  5. Hybrid Evidence & Provenance Audit
                </h5>
                <span className="text-[11px] font-mono text-[#74688b]">
                  {result.hybrid_evidence.execution_status} · {result.hybrid_evidence.comparison_status} · Policy{' '}
                  {result.hybrid_evidence.policy_version}
                </span>
              </div>

              <div className="bg-white rounded-xl border border-[#e2e8f0] p-4 space-y-3">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5 text-[11px]">
                  <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0]">
                    <div className="text-[#74688b]">Examination ID</div>
                    <div className="font-mono text-[#201536] mt-0.5 truncate">
                      {result.hybrid_evidence.examination_id}
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0]">
                    <div className="text-[#74688b]">Secondary Clinical Provider</div>
                    <div className="font-semibold text-[#201536] mt-0.5">
                      {result.hybrid_evidence.provider_status?.provider_id} (
                      {result.hybrid_evidence.provider_status?.status})
                    </div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-slate-50 border border-[#e2e8f0]">
                    <div className="text-[#74688b]">Image SHA-256 & Clinical Status</div>
                    <div className="font-mono text-[#201536] mt-0.5 truncate">
                      {result.image_provenance?.original_image_hash
                        ? `${String(result.image_provenance.original_image_hash).slice(0, 16)}…`
                        : 'recorded'}{' '}
                      · {result.hybrid_evidence.clinical_status}
                    </div>
                  </div>
                </div>

                <div className="overflow-x-auto rounded-lg border border-[#e2e8f0]">
                  <table className="w-full text-left border-collapse text-[11px]">
                    <thead>
                      <tr className="border-b border-[#e2e8f0] bg-slate-50 text-[10px] font-semibold uppercase tracking-wider text-[#74688b]">
                        <th className="py-2 px-2.5">Finding</th>
                        <th className="py-2 px-2.5">ML Evidence</th>
                        <th className="py-2 px-2.5">Secondary AI</th>
                        <th className="py-2 px-2.5">Comparison Outcome</th>
                        <th className="py-2 px-2.5">Review</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#e2e8f0]">
                      {Object.values(result.hybrid_evidence.comparisons || {}).map((item) => (
                        <tr key={`hyb-${item.finding}`} className="hover:bg-slate-50/50">
                          <td className="py-2 px-2.5 font-semibold text-[#201536]">{item.display_name}</td>
                          <td className="py-2 px-2.5 font-mono text-[#201536] whitespace-nowrap">
                            {item.ml_evidence.status} ({item.ml_evidence.positive_models.length}/
                            {item.ml_evidence.eligible_models.length})
                          </td>
                          <td className="py-2 px-2.5 font-mono text-[#74688b] whitespace-nowrap">
                            {item.secondary_ai_evidence.status}
                          </td>
                          <td className="py-2 px-2.5">
                            <span className="inline-block px-2 py-0.5 rounded-full text-[10px] font-mono border border-[#e2e8f0] bg-slate-50 text-[#201536] break-all">
                              {item.comparison}
                            </span>
                          </td>
                          <td className="py-2 px-2.5 font-mono text-[10px] text-[#74688b] whitespace-nowrap">
                            {item.clinical_status} / {item.review_status}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <p className="text-[11px] text-[#74688b]">
                  Binary Normal/Abnormal ResNet-18 models are audited independently and excluded from individual
                  pathology voting denominators. AI agreement or secondary flags never constitute a confirmed medical diagnosis.
                </p>
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
};
