import React, { useEffect, useState } from 'react';
import { flushSync } from 'react-dom';
import { X, Printer } from 'lucide-react';
import { XRayOrchestrationResponse } from '@/types/xray';
import { resolveDiseaseExplanation } from '@/data/diseaseCatalog';
import { deriveScreeningState } from '../utils/screeningState';
import { formatShortModelName } from '../utils/helpers';
import { Button } from '@/components/common/Button';

interface PrintableScreeningReportProps {
  result: XRayOrchestrationResponse;
  fileName: string;
  isPatient: boolean;
  isPreviewOpen?: boolean;
  forcePrintMount?: boolean;
  onClosePreview?: () => void;
  onPrint?: () => void;
}

export const ReportDocumentBody: React.FC<{
  result: XRayOrchestrationResponse;
  fileName: string;
  isPatient: boolean;
}> = ({ result, fileName, isPatient }) => {
  const state = deriveScreeningState(result);
  const findings = state.evaluatedFindings;
  const allModels = Object.values(result.model_results || {});
  const multilabelModels = allModels.filter(
    (m) =>
      m.model_type === 'MULTILABEL_DISEASE_CLASSIFIER' ||
      (m.model_type === undefined && !m.binary_classification)
  );
  const generatedAt = new Date().toISOString().replace('T', ' ').slice(0, 19) + ' UTC';

  return (
    <div
      className="bg-white text-[#201536] space-y-6 text-sm leading-relaxed"
      data-testid="printable-report-body"
    >
      {/* Report Header & 1. Examination Information */}
      <header className="border-b-2 border-[#201536] pb-4 flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <div className="text-[11px] font-mono uppercase tracking-wider text-amber-800 font-bold">
            LungVision AI · Thoracic Screening Report
          </div>
          <h1 className="text-xl font-bold text-[#201536] mt-0.5">
            Chest X-ray AI Screening Summary
          </h1>
        </div>
        <div className="text-xs font-mono text-[#74688b] sm:text-right space-y-0.5">
          <div>Study ID: {result.request_id}</div>
          <div>Generated: {generatedAt}</div>
        </div>
      </header>

      <section className="space-y-2">
        <h2 className="text-xs font-bold uppercase tracking-wider text-[#74688b]">
          1. Examination Information
        </h2>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 p-3 rounded-lg border border-[#e2e8f0] bg-slate-50/60 text-xs">
          <div>
            <span className="text-[#74688b] block">Source File</span>
            <strong className="font-mono text-[#201536] break-all">{fileName}</strong>
          </div>
          <div>
            <span className="text-[#74688b] block">Modality</span>
            <strong className="text-[#201536]">2D Frontal Chest X-ray</strong>
          </div>
          <div>
            <span className="text-[#74688b] block">Report Mode</span>
            <strong className="text-[#201536]">
              {isPatient ? 'Patient Screening Report' : 'Clinician / Technical Report'}
            </strong>
          </div>
          <div>
            <span className="text-[#74688b] block">Evaluated Panel</span>
            <strong className="text-[#201536]">
              {state.evaluatedDiseases.length} Supported Pathologies
            </strong>
          </div>
        </div>
      </section>

      {/* 2. Overall Screening Result */}
      <section className="space-y-2">
        <h2 className="text-xs font-bold uppercase tracking-wider text-[#74688b]">
          2. Overall Screening Result
        </h2>
        <div className="p-4 rounded-xl border border-[#cbd5e1] bg-slate-50 space-y-1.5">
          <div className="text-lg font-bold text-[#201536]">{state.screeningHeadline}</div>
          <p className="text-xs text-[#4c3a63]">{state.screeningSupportingText}</p>
          {state.decisionBasis && (
            <p className="text-[11px] font-mono text-[#74688b] pt-1">
              Basis: {state.decisionBasis}
            </p>
          )}
        </div>
      </section>

      {/* 3. Detected Screening Findings */}
      <section className="space-y-2">
        <h2 className="text-xs font-bold uppercase tracking-wider text-[#74688b]">
          3. Detected Screening Findings
        </h2>
        {findings.length > 0 ? (
          <div className="space-y-2">
            {findings.map((finding) => {
              const expl = resolveDiseaseExplanation(
                finding.disease,
                result.explanation_catalog
              );
              return (
                <div
                  key={`rep-${finding.disease}`}
                  className="p-3 rounded-lg border border-[#e2e8f0] space-y-1"
                >
                  <div className="flex items-center justify-between">
                    <strong className="text-sm text-[#201536]">
                      {finding.disease} — {finding.status_label}
                    </strong>
                    <span className="text-xs font-mono text-[#74688b]">
                      {finding.agreement_text}
                    </span>
                  </div>
                  <p className="text-xs text-[#4c3a63]">{expl.short_explanation}</p>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="p-3 rounded-lg border border-[#e2e8f0] text-xs text-[#201536]">
            <strong>
              {state.screeningStatus === 'inconclusive'
                ? 'Evaluated disease findings could not be reliably determined.'
                : state.findingsNotice || 'No high-confidence supported disease finding detected'}
            </strong>
          </div>
        )}
      </section>

      {/* 4. Concise Explanations (Strictly only for genuine positive findings) */}
      <section className="space-y-2">
        <h2 className="text-xs font-bold uppercase tracking-wider text-[#74688b]">
          4. Concise Explanations
        </h2>
        {findings.length > 0 ? (
          <div className="space-y-3">
            {findings.map((finding) => {
              const expl = resolveDiseaseExplanation(
                finding.disease,
                result.explanation_catalog
              );
              return (
                <div
                  key={`rep-expl-${finding.disease}`}
                  className="p-3 rounded-lg border border-[#e2e8f0] bg-slate-50/40 space-y-1.5 text-xs"
                >
                  <div className="font-bold text-[#201536]">{finding.disease}</div>
                  <div>
                    <strong>What it means:</strong> {expl.what_it_means}
                  </div>
                  <div>
                    <strong>Why it matters:</strong> {expl.why_it_matters}
                  </div>
                  <div>
                    <strong>AI screening interpretation:</strong> {expl.ai_screening_interpretation}
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <p className="text-xs text-[#4c3a63]">
            {state.screeningStatus === 'inconclusive'
              ? 'No disease-specific explanation displayed because screening outputs were incomplete.'
              : state.binaryAbnormalWithoutDiseaseMatch
              ? 'Binary screening models detected a general abnormal signal, but no specific supported pathology crossed its threshold. Clinical correlation is required rather than attributing a specific unsupported diagnosis.'
              : 'No positive supported pathology crossed threshold; no condition-specific explanation applies to this examination.'}
          </p>
        )}
      </section>

      {/* 5. Important Limitations */}
      <section className="space-y-1.5">
        <h2 className="text-xs font-bold uppercase tracking-wider text-[#74688b]">
          5. Important Limitations
        </h2>
        <div className="p-3 rounded-lg border border-[#e2e8f0] text-xs text-[#4c3a63] space-y-1">
          <p>{result.disclaimer}</p>
          <p>
            Supported disease classification covers only:{' '}
            {state.evaluatedDiseases.length > 0
              ? state.evaluatedDiseases.join(', ')
              : 'supported panel conditions when available'}
            . Unsupported thoracic categories are excluded rather than marked negative.
          </p>
        </div>
      </section>

      {/* 6. Professional Review Guidance */}
      <section className="space-y-1.5">
        <h2 className="text-xs font-bold uppercase tracking-wider text-[#74688b]">
          6. Professional Review Guidance
        </h2>
        <p className="text-xs text-[#201536] p-3 rounded-lg border border-[#e2e8f0]">
          These automated screening outputs must be correlated with the original full-resolution
          radiograph, patient symptoms, physical examination, and medical history by a qualified
          physician or board-certified radiologist.
        </p>
      </section>

      {/* Technical Appendix (Doctor / Researcher Mode Only) */}
      {!isPatient && (
        <section
          className="pt-4 border-t-2 border-[#e2e8f0] space-y-4 break-before-page"
          data-testid="printable-technical-appendix"
        >
          <h2 className="text-sm font-bold text-[#201536]">
            Technical Appendix (Clinician & Research Provenance)
          </h2>

          {/* Model Provenance & Execution Table */}
          <div className="overflow-x-auto border border-[#e2e8f0] rounded-lg">
            <table className="w-full text-left border-collapse text-[11px]">
              <thead>
                <tr className="bg-slate-50 border-b border-[#e2e8f0] text-[#74688b]">
                  <th className="py-2 px-2.5">Model ID</th>
                  <th className="py-2 px-2.5">Status</th>
                  <th className="py-2 px-2.5">Calibration / Threshold Provenance</th>
                  <th className="py-2 px-2.5">SHA-256 Prefix</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#e2e8f0] font-mono">
                {allModels.map((m) => (
                  <tr key={`app-${m.model_id}`}>
                    <td className="py-1.5 px-2.5 text-[#201536]">
                      {m.display_name} ({m.architecture})
                    </td>
                    <td className="py-1.5 px-2.5">{m.status}</td>
                    <td className="py-1.5 px-2.5 font-sans">
                      {m.calibration_status || 'Uncalibrated'} · Profile:{' '}
                      {m.threshold_profile_id || 'default'} ({m.validation_status || 'N/A'})
                    </td>
                    <td className="py-1.5 px-2.5">
                      {m.checkpoint_sha256 ? m.checkpoint_sha256.slice(0, 16) : 'N/A'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Individual Outputs, Thresholds & Consensus Agreement */}
          {state.evaluatedDiseases.length > 0 && (
            <div className="overflow-x-auto border border-[#e2e8f0] rounded-lg">
              <table className="w-full text-left border-collapse text-[11px]">
                <thead>
                  <tr className="bg-slate-50 border-b border-[#e2e8f0] text-[#74688b]">
                    <th className="py-2 px-2.5">Evaluated Disease</th>
                    <th className="py-2 px-2.5">Agreement</th>
                    <th className="py-2 px-2.5">Model Outputs (Prob vs Threshold)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#e2e8f0]">
                  {state.evaluatedDiseases.map((d) => {
                    const item = result.consensus_matrix?.[d];
                    if (!item) return null;
                    return (
                      <tr key={`app-cons-${d}`}>
                        <td className="py-1.5 px-2.5 font-semibold text-[#201536]">{d}</td>
                        <td className="py-1.5 px-2.5 font-mono">
                          {item.positive_models_count} of {item.eligible_models_count} eligible
                        </td>
                        <td className="py-1.5 px-2.5 font-mono">
                          {Object.entries(item.contributing_models || {})
                            .map(
                              ([mId, c]) =>
                                `${c.short_name || formatShortModelName(c.model_name, mId)}: ${(
                                  c.probability * 100
                                ).toFixed(1)}% vs ${(c.threshold * 100).toFixed(1)}% (${
                                  c.is_positive ? 'POS' : 'NEG'
                                })`
                            )
                            .join(' | ')}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Grad-CAM Provenance References */}
          <div className="space-y-2 text-[11px]">
            <div className="font-bold text-[#201536]">Grad-CAM Explainability References</div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              {multilabelModels.map((m) => (
                <div
                  key={`app-cam-${m.model_id}`}
                  className="p-2 rounded border border-[#e2e8f0] space-y-1"
                >
                  <div className="font-semibold text-[#201536]">
                    {formatShortModelName(m.display_name, m.model_id)}
                  </div>
                  {m.gradcam ? (
                    <>
                      <div className="font-mono text-[10px] text-[#74688b]">
                        Target: {m.gradcam.disease} · Layer: {m.gradcam.target_layer || 'feature_map'}
                      </div>
                      {m.gradcam.overlay_base64 && (
                        <img
                          src={m.gradcam.overlay_base64}
                          alt={`Report Grad-CAM for ${m.display_name}`}
                          className="h-24 w-full object-contain bg-slate-900 rounded"
                        />
                      )}
                    </>
                  ) : (
                    <div className="text-[#74688b]">Not generated in this record.</div>
                  )}
                </div>
              ))}
            </div>
            <p className="text-[#74688b]">
              Note: Grad-CAM references indicate per-model spatial salience only and are not clinically validated segmentation.
            </p>
          </div>
        </section>
      )}
    </div>
  );
};

export function triggerPrintWithMount(setPrintActive: (active: boolean) => void) {
  flushSync(() => {
    setPrintActive(true);
  });
  window.print();
}

export const PrintableScreeningReport: React.FC<PrintableScreeningReportProps> = ({
  result,
  fileName,
  isPatient,
  isPreviewOpen = false,
  forcePrintMount = false,
  onClosePreview,
  onPrint,
}) => {
  const [browserPrinting, setBrowserPrinting] = useState(false);

  useEffect(() => {
    const handleBeforePrint = () => setBrowserPrinting(true);
    const handleAfterPrint = () => setBrowserPrinting(false);
    window.addEventListener('beforeprint', handleBeforePrint);
    window.addEventListener('afterprint', handleAfterPrint);
    return () => {
      window.removeEventListener('beforeprint', handleBeforePrint);
      window.removeEventListener('afterprint', handleAfterPrint);
    };
  }, []);

  const showPrintDom = forcePrintMount || browserPrinting;

  return (
    <>
      {/* Mount cleanly during print/beforeprint so screen queries never duplicate hidden report nodes */}
      {showPrintDom && (
        <div className="hidden print:block p-2" data-testid="print-media-report">
          <ReportDocumentBody result={result} fileName={fileName} isPatient={isPatient} />
        </div>
      )}

      {/* Interactive Report Preview Modal */}
      {isPreviewOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[#1a082e]/50 backdrop-blur-xs print:hidden"
          data-testid="report-preview-modal"
        >
          <div className="bg-white w-full max-w-4xl max-h-[90vh] rounded-2xl border border-[#e2e8f0] shadow-2xl overflow-hidden flex flex-col">
            <div className="p-4 border-b border-[#e2e8f0] bg-slate-50 flex items-center justify-between">
              <span className="text-sm font-bold text-[#201536]">
                Printable Screening Report Preview
              </span>
              <div className="flex items-center gap-2">
                {onPrint && (
                  <Button variant="primary" size="sm" onClick={onPrint}>
                    <Printer className="w-3.5 h-3.5" />
                    <span>Print / Save as PDF</span>
                  </Button>
                )}
                {onClosePreview && (
                  <button
                    type="button"
                    onClick={onClosePreview}
                    className="p-1.5 rounded-lg text-[#74688b] hover:text-[#201536] hover:bg-slate-200/60"
                    aria-label="Close Report Preview"
                  >
                    <X className="w-4 h-4" />
                  </button>
                )}
              </div>
            </div>
            <div className="p-6 overflow-y-auto">
              <ReportDocumentBody result={result} fileName={fileName} isPatient={isPatient} />
            </div>
          </div>
        </div>
      )}
    </>
  );
};
