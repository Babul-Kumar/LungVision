import React, { useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  HelpCircle,
  Info,
  ShieldAlert,
  Stethoscope,
} from 'lucide-react';
import { EvaluatedFindingItem, XRayOrchestrationResponse } from '@/types/xray';
import { resolveDiseaseExplanation } from '@/data/diseaseCatalog';
import { deriveScreeningState } from '../utils/screeningState';

interface DetectedFindingsSectionProps {
  result: XRayOrchestrationResponse;
  isPatient: boolean;
  onOpenExplain?: (disease: string) => void;
  onOpenGlossary?: () => void;
}

export const DetectedFindingsSection: React.FC<DetectedFindingsSectionProps> = ({
  result,
  isPatient,
  onOpenExplain,
  onOpenGlossary,
}) => {
  const [detailsExpanded, setDetailsExpanded] = useState<boolean>(false);
  const [expandedCards, setExpandedCards] = useState<Record<string, boolean>>({});

  const state = deriveScreeningState(result);
  const findings: EvaluatedFindingItem[] = state.evaluatedFindings;
  const hybrid = result.hybrid_evidence ?? null;
  const hybridComparisons = hybrid?.comparisons ?? {};

  // Highlight secondary-AI disagreements / independent findings that ML scored negative or incomplete
  const secondaryOnlyAlerts = Object.values(hybridComparisons).filter(
    (item) =>
      item.comparison === 'DISAGREEMENT_AI_POSITIVE' ||
      item.comparison === 'ML_EVIDENCE_INCOMPLETE'
  );
  const externalObservations = hybrid?.external_observations ?? [];

  const getHybridBadgeInfo = (disease: string) => {
    const key = disease.toLowerCase();
    const comp = hybridComparisons[key];
    if (!comp) return null;
    switch (comp.comparison) {
      case 'AGREEMENT':
        return {
          label: 'Agreement',
          cls: 'bg-emerald-50 text-emerald-900 border-emerald-300',
          desc: 'Both AI systems support this screening finding.',
          item: comp,
        };
      case 'DISAGREEMENT_ML_POSITIVE':
        return {
          label: 'Disagreement',
          cls: 'bg-amber-50 text-amber-900 border-amber-300',
          desc: 'The ML pipeline identifies a positive screening signal, while the secondary AI system does not support it. The original ML finding is preserved for review.',
          item: comp,
        };
      case 'ML_POSITIVE_AI_UNCERTAIN':
        return {
          label: 'AI Uncertain',
          cls: 'bg-slate-100 text-slate-800 border-slate-300',
          desc: 'ML models flagged this pattern while the secondary AI reported uncertainty. Original ML finding is preserved.',
          item: comp,
        };
      case 'SECONDARY_AI_UNAVAILABLE_FOR_FINDING':
        return {
          label: 'ML Evidence Only',
          cls: 'bg-slate-50 text-slate-700 border-slate-200',
          desc:
            comp.secondary_ai_evidence.provider_type === 'DISABLED'
              ? 'ML screening active; secondary clinical AI is disabled pending provider approval.'
              : 'Secondary clinical AI unavailable or incomplete for this finding; ML result preserved.',
          item: comp,
        };
      default:
        return {
          label: comp.comparison.replace(/_/g, ' '),
          cls: 'bg-slate-50 text-slate-700 border-slate-200',
          desc: comp.interpretation_summary,
          item: comp,
        };
    }
  };

  const toggleCard = (disease: string) => {
    setExpandedCards((prev) => ({
      ...prev,
      [disease]: !prev[disease],
    }));
  };

  return (
    <div
      className="bg-white rounded-2xl border border-[#e2e8f0] p-5 sm:p-6 shadow-[0_4px_20px_-4px_rgba(26,8,46,0.06)] space-y-4"
      data-testid="detected-findings-section"
    >
      {/* Section Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-[#e2e8f0]">
        <div>
          <h4 className="text-base font-bold text-[#201536]">
            Detected Screening Findings
          </h4>
          <p className="text-xs text-[#74688b] mt-0.5">
            {findings.length > 0
              ? `Conditions from the supported panel that crossed configured operating thresholds (${findings.length} flagged).`
              : state.screeningStatus === 'inconclusive'
              ? 'Screening outputs did not meet minimum completion criteria.'
              : `Assessed across ${state.evaluatedDiseases.length} supported screening categories.`}
          </p>
        </div>
        {findings.length > 0 && (
          <span className="text-xs font-medium text-amber-800 bg-amber-50 border border-amber-200 px-2.5 py-1 rounded-full self-start sm:self-center">
            {findings.length} {findings.length === 1 ? 'Finding Flagged' : 'Findings Flagged'}
          </span>
        )}
      </div>

      {/* Positive Findings List (Only supported evaluated findings above threshold) */}
      {findings.length > 0 ? (
        <div className="space-y-3" data-testid="positive-findings-list">
          {findings.map((finding) => {
            const expl = resolveDiseaseExplanation(finding.disease, result.explanation_catalog);
            const isCardOpen = Boolean(expandedCards[finding.disease]);

            return (
              <div
                key={finding.disease}
                className="rounded-xl border border-[#e2e8f0] bg-white hover:border-amber-300/80 transition-colors p-4 space-y-2.5"
                data-testid={`finding-card-${finding.disease}`}
              >
                <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-2">
                  <div className="space-y-1 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-base font-bold text-[#201536]">
                        {finding.disease}
                      </span>
                      <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-amber-50 text-amber-900 border border-amber-300">
                        {finding.status_label || 'AI Finding'}
                      </span>
                      {isPatient && expl.patient_friendly_name && (
                        <span className="text-xs text-[#74688b]">
                          ({expl.patient_friendly_name})
                        </span>
                      )}
                      {(() => {
                        const hb = getHybridBadgeInfo(finding.disease);
                        if (!hb) return null;
                        return (
                          <span
                            data-testid={`hybrid-badge-${finding.disease}`}
                            className={`text-[11px] font-semibold px-2 py-0.5 rounded-full border ${hb.cls}`}
                          >
                            {finding.disease} — {hb.label}
                          </span>
                        );
                      })()}
                    </div>

                    {/* Concise one-sentence explanation */}
                    <p className="text-sm text-[#4c3a63] leading-relaxed">
                      {expl.short_explanation}
                    </p>

                    {(() => {
                      const hb = getHybridBadgeInfo(finding.disease);
                      if (!hb) return null;
                      return (
                        <p className="text-xs text-[#4c3a63] bg-slate-50 border border-[#e2e8f0] rounded-lg px-2.5 py-1.5">
                          <span className="font-semibold text-[#201536]">Hybrid verification:</span>{' '}
                          {hb.desc}{' '}
                          <span className="text-[#74688b]">
                            (Not a confirmed diagnosis; pending clinical review.)
                          </span>
                        </p>
                      );
                    })()}

                    {/* Agreement Summary with authentic denominator */}
                    <p className="text-xs font-medium text-[#74688b] pt-0.5">
                      Model agreement:{' '}
                      <span className="text-[#201536] font-semibold">
                        {finding.agreement_text}
                      </span>
                    </p>
                  </div>

                  {/* Independent Card Explanation Toggle */}
                  <button
                    type="button"
                    onClick={() => toggleCard(finding.disease)}
                    aria-expanded={isCardOpen}
                    className="print:hidden self-start flex items-center gap-1 text-xs font-medium text-[#74688b] hover:text-[#201536] px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] hover:bg-slate-50 transition-colors shrink-0"
                  >
                    <span>{isCardOpen ? 'Hide explanation' : 'Explanation'}</span>
                    {isCardOpen ? (
                      <ChevronUp className="w-3.5 h-3.5" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5" />
                    )}
                  </button>
                </div>

                {/* Independently Expanded Explanation for this Finding */}
                {isCardOpen && (
                  <div
                    className="pt-3 mt-2 border-t border-[#e2e8f0] space-y-3 text-xs bg-slate-50/60 -mx-1 px-3 py-3 rounded-lg animate-panel-enter"
                    data-testid={`finding-card-explanation-${finding.disease}`}
                  >
                    {expl.terminology && (
                      <div className="text-[11px] text-[#74688b]">
                        <span className="font-semibold text-[#201536]">Clinical terminology:</span>{' '}
                        {expl.terminology}
                      </div>
                    )}
                    <div>
                      <h5 className="font-bold text-[#201536]">What it means</h5>
                      <p className="text-[#4c3a63] leading-relaxed mt-0.5">{expl.what_it_means}</p>
                    </div>
                    <div>
                      <h5 className="font-bold text-[#201536]">Why it matters</h5>
                      <p className="text-[#4c3a63] leading-relaxed mt-0.5">{expl.why_it_matters}</p>
                    </div>
                    <div>
                      <h5 className="font-bold text-[#201536]">AI screening interpretation</h5>
                      <p className="text-[#4c3a63] leading-relaxed mt-0.5">
                        {expl.ai_screening_interpretation}
                      </p>
                    </div>
                    <div className="pt-1 text-[11px] text-[#74688b] border-t border-[#e2e8f0]">
                      <span className="font-semibold text-[#201536]">Important limitations:</span>{' '}
                      {expl.important_limitations}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      ) : (
        /* Zero-positive disease state handling */
        <div
          className={`rounded-xl border p-4 flex items-start gap-3 ${
            state.screeningStatus === 'inconclusive'
              ? 'border-slate-300 bg-slate-50/70'
              : state.binaryAbnormalWithoutDiseaseMatch
              ? 'border-amber-200 bg-amber-50/50'
              : 'border-emerald-200 bg-emerald-50/35'
          }`}
          data-testid="no-positive-findings-box"
        >
          {state.screeningStatus === 'inconclusive' ? (
            <HelpCircle className="w-4 h-4 text-slate-500 shrink-0 mt-0.5" />
          ) : state.binaryAbnormalWithoutDiseaseMatch ? (
            <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
          ) : (
            <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
          )}
          <div className="space-y-1 text-sm">
            <p className="font-semibold text-[#201536]">
              {state.screeningStatus === 'inconclusive'
                ? 'Evaluated disease findings could not be reliably determined.'
                : state.findingsNotice || 'No high-confidence supported disease finding detected'}
            </p>
            <p className="text-xs text-[#74688b] leading-relaxed">
              {state.screeningStatus === 'inconclusive'
                ? state.decisionBasis || 'Valid model predictions were insufficient to complete disease screening.'
                : state.binaryAbnormalWithoutDiseaseMatch
                ? 'Independent general abnormality screening models crossed their operating thresholds, while none of the evaluated individual lung conditions crossed a specific threshold.'
                : `None of the ${state.evaluatedDiseases.length} evaluated screening categories crossed their configured decision thresholds.`}
            </p>
          </div>
        </div>
      )}

      {/* Secondary AI Disagreement / Incomplete Comparison / External Unmapped Observations */}
      {(secondaryOnlyAlerts.length > 0 || externalObservations.length > 0) && (
        <div className="space-y-2.5 pt-1" data-testid="hybrid-secondary-observations">
          {secondaryOnlyAlerts.map((item) => (
            <div
              key={`sec-alert-${item.finding}`}
              className="rounded-xl border border-amber-200 bg-amber-50/45 p-3.5 text-xs space-y-1"
              data-testid={`hybrid-secondary-alert-${item.finding}`}
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-bold text-[#201536]">
                  {item.display_name} —{' '}
                  {item.comparison === 'ML_EVIDENCE_INCOMPLETE'
                    ? 'Incomplete comparison'
                    : 'Disagreement (Secondary AI signal)'}
                </span>
                {item.secondary_ai_evidence.is_simulated && (
                  <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-rose-100 text-rose-900 border border-rose-300">
                    Simulated Sandbox Only
                  </span>
                )}
              </div>
              <p className="text-[#4c3a63] leading-relaxed">{item.interpretation_summary}</p>
            </div>
          ))}

          {externalObservations.map((obs, idx) => (
            <div
              key={`ext-obs-${obs.finding_id}-${idx}`}
              className="rounded-xl border border-sky-200 bg-sky-50/45 p-3.5 text-xs space-y-1"
              data-testid={`external-observation-${obs.finding_id}`}
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-bold text-[#201536]">
                  {obs.display_name} — Independent observation
                </span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-white text-sky-900 border border-sky-200">
                  {obs.status} · {obs.comparison}
                </span>
                {obs.is_simulated && (
                  <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-rose-100 text-rose-900 border border-rose-300">
                    Simulated Sandbox Only
                  </span>
                )}
              </div>
              <p className="text-[#4c3a63] leading-relaxed">
                The secondary AI identifies a possible finding that is not established by the eligible ML models.
                This remains an unverified observation.
              </p>
            </div>
          ))}
        </div>
      )}

      {/* Progressive Disclosure Trigger: Load More Details ↓ / Hide Details ↑ */}
      <div className="pt-1 print:hidden flex justify-center">
        <button
          type="button"
          onClick={() => setDetailsExpanded((prev) => !prev)}
          aria-expanded={detailsExpanded}
          data-testid="load-more-details-btn"
          className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl border border-[#cbd5e1] bg-[#f8fafc] hover:bg-white hover:border-amber-400 text-xs font-semibold text-[#201536] transition-all shadow-2xs"
        >
          <span>{detailsExpanded ? 'Hide Details ↑' : 'Load More Details ↓'}</span>
        </button>
      </div>

      {/* Level 4: Detailed Medical Explanations & Screening Evidence (Hidden Initially) */}
      {detailsExpanded && (
        <div
          className="pt-4 border-t border-[#e2e8f0] space-y-5 animate-panel-enter"
          data-testid="detailed-explanations-section"
        >
          {/* Detailed Medical Explanations for evaluated positive findings ONLY */}
          {findings.length > 0 && (
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h5 className="text-sm font-bold text-[#201536]">
                  Detailed Medical Explanations
                </h5>
                <span className="text-[11px] text-[#74688b]">
                  Static medically reviewed reference
                </span>
              </div>

              <div className="space-y-4">
                {findings.map((finding) => {
                  const expl = resolveDiseaseExplanation(
                    finding.disease,
                    result.explanation_catalog
                  );
                  return (
                    <div
                      key={`detail-${finding.disease}`}
                      className="rounded-xl border border-[#e2e8f0] bg-slate-50/70 p-4 space-y-3"
                      data-testid={`detailed-explanation-${finding.disease}`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#e2e8f0]">
                        <div>
                          <span className="text-sm font-bold text-[#201536]">
                            {finding.disease}
                          </span>
                          {expl.terminology && (
                            <span className="text-xs text-[#74688b] ml-2">
                              · {expl.terminology}
                            </span>
                          )}
                        </div>
                        <span className="text-xs font-medium text-[#74688b]">
                          {finding.agreement_text}
                        </span>
                      </div>

                      <div className="grid grid-cols-1 gap-3 text-xs">
                        <div>
                          <h6 className="font-bold text-[#201536]">What it means</h6>
                          <p className="text-[#4c3a63] leading-relaxed mt-0.5">
                            {expl.what_it_means}
                          </p>
                        </div>

                        <div>
                          <h6 className="font-bold text-[#201536]">Why it matters</h6>
                          <p className="text-[#4c3a63] leading-relaxed mt-0.5">
                            {expl.why_it_matters}
                          </p>
                        </div>

                        <div>
                          <h6 className="font-bold text-[#201536]">AI screening interpretation</h6>
                          <p className="text-[#4c3a63] leading-relaxed mt-0.5">
                            {expl.ai_screening_interpretation}
                          </p>
                        </div>
                      </div>

                      <div className="p-2.5 rounded-lg bg-white border border-[#e2e8f0] text-[11px] text-[#74688b]">
                        <span className="font-semibold text-[#201536]">Important limitations:</span>{' '}
                        {expl.important_limitations}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Evaluated Conditions Summary & Limitations Evidence */}
          <div className="rounded-xl border border-[#e2e8f0] bg-white p-4 space-y-3 text-xs">
            <div className="flex items-center gap-2 font-bold text-[#201536]">
              <Info className="w-4 h-4 text-amber-600" />
              <span>Screening Scope & Evaluated Conditions</span>
            </div>

            {state.evaluatedDiseases.length > 0 && (
              <div className="space-y-1.5">
                <p className="text-[#4c3a63]">
                  This examination evaluated{' '}
                  <strong className="text-[#201536]">
                    {state.evaluatedDiseases.length} supported conditions
                  </strong>
                  :
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {state.evaluatedDiseases.map((d) => {
                    const isFlagged = findings.some((f) => f.disease === d);
                    return (
                      <span
                        key={d}
                        className={`px-2.5 py-0.5 rounded-full text-[11px] border font-medium ${
                          isFlagged
                            ? 'bg-amber-50 text-amber-900 border-amber-300'
                            : 'bg-slate-50 text-[#74688b] border-[#e2e8f0]'
                        }`}
                      >
                        {d}: {isFlagged ? 'Flagged' : 'Below threshold'}
                      </span>
                    );
                  })}
                </div>
              </div>
            )}

            {state.binarySummary && state.binarySummary.models_succeeded > 0 && (
              <p className="text-[#4c3a63] leading-relaxed">
                <strong className="text-[#201536]">General abnormality screeners:</strong>{' '}
                {state.binarySummary.abnormal_votes} of {state.binarySummary.models_succeeded}{' '}
                independent general screening model(s) crossed their calibrated abnormality threshold.
              </p>
            )}

            <div className="p-3 rounded-lg bg-amber-50/50 border border-amber-200/80 text-[#4c3a63] space-y-1.5">
              <div className="flex items-center gap-1.5 font-semibold text-[#201536]">
                <ShieldAlert className="w-3.5 h-3.5 text-amber-600" />
                <span>Important Limitations</span>
              </div>
              <p className="leading-relaxed">
                This automated screening tool is not a medical diagnosis and evaluates only the specific supported
                categories above. Conditions outside the supported panel—such as pulmonary nodules, masses,
                pleural effusions, or fractures—are not assessed by disease-specific classifiers.
              </p>
            </div>

            <div className="p-3 rounded-lg bg-slate-50 border border-[#e2e8f0] text-[#4c3a63] space-y-1">
              <div className="flex items-center gap-1.5 font-semibold text-[#201536]">
                <Stethoscope className="w-3.5 h-3.5 text-emerald-600" />
                <span>Professional Review Guidance</span>
              </div>
              <p className="leading-relaxed">
                {state.decisionBasis ||
                  'All automated findings must be reviewed by a qualified physician or radiologist using the original full-resolution image and complete clinical history.'}{' '}
                Always discuss screening findings with a licensed healthcare professional before making medical decisions.
              </p>
            </div>

            {(onOpenExplain || onOpenGlossary) && (
              <div className="flex flex-wrap items-center gap-3 pt-1 print:hidden">
                {onOpenExplain && (
                  <button
                    type="button"
                    onClick={() =>
                      onOpenExplain(findings[0]?.disease || state.evaluatedDiseases[0] || 'Cardiomegaly')
                    }
                    className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-800 hover:text-amber-950 hover:underline"
                  >
                    <BookOpen className="w-3.5 h-3.5" />
                    <span>Open Reference Pathology Guide</span>
                  </button>
                )}
                {onOpenGlossary && (
                  <button
                    type="button"
                    onClick={onOpenGlossary}
                    className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#74688b] hover:text-[#201536] hover:underline"
                  >
                    <HelpCircle className="w-3.5 h-3.5" />
                    <span>Medical Glossary</span>
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
