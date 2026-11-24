import {
  BinaryScreeningSummary,
  DiseaseConsensusItem,
  EvaluatedFindingItem,
  ScreeningStatus,
  XRayOrchestrationResponse,
} from '@/types/xray';
import { getDiseaseExplanationKey } from '../utils/helpers';

export interface DerivedScreeningState {
  screeningStatus: ScreeningStatus;
  screeningHeadline: string;
  screeningSupportingText: string;
  decisionSource: string;
  decisionBasis: string;
  findingsNotice: string | null;
  binaryAbnormalWithoutDiseaseMatch: boolean;
  evaluatedFindings: EvaluatedFindingItem[];
  evaluatedDiseases: string[];
  binarySummary: BinaryScreeningSummary | null;
}

const HEADLINES: Record<ScreeningStatus, { headline: string; supporting: string }> = {
  abnormal: {
    headline: 'Abnormal pattern detected',
    supporting:
      'The AI screening system identified one or more abnormal patterns that require further interpretation.',
  },
  no_abnormal_pattern: {
    headline: 'No high-confidence abnormal pattern detected',
    supporting:
      'The evaluated screening models did not identify a supported finding above their configured decision thresholds.',
  },
  inconclusive: {
    headline: 'Screening result inconclusive',
    supporting:
      'The available model outputs were insufficient to produce a reliable screening summary.',
  },
};

/**
 * Resolves authoritative backend screening fields when present, or safely derives
 * the equivalent state for restored legacy history records without inventing findings.
 */
export function deriveScreeningState(result: XRayOrchestrationResponse): DerivedScreeningState {
  const evaluatedDiseases =
    result.evaluated_diseases && result.evaluated_diseases.length > 0
      ? result.evaluated_diseases
      : Object.keys(result.consensus_matrix || {}).filter(
          (d) => result.consensus_matrix[d]?.consensus_status !== 'NOT_EVALUATED'
        );

  const positiveItems: EvaluatedFindingItem[] =
    result.evaluated_findings !== undefined
      ? result.evaluated_findings
      : Object.values(result.consensus_matrix || {})
          .filter(
            (item: DiseaseConsensusItem) =>
              item &&
              item.consensus_status !== 'NOT_EVALUATED' &&
              item.positive_models_count >= 1
          )
          .sort((a, b) => b.agreement_score - a.agreement_score)
          .map((item) => ({
            disease: item.disease,
            decision: 'positive',
            finding_tier:
              item.positive_models_count >= 2 ? 'multi_model_agreement' : 'single_model_flag',
            status_label: item.positive_models_count >= 2 ? 'AI Finding' : 'Model-positive',
            positive_votes: item.positive_models_count,
            eligible_successful_models: item.eligible_models_count,
            agreement_ratio: item.agreement_score,
            agreement_text: `${item.positive_models_count} of ${item.eligible_models_count} eligible models`,
            explanation_key: getDiseaseExplanationKey(item.disease),
            contributing_models: item.contributing_models || {},
          }));

  const binarySummary =
    result.binary_screening_summary ?? result.summary?.binary_screening_summary ?? null;

  let binaryAbnormalVotes = binarySummary?.abnormal_votes ?? 0;
  if (!binarySummary && result.model_results) {
    binaryAbnormalVotes = Object.values(result.model_results).filter(
      (m) =>
        m.status === 'SUCCESS' &&
        (m.binary_classification || '').toLowerCase() === 'abnormal'
    ).length;
  }

  let status: ScreeningStatus | undefined =
    result.screening_status ?? result.summary?.screening_status;

  if (!status) {
    const qualityBlocked = result.image_quality?.can_proceed === false;
    if (qualityBlocked || (evaluatedDiseases.length === 0 && binaryAbnormalVotes === 0)) {
      status = 'inconclusive';
    } else if (positiveItems.length > 0 || binaryAbnormalVotes > 0) {
      status = 'abnormal';
    } else {
      status = 'no_abnormal_pattern';
    }
  }

  const copy = HEADLINES[status];
  const headline =
    result.screening_headline || result.summary?.screening_headline || copy.headline;
  const supporting =
    result.screening_supporting_text ||
    result.summary?.screening_supporting_text ||
    copy.supporting;

  const binaryWithoutDisease =
    result.binary_abnormal_without_disease_match ??
    result.summary?.binary_abnormal_without_disease_match ??
    (status === 'abnormal' && positiveItems.length === 0 && binaryAbnormalVotes > 0);

  let findingsNotice =
    result.findings_notice ?? result.summary?.findings_notice ?? null;

  if (!findingsNotice && positiveItems.length === 0) {
    if (binaryWithoutDisease) {
      findingsNotice =
        'Abnormal screening signal detected, but no specific supported disease finding crossed its configured threshold.';
    } else if (status === 'no_abnormal_pattern') {
      findingsNotice = 'No high-confidence supported disease finding detected';
    }
  }

  return {
    screeningStatus: status,
    screeningHeadline: headline,
    screeningSupportingText: supporting,
    decisionSource:
      result.screening_decision_source ||
      result.summary?.screening_decision_source ||
      'legacy_record_derivation',
    decisionBasis:
      result.screening_decision_basis || result.summary?.screening_decision_basis || '',
    findingsNotice,
    binaryAbnormalWithoutDiseaseMatch: binaryWithoutDisease,
    evaluatedFindings: positiveItems,
    evaluatedDiseases,
    binarySummary,
  };
}
