import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen, fireEvent, cleanup, act } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { ConsensusMatrixView } from '../../src/features/xray/components/ConsensusMatrixView';
import { XRayOrchestrationResponse } from '../../src/types/xray';
import { useAppStore } from '../../src/store/useAppStore';

function buildHybridResult(overrides: Partial<XRayOrchestrationResponse> = {}): XRayOrchestrationResponse {
  return {
    success: true,
    request_id: 'exam_hyb_001',
    total_latency_ms: 410.0,
    models_executed: 5,
    models_succeeded: 5,
    models_failed: 0,
    screening_status: 'abnormal',
    screening_headline: 'Abnormal pattern detected',
    screening_supporting_text:
      'The AI screening system identified one or more abnormal patterns that require further interpretation.',
    screening_decision_source: 'multilabel_disease_findings',
    screening_decision_basis: '1 supported condition(s) crossed configured thresholds.',
    binary_abnormal_without_disease_match: false,
    evaluated_diseases: ['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax'],
    evaluated_findings: [
      {
        disease: 'Cardiomegaly',
        decision: 'positive',
        finding_tier: 'multi_model_agreement',
        status_label: 'AI Finding',
        positive_votes: 2,
        eligible_successful_models: 3,
        agreement_ratio: 0.667,
        agreement_text: '2 of 3 eligible models',
        explanation_key: 'cardiomegaly',
        contributing_models: {},
      },
    ],
    model_results: {
      lungvision_phase7_msd121_224_direct: {
        model_id: 'lungvision_phase7_msd121_224_direct',
        display_name: 'Phase 7 MultiScaleDenseNet121',
        architecture: 'MultiScaleDenseNet121',
        parameters: 8071942,
        status: 'SUCCESS',
        latency_ms: 90,
        model_type: 'MULTILABEL_DISEASE_CLASSIFIER',
        is_consensus_eligible: true,
        supported_diseases: ['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax'],
        predictions: {
          Cardiomegaly: {
            probability: 0.91,
            threshold: 0.87,
            experimental_flag: true,
            is_above_threshold: true,
          },
        },
      },
      original_resnet18: {
        model_id: 'original_resnet18',
        display_name: 'Original ResNet-18',
        architecture: 'ResNet18',
        parameters: 11177025,
        status: 'SUCCESS',
        latency_ms: 20,
        model_type: 'BINARY_NORMAL_ABNORMAL_CLASSIFIER',
        is_consensus_eligible: false,
        supported_diseases: [],
        binary_classification: 'Abnormal',
        binary_probability: 0.72,
      },
    },
    consensus_matrix: {
      Cardiomegaly: {
        disease: 'Cardiomegaly',
        eligible_models_count: 3,
        positive_models_count: 2,
        agreement_score: 0.667,
        mean_probability: 0.88,
        consensus_status: 'PRIMARY_CONSENSUS',
        contributing_models: {},
        clinical_significance: 'HIGH',
        narrative_summary: '2/3 positive',
      },
    },
    image_provenance: {
      original_image_hash: 'deadbeef0123456789abcdef',
    },
    hybrid_evidence: {
      examination_id: 'exam_hyb_001',
      policy_version: 'hybrid_rules_v1',
      execution_status: 'ML_COMPLETE_AI_COMPLETE',
      comparison_status: 'COMPARISON_COMPLETE',
      review_status: 'REVIEW_PENDING',
      clinical_status: 'NOT_CONFIRMED',
      provider_status: {
        provider_id: 'approved_enterprise_cxr',
        provider_type: 'APPROVED_CLINICAL_SAMD',
        status: 'SUCCESS',
        is_simulated: false,
      },
      overall_screening_status: 'abnormal',
      overall_screening_headline: 'Abnormal pattern detected',
      overall_screening_basis: 'ML and secondary AI compared without diagnosis.',
      comparisons: {
        cardiomegaly: {
          examination_id: 'exam_hyb_001',
          finding: 'cardiomegaly',
          display_name: 'Cardiomegaly',
          ml_evidence: {
            finding: 'cardiomegaly',
            display_name: 'Cardiomegaly',
            status: 'POSITIVE',
            eligible_models: ['lungvision_phase7_msd121_224_direct', 'lungvision_phase10a_msd121_224_direct'],
            positive_models: ['lungvision_phase7_msd121_224_direct', 'lungvision_phase10a_msd121_224_direct'],
            negative_models: [],
            excluded_models: { original_resnet18: 'binary_normal_abnormal_excluded_from_disease_voting' },
            raw_probabilities: { lungvision_phase7_msd121_224_direct: 0.91 },
            applied_thresholds: { lungvision_phase7_msd121_224_direct: 0.87 },
          },
          secondary_ai_evidence: {
            finding: 'cardiomegaly',
            display_name: 'Cardiomegaly',
            status: 'SUPPORTS',
            provider_id: 'approved_enterprise_cxr',
            provider_type: 'APPROVED_CLINICAL_SAMD',
            model_version: 'qxr-v4',
            uncertainty: 'LOW',
            is_simulated: false,
          },
          comparison: 'AGREEMENT',
          clinical_status: 'NOT_CONFIRMED',
          review_status: 'PENDING',
          interpretation_summary: 'Both AI systems support this screening finding.',
          policy_version: 'hybrid_rules_v1',
        },
        consolidation: {
          examination_id: 'exam_hyb_001',
          finding: 'consolidation',
          display_name: 'Consolidation',
          ml_evidence: {
            finding: 'consolidation',
            display_name: 'Consolidation',
            status: 'NEGATIVE',
            eligible_models: ['lungvision_phase7_msd121_224_direct'],
            positive_models: [],
            negative_models: ['lungvision_phase7_msd121_224_direct'],
            excluded_models: {},
            raw_probabilities: {},
            applied_thresholds: {},
          },
          secondary_ai_evidence: {
            finding: 'consolidation',
            display_name: 'Consolidation',
            status: 'SUPPORTS',
            provider_id: 'approved_enterprise_cxr',
            provider_type: 'APPROVED_CLINICAL_SAMD',
            model_version: 'qxr-v4',
            uncertainty: 'MODERATE',
            is_simulated: false,
          },
          comparison: 'DISAGREEMENT_AI_POSITIVE',
          clinical_status: 'NOT_CONFIRMED',
          review_status: 'PENDING',
          interpretation_summary: 'ML below threshold; secondary AI supports possible signal.',
          policy_version: 'hybrid_rules_v1',
        },
      },
      external_observations: [
        {
          examination_id: 'exam_hyb_001',
          finding_id: 'pleural_effusion',
          display_name: 'Pleural Effusion',
          raw_label: 'Pleural Effusion',
          status: 'SUPPORTS',
          provider_id: 'approved_enterprise_cxr',
          provider_type: 'APPROVED_CLINICAL_SAMD',
          model_version: 'qxr-v4',
          uncertainty: 'MODERATE',
          is_simulated: false,
          comparison: 'UNMAPPED_FINDING',
          clinical_status: 'NOT_CONFIRMED',
          note: 'External unmapped observation.',
        },
      ],
    },
    summary: {
      screening_status: 'abnormal',
      primary_consensus_findings: ['Cardiomegaly'],
      additional_findings: [],
      disagreements: [],
      concurrence_negatives: [],
      overall_clinical_status: 'ALERT',
      patient_friendly_summary: 'Abnormal pattern detected',
      doctor_technical_summary: 'Summary',
    },
    disclaimer: 'Not a medical diagnosis.',
    ...overrides,
  };
}

describe('Hybrid Clinical AI Presentation Integration', () => {
  beforeEach(() => {
    cleanup();
    useAppStore.setState({ userExperienceMode: 'doctor' });
  });

  it('renders agreement badge, secondary-AI disagreement, external observation, and avoids false diagnosis wording', () => {
    const result = buildHybridResult();
    render(<ConsensusMatrixView result={result} fileName="patient_scan_1.png" />);

    expect(screen.getByTestId('hybrid-badge-Cardiomegaly')).toHaveTextContent('Cardiomegaly — Agreement');
    expect(screen.getByText(/Both AI systems support this screening finding/i)).toBeInTheDocument();
    expect(screen.getByText(/Not a confirmed diagnosis/i)).toBeInTheDocument();
    expect(screen.getByTestId('hybrid-secondary-alert-consolidation')).toHaveTextContent(
      /Consolidation — Disagreement/i
    );
    expect(screen.getByTestId('external-observation-pleural_effusion')).toHaveTextContent(
      /Pleural Effusion — Independent observation/i
    );
    expect(screen.queryByText(/diagnosis confirmed/i)).not.toBeInTheDocument();
  });

  it('displays ML-positive disagreement preserving original ML finding when secondary AI does not support', () => {
    const base = buildHybridResult();
    base.hybrid_evidence!.comparisons.cardiomegaly.comparison = 'DISAGREEMENT_ML_POSITIVE';
    base.hybrid_evidence!.comparisons.cardiomegaly.secondary_ai_evidence.status = 'DOES_NOT_SUPPORT';
    render(<ConsensusMatrixView result={base} fileName="ml_disagree.png" />);

    expect(screen.getByTestId('hybrid-badge-Cardiomegaly')).toHaveTextContent('Cardiomegaly — Disagreement');
    expect(
      screen.getByText(/ML pipeline identifies a positive screening signal, while the secondary AI system does not support it/i)
    ).toBeInTheDocument();
  });

  it('displays provider disabled and provider unavailable states cleanly without altering ML screening', () => {
    const disabledRes = buildHybridResult();
    disabledRes.hybrid_evidence!.provider_status = {
      provider_id: 'disabled',
      provider_type: 'DISABLED',
      status: 'DISABLED',
      is_simulated: false,
    };
    disabledRes.hybrid_evidence!.execution_status = 'ML_COMPLETE_AI_FAILED';
    disabledRes.hybrid_evidence!.comparison_status = 'COMPARISON_INCOMPLETE';
    disabledRes.hybrid_evidence!.comparisons.cardiomegaly.comparison = 'SECONDARY_AI_UNAVAILABLE_FOR_FINDING';
    disabledRes.hybrid_evidence!.comparisons.cardiomegaly.secondary_ai_evidence.provider_type = 'DISABLED';
    disabledRes.hybrid_evidence!.comparisons.cardiomegaly.secondary_ai_evidence.status = 'UNAVAILABLE';
    delete disabledRes.hybrid_evidence!.comparisons.consolidation;
    disabledRes.hybrid_evidence!.external_observations = [];

    const { rerender } = render(<ConsensusMatrixView result={disabledRes} fileName="disabled.png" />);
    expect(screen.getByTestId('hybrid-provider-status-pill')).toHaveTextContent(
      /ML Screening Only · Secondary Clinical AI Disabled/i
    );

    const unavailableRes = buildHybridResult();
    unavailableRes.hybrid_evidence!.provider_status = {
      provider_id: 'approved_enterprise_cxr',
      provider_type: 'APPROVED_CLINICAL_SAMD',
      status: 'TIMEOUT',
      is_simulated: false,
    };
    unavailableRes.hybrid_evidence!.comparisons.cardiomegaly.comparison = 'SECONDARY_AI_UNAVAILABLE_FOR_FINDING';
    unavailableRes.hybrid_evidence!.comparisons.cardiomegaly.secondary_ai_evidence.status = 'UNAVAILABLE';
    rerender(<ConsensusMatrixView result={unavailableRes} fileName="timeout.png" />);
    expect(screen.getByTestId('hybrid-provider-status-pill')).toHaveTextContent(
      /ML Screening Preserved · Secondary AI Unavailable/i
    );
  });

  it('displays incomplete comparison when ML evidence is incomplete and hides technical audit in Patient mode', () => {
    const incRes = buildHybridResult({
      models_succeeded: 0,
      screening_status: 'inconclusive',
      screening_headline: 'Screening result inconclusive',
      evaluated_findings: [],
    });
    incRes.hybrid_evidence!.execution_status = 'ML_FAILED_AI_COMPLETE';
    incRes.hybrid_evidence!.comparison_status = 'COMPARISON_INCOMPLETE';
    incRes.hybrid_evidence!.comparisons.cardiomegaly.comparison = 'ML_EVIDENCE_INCOMPLETE';

    // Doctor mode: AdvancedModelAnalysis exists collapsed, then expands to show Section 5
    const { rerender } = render(<ConsensusMatrixView result={incRes} fileName="incomplete.png" />);
    expect(screen.getByTestId('hybrid-secondary-alert-cardiomegaly')).toHaveTextContent(
      /Cardiomegaly — Incomplete comparison/i
    );
    fireEvent.click(screen.getByTestId('advanced-analysis-toggle'));
    expect(screen.getByTestId('hybrid-evidence-audit-section')).toBeInTheDocument();
    expect(screen.getByTestId('hybrid-evidence-audit-section')).toHaveTextContent('ML_FAILED_AI_COMPLETE');

    // Switch to Patient mode -> hides Advanced Model Analysis completely
    act(() => {
      useAppStore.setState({ userExperienceMode: 'patient' });
    });
    rerender(<ConsensusMatrixView result={incRes} fileName="incomplete.png" />);
    expect(screen.queryByTestId('advanced-analysis-toggle')).not.toBeInTheDocument();
    expect(screen.queryByTestId('hybrid-evidence-audit-section')).not.toBeInTheDocument();
  });

  it('replaces stale examination data cleanly when result prop transitions to a new request', () => {
    const first = buildHybridResult({ request_id: 'exam_old_111' });
    const { rerender } = render(<ConsensusMatrixView result={first} fileName="old_study.png" />);
    expect(screen.getByText('old_study.png')).toBeInTheDocument();
    expect(screen.getByTestId('hybrid-badge-Cardiomegaly')).toBeInTheDocument();

    const second = buildHybridResult({
      request_id: 'exam_new_222',
      screening_status: 'no_abnormal_pattern',
      screening_headline: 'No high-confidence abnormal pattern detected',
      evaluated_findings: [],
      hybrid_evidence: {
        ...first.hybrid_evidence!,
        examination_id: 'exam_new_222',
        comparisons: {},
        external_observations: [],
      },
    });
    rerender(<ConsensusMatrixView result={second} fileName="new_study.png" />);
    expect(screen.queryByText('old_study.png')).not.toBeInTheDocument();
    expect(screen.getByText('new_study.png')).toBeInTheDocument();
    expect(screen.queryByTestId('hybrid-badge-Cardiomegaly')).not.toBeInTheDocument();
  });
});
