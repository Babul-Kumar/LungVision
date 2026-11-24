import { render, screen, fireEvent, act } from '@testing-library/react';
import { describe, it, expect, beforeEach } from 'vitest';
import { ConsensusMatrixView } from '@/features/xray/components/ConsensusMatrixView';
import { XRayOrchestrationResponse } from '@/types/xray';
import { useAppStore } from '@/store/useAppStore';
import { DISEASE_EXPLANATION_CATALOG } from '@/data/diseaseCatalog';

function createPositiveMockResult(): XRayOrchestrationResponse {
  return {
    success: true,
    request_id: 'test-req-312-pos',
    total_latency_ms: 420.5,
    models_executed: 5,
    models_succeeded: 4,
    models_failed: 1,
    screening_status: 'abnormal',
    screening_headline: 'Abnormal pattern detected',
    screening_supporting_text:
      'The AI screening system identified one or more abnormal patterns that require further interpretation.',
    screening_decision_source: 'validated_multilabel_and_binary_thresholds',
    screening_decision_basis: '1 supported condition and 2/2 binary screeners crossed configured thresholds.',
    binary_abnormal_without_disease_match: false,
    evaluated_findings: [
      {
        disease: 'Consolidation',
        decision: 'positive',
        finding_tier: 'multi_model_agreement',
        status_label: 'AI Finding',
        positive_votes: 2,
        eligible_successful_models: 2,
        agreement_ratio: 1.0,
        agreement_text: '2 of 2 eligible models',
        explanation_key: 'consolidation',
        contributing_models: {
          lungvision_phase7_msd121_224_direct: {
            model_id: 'lungvision_phase7_msd121_224_direct',
            model_name: 'Phase 7 MultiScaleDenseNet121 (Baseline Default)',
            short_name: 'Phase 7 MultiScale',
            architecture: 'MultiScaleDenseNet121',
            probability: 0.89,
            threshold: 0.79,
            is_positive: true,
            margin: 0.1,
          },
          lungvision_phase10a_msd121_224_direct: {
            model_id: 'lungvision_phase10a_msd121_224_direct',
            model_name: 'Phase 10A MultiScaleDenseNet121 (Fine-Tuned)',
            short_name: 'Phase 10A MultiScale',
            architecture: 'MultiScaleDenseNet121',
            probability: 0.84,
            threshold: 0.79,
            is_positive: true,
            margin: 0.05,
          },
        },
      },
    ],
    binary_screening_summary: {
      models_executed: 2,
      models_succeeded: 2,
      models_failed: 0,
      abnormal_votes: 2,
      normal_votes: 0,
      has_abnormal_signal: true,
      model_decisions: {
        original_resnet18: {
          model_id: 'original_resnet18',
          display_name: 'Original ResNet18',
          status: 'SUCCESS',
          classification: 'Abnormal',
          abnormal_probability: 0.62,
          threshold: 0.1765,
        },
        blur_augmented_resnet18: {
          model_id: 'blur_augmented_resnet18',
          display_name: 'Blur-Augmented ResNet18',
          status: 'SUCCESS',
          classification: 'Abnormal',
          abnormal_probability: 0.74,
          threshold: 0.1879,
        },
      },
    },
    model_results: {
      lungvision_phase7_msd121_224_direct: {
        model_id: 'lungvision_phase7_msd121_224_direct',
        display_name: 'Phase 7 MultiScaleDenseNet121 (Baseline Default)',
        architecture: 'MultiScaleDenseNet121',
        parameters: 8071942,
        checkpoint_sha256: '7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23',
        status: 'SUCCESS',
        latency_ms: 150.0,
        model_type: 'MULTILABEL_DISEASE_CLASSIFIER',
        is_consensus_eligible: true,
        supported_diseases: ['Cardiomegaly', 'Consolidation'],
        threshold_profile_id: 'phase7_nih_f1_optimal',
        validation_status: 'VALIDATED_NIH_COHORT',
        is_source_validated: true,
        calibration_status: 'temperature_scaled_probabilities_available',
        validation_metrics: { macro_auroc: 0.8197 },
        predictions: {
          Cardiomegaly: { probability: 0.12, threshold: 0.87, experimental_flag: false, is_above_threshold: false },
          Consolidation: { probability: 0.89, threshold: 0.79, experimental_flag: true, is_above_threshold: true },
        },
        gradcam: {
          disease: 'Consolidation',
          target_idx: 2,
          model_id: 'lungvision_phase7_msd121_224_direct',
          target_layer: 'fuse',
          overlay_base64: 'data:image/jpeg;base64,/9j/4AAQ',
        },
      },
      lungvision_phase10a_msd121_224_direct: {
        model_id: 'lungvision_phase10a_msd121_224_direct',
        display_name: 'Phase 10A MultiScaleDenseNet121 (Fine-Tuned)',
        architecture: 'MultiScaleDenseNet121',
        parameters: 8071942,
        checkpoint_sha256: 'cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e',
        status: 'SUCCESS',
        latency_ms: 145.0,
        model_type: 'MULTILABEL_DISEASE_CLASSIFIER',
        is_consensus_eligible: true,
        supported_diseases: ['Cardiomegaly', 'Consolidation'],
        threshold_profile_id: 'phase10a_pooled_f1_optimal',
        validation_status: 'VALIDATED_MULTI_DATASET_COHORT',
        is_source_validated: true,
        calibration_status: 'uncalibrated_sigmoid_with_cohort_thresholds',
        validation_metrics: { macro_auroc: 0.9522 },
        predictions: {
          Cardiomegaly: { probability: 0.08, threshold: 0.87, experimental_flag: false, is_above_threshold: false },
          Consolidation: { probability: 0.84, threshold: 0.79, experimental_flag: true, is_above_threshold: true },
        },
      },
      densenet121_nih_6disease: {
        model_id: 'densenet121_nih_6disease',
        display_name: 'DenseNet121 NIH 6-Disease Classifier',
        architecture: 'DenseNet121',
        parameters: 6959750,
        status: 'FAILED',
        latency_ms: 5.0,
        model_type: 'MULTILABEL_DISEASE_CLASSIFIER',
        is_consensus_eligible: true,
        supported_diseases: [],
        error: 'Simulated inference exception for fault isolation test',
      },
    },
    consensus_matrix: {
      Cardiomegaly: {
        disease: 'Cardiomegaly',
        eligible_models_count: 2,
        positive_models_count: 0,
        agreement_score: 0.0,
        mean_probability: 0.1,
        consensus_status: 'CONCURRENCE_NEGATIVE',
        contributing_models: {},
        clinical_significance: 'NONE',
        narrative_summary: 'Below configured thresholds',
      },
      Consolidation: {
        disease: 'Consolidation',
        eligible_models_count: 2,
        positive_models_count: 2,
        agreement_score: 1.0,
        mean_probability: 0.865,
        consensus_status: 'PRIMARY_CONSENSUS',
        contributing_models: {},
        clinical_significance: 'HIGH',
        narrative_summary: '2 of 2 eligible models positive',
      },
    },
    evaluated_diseases: ['Cardiomegaly', 'Consolidation'],
    excluded_capabilities: [
      { disease: 'Effusion', status: 'EXCLUDED_FROM_PANEL', reason: 'No classification head' },
    ],
    explanation_catalog: DISEASE_EXPLANATION_CATALOG,
    summary: {
      screening_status: 'abnormal',
      screening_headline: 'Abnormal pattern detected',
      screening_supporting_text:
        'The AI screening system identified one or more abnormal patterns that require further interpretation.',
      screening_decision_source: 'validated_multilabel_and_binary_thresholds',
      primary_consensus_findings: ['Consolidation'],
      additional_findings: [],
      disagreements: [],
      concurrence_negatives: ['Cardiomegaly'],
      normal_study_probability: null,
      overall_clinical_status: 'ABNORMAL',
      patient_friendly_summary: 'Patterns consistent with Consolidation flagged.',
      doctor_technical_summary: 'MULTI-MODEL SCREENING SUMMARY',
    },
    disclaimer: 'Experimental research prototype.',
  };
}

describe('Clinical Screening UX Hierarchy (ConsensusMatrixView)', () => {
  beforeEach(() => {
    act(() => {
      useAppStore.getState().setUserExperienceMode('patient');
    });
  });

  it('renders overall Abnormal result first, positive findings, and hides details & technical analysis initially', () => {
    render(<ConsensusMatrixView result={createPositiveMockResult()} fileName="patient_xray.png" />);

    // 1. Overall Screening Result
    expect(screen.getByText('Chest X-ray Analysis')).toBeInTheDocument();
    expect(screen.getByText('Abnormal pattern detected')).toBeInTheDocument();
    expect(
      screen.getByText(
        'The AI screening system identified one or more abnormal patterns that require further interpretation.'
      )
    ).toBeInTheDocument();

    // No fabricated normal probability
    expect(screen.queryByText(/Estimated Normal Probability/i)).not.toBeInTheDocument();

    // 2. Detected Screening Findings (Only Consolidation rendered; Cardiomegaly not rendered initially)
    expect(screen.getByText('Detected Screening Findings')).toBeInTheDocument();
    expect(screen.getByTestId('finding-card-Consolidation')).toBeInTheDocument();
    expect(screen.queryByTestId('finding-card-Cardiomegaly')).not.toBeInTheDocument();
    expect(screen.getByText('2 of 2 eligible models')).toBeInTheDocument();

    // Unsupported diseases strictly absent
    expect(screen.queryByText('Effusion')).not.toBeInTheDocument();
    expect(screen.queryByText('Not Evaluated')).not.toBeInTheDocument();

    // 3 & 4. Detailed explanations hidden initially until Load More Details click
    expect(screen.queryByTestId('detailed-explanations-section')).not.toBeInTheDocument();
    expect(screen.queryByText('What it means')).not.toBeInTheDocument();

    const loadMoreBtn = screen.getByTestId('load-more-details-btn');
    expect(loadMoreBtn).toHaveTextContent('Load More Details ↓');
    fireEvent.click(loadMoreBtn);

    expect(screen.getByTestId('load-more-details-btn')).toHaveTextContent('Hide Details ↑');
    expect(screen.getByTestId('detailed-explanations-section')).toBeInTheDocument();
    expect(screen.getByText('What it means')).toBeInTheDocument();
    expect(screen.getByText('Why it matters')).toBeInTheDocument();
    expect(screen.getByText('AI screening interpretation')).toBeInTheDocument();
    expect(screen.getByText(DISEASE_EXPLANATION_CATALOG.Consolidation.what_it_means)).toBeInTheDocument();

    // Hide details toggles cleanly back
    fireEvent.click(screen.getByTestId('load-more-details-btn'));
    expect(screen.queryByTestId('detailed-explanations-section')).not.toBeInTheDocument();

    // 5. Patient Mode strictly hides Advanced Model Analysis, hashes, and logits
    expect(screen.queryByTestId('advanced-model-analysis')).not.toBeInTheDocument();
    expect(screen.queryByText(/7dc735ee/i)).not.toBeInTheDocument();
  });

  it('supports independent finding card explanation toggle', () => {
    render(<ConsensusMatrixView result={createPositiveMockResult()} fileName="patient_xray.png" />);

    const card = screen.getByTestId('finding-card-Consolidation');
    expect(screen.queryByTestId('finding-card-explanation-Consolidation')).not.toBeInTheDocument();

    const cardBtn = card.querySelector('button');
    expect(cardBtn).not.toBeNull();
    fireEvent.click(cardBtn!);

    expect(screen.getByTestId('finding-card-explanation-Consolidation')).toBeInTheDocument();
    expect(screen.getByText(DISEASE_EXPLANATION_CATALOG.Consolidation.what_it_means)).toBeInTheDocument();
  });

  it('renders No High-Confidence Abnormal Pattern Detected cleanly without 6 negative cards', () => {
    const negResult: XRayOrchestrationResponse = {
      ...createPositiveMockResult(),
      screening_status: 'no_abnormal_pattern',
      screening_headline: 'No high-confidence abnormal pattern detected',
      screening_supporting_text:
        'The evaluated screening models did not identify a supported finding above their configured decision thresholds.',
      findings_notice: 'No high-confidence supported disease finding detected',
      evaluated_findings: [],
      summary: {
        ...createPositiveMockResult().summary,
        screening_status: 'no_abnormal_pattern',
        primary_consensus_findings: [],
        concurrence_negatives: ['Cardiomegaly', 'Consolidation'],
      },
    };

    render(<ConsensusMatrixView result={negResult} fileName="healthy_test.png" />);

    expect(screen.getByText('No high-confidence abnormal pattern detected')).toBeInTheDocument();
    expect(screen.getByText('No high-confidence supported disease finding detected')).toBeInTheDocument();
    expect(screen.queryByText(/completely normal/i)).not.toBeInTheDocument();
    expect(screen.queryByTestId('finding-card-Cardiomegaly')).not.toBeInTheDocument();
  });

  it('renders Abnormal binary signal distinction and Inconclusive state accurately', () => {
    const binOnly: XRayOrchestrationResponse = {
      ...createPositiveMockResult(),
      screening_status: 'abnormal',
      screening_headline: 'Abnormal pattern detected',
      binary_abnormal_without_disease_match: true,
      findings_notice:
        'Abnormal screening signal detected, but no specific supported disease finding crossed its configured threshold.',
      evaluated_findings: [],
    };
    const { rerender } = render(<ConsensusMatrixView result={binOnly} fileName="bin.png" />);
    expect(screen.getByText('Abnormal pattern detected')).toBeInTheDocument();
    expect(
      screen.getByText(
        'Abnormal screening signal detected, but no specific supported disease finding crossed its configured threshold.'
      )
    ).toBeInTheDocument();

    const inconclusive: XRayOrchestrationResponse = {
      ...createPositiveMockResult(),
      screening_status: 'inconclusive',
      screening_headline: 'Screening result inconclusive',
      screening_supporting_text:
        'The available model outputs were insufficient to produce a reliable screening summary.',
      evaluated_findings: [],
      evaluated_diseases: [],
      consensus_matrix: {},
    };
    rerender(<ConsensusMatrixView result={inconclusive} fileName="failed.png" />);
    expect(screen.getByText('Screening result inconclusive')).toBeInTheDocument();
    expect(
      screen.getByText('The available model outputs were insufficient to produce a reliable screening summary.')
    ).toBeInTheDocument();
  });

  it('renders Doctor/Researcher Mode with collapsed Advanced Model Analysis, failed model evidence, Grad-CAM, and Technical Appendix report', () => {
    act(() => {
      useAppStore.getState().setUserExperienceMode('doctor');
    });

    render(<ConsensusMatrixView result={createPositiveMockResult()} fileName="doctor_test.png" />);

    // Advanced Model Analysis exists in Doctor Mode but is collapsed by default
    expect(screen.getByTestId('advanced-model-analysis')).toBeInTheDocument();
    expect(screen.queryByTestId('advanced-analysis-content')).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId('advanced-analysis-toggle'));
    const content = screen.getByTestId('advanced-analysis-content');
    expect(content).toBeInTheDocument();

    // Failed model & Grad-CAM verify
    expect(screen.getByText(/Simulated inference exception/i)).toBeInTheDocument();
    expect(screen.getByTestId('gradcam-explainability-section')).toBeInTheDocument();
    expect(screen.getByTestId('gradcam-card-lungvision_phase7_msd121_224_direct')).toBeInTheDocument();

    // Open Report Preview modal and verify Technical Appendix in Doctor Mode
    fireEvent.click(screen.getByText('Report Preview'));
    expect(screen.getByTestId('report-preview-modal')).toBeInTheDocument();
    expect(screen.getByTestId('printable-technical-appendix')).toBeInTheDocument();
  });

  it('omits Technical Appendix from Patient Mode printable report and mounts print DOM on beforeprint', () => {
    render(<ConsensusMatrixView result={createPositiveMockResult()} fileName="patient_rep.png" />);

    // Initially hidden print DOM is unmounted to avoid duplicate screen text
    expect(screen.queryByTestId('print-media-report')).not.toBeInTheDocument();

    // Open interactive Report Preview modal in Patient mode
    fireEvent.click(screen.getByText('Report Preview'));
    expect(screen.getByTestId('report-preview-modal')).toBeInTheDocument();
    expect(screen.queryByTestId('printable-technical-appendix')).not.toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Close Report Preview'));

    // Browser print lifecycle mounts @media print report cleanly
    act(() => {
      window.dispatchEvent(new Event('beforeprint'));
    });
    expect(screen.getByTestId('print-media-report')).toBeInTheDocument();
  });
});
