"""
LungVision AI 3.1.2 — Multi-Model Consensus Engine & Screening Decision Synthesis.

Synthesizes predictions across independent neural network architectures to compute
mathematically grounded consensus agreement, isolate split decisions, enforce
strict capability filtering, and determine an honest, validated screening state:
- abnormal ("Abnormal pattern detected")
- no_abnormal_pattern ("No high-confidence abnormal pattern detected")
- inconclusive ("Screening result inconclusive")

Guarantees:
1. Multi-model independence: Predictions are never averaged into a fake diagnostic score.
2. Capability-driven evaluation: Only genuinely supported diseases are evaluated.
3. Transparent agreement metrics: Agreement = Positive Votes / Eligible Successful Models.
4. Binary Normal/Abnormal respect: Preserves 90%-sensitivity ResNet-18 screening signals
   without inventing specific diseases or false "Normal" assurances.
5. Safe failure & missing-data handling: Failed or missing model outputs never count as negative.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from backend.app.core.disease_catalog import get_disease_explanation
from backend.app.core.model_registry import EXPECTED_6_DISEASES
from backend.app.inference.calibration import compute_calibrated_evidence_margin
from backend.app.schemas.xray import (
    BinaryScreeningSummary,
    DiseaseConsensusItem,
    EvaluatedFindingItem,
    OrchestratedModelResult,
    StudyConsensusSummary,
)


# Canonical 14 thoracic disease categories from NIH ChestX-ray14 taxonomy (reference catalog)
CANONICAL_14_DISEASES: List[str] = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Infiltration",
    "Effusion",
    "Nodule",
    "Mass",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

# Diseases supported by registered multi-label classifiers in LungVision AI
SUPPORTED_DISEASES: List[str] = list(EXPECTED_6_DISEASES)

DISEASE_METADATA: Dict[str, Dict[str, str]] = {
    "Cardiomegaly": {
        "description": "Enlargement of the cardiac silhouette (cardiothoracic ratio > 0.50).",
        "system": "Cardiovascular / Thoracic Mediastinum",
        "severity": "HIGH",
    },
    "Edema": {
        "description": "Fluid accumulation in pulmonary interstitial and alveolar spaces.",
        "system": "Pulmonary Parenchyma / Vascular",
        "severity": "HIGH",
    },
    "Consolidation": {
        "description": "Alveolar airspace opacification, typically due to exudate or fluid.",
        "system": "Pulmonary Parenchyma",
        "severity": "HIGH",
    },
    "Pneumonia": {
        "description": "Infectious inflammatory consolidation of lung tissue.",
        "system": "Infectious Pulmonary",
        "severity": "HIGH",
    },
    "Atelectasis": {
        "description": "Partial or complete collapse of pulmonary lung segments.",
        "system": "Pulmonary Bronchial / Volume Loss",
        "severity": "MODERATE",
    },
    "Pneumothorax": {
        "description": "Abnormal accumulation of air in the pleural space with lung collapse risk.",
        "system": "Pleural Cavity / Critical",
        "severity": "HIGH",
    },
    "Infiltration": {
        "description": "Ill-defined pulmonary parenchymal opacity of varying etiology.",
        "system": "Pulmonary Parenchyma",
        "severity": "MODERATE",
    },
    "Effusion": {
        "description": "Fluid collection blunting costophrenic angles within pleural spaces.",
        "system": "Pleural Cavity",
        "severity": "MODERATE",
    },
    "Nodule": {
        "description": "Discrete, well-circumscribed focal pulmonary opacity <= 30 mm.",
        "system": "Pulmonary Parenchyma / Oncology",
        "severity": "MODERATE",
    },
    "Mass": {
        "description": "Circumscribed pulmonary or mediastinal lesion > 30 mm.",
        "system": "Pulmonary Parenchyma / Oncology",
        "severity": "HIGH",
    },
    "Emphysema": {
        "description": "Permanent enlargement of airspaces distal to terminal bronchioles.",
        "system": "Obstructive Airway",
        "severity": "LOW",
    },
    "Fibrosis": {
        "description": "Architectural distortion and chronic reticular parenchymal scarring.",
        "system": "Interstitial Lung Disease",
        "severity": "LOW",
    },
    "Pleural_Thickening": {
        "description": "Fibrotic apical or lateral thickening of pleural membranes.",
        "system": "Pleural Cavity / Chronic",
        "severity": "LOW",
    },
    "Hernia": {
        "description": "Protrusion of abdominal viscera into thoracic cavity through diaphragm.",
        "system": "Diaphragm / Thoracoabdominal",
        "severity": "MODERATE",
    },
}


def _short_model_label(display_name: str, model_id: str) -> str:
    """Produces a clean, unambiguous short model name avoiding 'Phase' collision."""
    lower_id = (model_id or "").lower()
    lower_name = (display_name or "").lower()
    if "phase7" in lower_id or "phase 7" in lower_name:
        return "Phase 7 MultiScale"
    if "phase10a" in lower_id or "phase 10a" in lower_name:
        return "Phase 10A MultiScale"
    if "densenet121" in lower_id or "densenet121" in lower_name:
        return "DenseNet121 NIH"
    if "blur_augmented" in lower_id or "blur-augmented" in lower_name:
        return "Blur-Aug ResNet18"
    if "original_resnet18" in lower_id or "original resnet" in lower_name:
        return "Original ResNet18"
    return display_name or model_id


class ConsensusEngine:
    """Computes transparent cross-model agreement and validated screening state."""

    def compute_consensus(
        self,
        model_results: Dict[str, OrchestratedModelResult],
        quality_report: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, DiseaseConsensusItem], StudyConsensusSummary]:
        """
        Evaluates all genuinely supported disease classes across succeeded eligible models,
        tracks binary Normal/Abnormal screening results, and determines an honest screening outcome.
        """
        consensus_matrix: Dict[str, DiseaseConsensusItem] = {}
        primary_findings: List[str] = []
        additional_findings: List[str] = []
        disagreements: List[str] = []
        concurrence_negatives: List[str] = []

        # Active multi-label models with valid predictions (exclude failed & binary screeners)
        active_multilabel_models = {
            m_id: res
            for m_id, res in model_results.items()
            if res.status == "SUCCESS"
            and res.predictions
            and getattr(res, "is_consensus_eligible", True)
            and getattr(res, "model_type", "MULTILABEL_DISEASE_CLASSIFIER")
            == "MULTILABEL_DISEASE_CLASSIFIER"
        }

        active_all_models = {
            m_id: res for m_id, res in model_results.items() if res.status == "SUCCESS"
        }

        # Discover only diseases actually supported by active eligible multi-label models
        if active_multilabel_models:
            diseases_to_evaluate = [
                d
                for d in SUPPORTED_DISEASES
                if any(
                    d in res.predictions and res.predictions[d] is not None
                    for res in active_multilabel_models.values()
                )
            ]
        else:
            diseases_to_evaluate = []

        for disease in diseases_to_evaluate:
            meta = DISEASE_METADATA.get(disease, {"severity": "LOW", "description": ""})
            eligible_models: List[str] = []
            positive_models: List[str] = []
            probs: List[float] = []
            contributing: Dict[str, Dict[str, Any]] = {}

            for m_id, res in active_multilabel_models.items():
                if disease not in res.predictions or res.predictions[disease] is None:
                    # Missing predictions must never be counted as negative
                    continue

                pred = res.predictions[disease]
                try:
                    prob = float(pred.probability)
                    thresh = float(pred.threshold)
                except (TypeError, ValueError):
                    continue

                if not (
                    math.isfinite(prob)
                    and math.isfinite(thresh)
                    and 0.0 <= prob <= 1.0
                    and 0.0 <= thresh <= 1.0
                ):
                    continue

                eligible_models.append(m_id)
                is_pos = bool(
                    pred.is_above_threshold
                    if pred.is_above_threshold is not None
                    else (prob >= thresh)
                )
                probs.append(prob)

                if is_pos:
                    positive_models.append(m_id)

                short_label = _short_model_label(res.display_name, m_id)
                cal_margin = round(
                    compute_calibrated_evidence_margin(prob, thresh, m_id, disease),
                    4,
                )
                contributing[m_id] = {
                    "model_id": m_id,
                    "model_name": res.display_name,
                    "short_name": short_label,
                    "architecture": res.architecture,
                    "probability": round(prob, 4),
                    "threshold": round(thresh, 4),
                    "is_positive": is_pos,
                    "margin": round(prob - thresh, 4),
                    "calibrated_margin": cal_margin,
                    "validation_status": res.validation_status,
                    "is_source_validated": res.is_source_validated,
                    "threshold_profile_id": res.threshold_profile_id,
                }

            n_eligible = len(eligible_models)
            n_positive = len(positive_models)

            # Never manufacture a row when 0 eligible models had valid output
            if n_eligible == 0:
                continue

            agreement = round(n_positive / n_eligible, 4)
            mean_p = round(float(np.mean(probs)), 4)

            if agreement >= 0.66:
                status = "PRIMARY_CONSENSUS"
                primary_findings.append(disease)
                sig = meta["severity"]
                names = ", ".join(contributing[m]["short_name"] for m in positive_models)
                summary_text = (
                    f"Multi-Model Finding ({n_positive} of {n_eligible} eligible models): "
                    f"{disease} crossed operating thresholds ({names})."
                )
            elif agreement == 0.0:
                status = "CONCURRENCE_NEGATIVE"
                concurrence_negatives.append(disease)
                sig = "NONE"
                summary_text = (
                    f"Below configured thresholds (0 of {n_eligible} eligible models positive for {disease})."
                )
            else:
                if n_positive >= 1 and any(
                    contributing[m]["probability"] >= 0.60
                    or contributing[m].get("calibrated_margin", 0.0) >= 0.65
                    for m in positive_models
                ):
                    status = "ADDITIONAL_FINDINGS"
                    additional_findings.append(disease)
                    sig = "MODERATE"
                    pos_names = ", ".join(contributing[m]["short_name"] for m in positive_models)
                    summary_text = (
                        f"Model-Positive Finding ({n_positive} of {n_eligible} eligible models): "
                        f"{disease} crossed operating threshold in {pos_names}."
                    )
                else:
                    status = "DISAGREEMENT"
                    disagreements.append(disease)
                    sig = "LOW"
                    pos_names = ", ".join(contributing[m]["short_name"] for m in positive_models)
                    neg_names = ", ".join(
                        contributing[m]["short_name"]
                        for m in eligible_models
                        if m not in positive_models
                    )
                    summary_text = (
                        f"Split Model Finding ({n_positive} of {n_eligible} eligible models): "
                        f"{disease} flagged by {pos_names}; below threshold in {neg_names}."
                    )

            consensus_matrix[disease] = DiseaseConsensusItem(
                disease=disease,
                eligible_models_count=n_eligible,
                positive_models_count=n_positive,
                agreement_score=agreement,
                mean_probability=mean_p,
                consensus_status=status,
                contributing_models=contributing,
                clinical_significance=sig,
                narrative_summary=summary_text,
            )

        # Evaluate Binary Screening Classifiers (ResNet-18 90%-sensitivity rule)
        binary_executed = 0
        binary_succeeded = 0
        binary_failed = 0
        binary_abnormal_votes = 0
        binary_normal_votes = 0
        binary_decisions: Dict[str, Dict[str, Any]] = {}

        for m_id, res in model_results.items():
            is_binary = (
                getattr(res, "model_type", "") == "BINARY_NORMAL_ABNORMAL_CLASSIFIER"
                or m_id in ("original_resnet18", "blur_augmented_resnet18")
            )
            if not is_binary:
                continue

            binary_executed += 1
            if res.status == "SUCCESS" and res.binary_classification:
                cls_val = res.binary_classification.strip().lower()
                if cls_val not in ("normal", "abnormal"):
                    binary_failed += 1
                    binary_decisions[m_id] = {
                        "model_id": m_id,
                        "display_name": res.display_name,
                        "short_name": _short_model_label(res.display_name, m_id),
                        "status": "FAILED",
                        "error": f"Invalid binary classification value: {res.binary_classification}",
                    }
                    continue

                binary_succeeded += 1
                is_abn = cls_val == "abnormal"
                if is_abn:
                    binary_abnormal_votes += 1
                else:
                    binary_normal_votes += 1

                binary_decisions[m_id] = {
                    "model_id": m_id,
                    "display_name": res.display_name,
                    "short_name": _short_model_label(res.display_name, m_id),
                    "architecture": res.architecture,
                    "status": "SUCCESS",
                    "classification": "Abnormal" if is_abn else "Normal",
                    "abnormal_probability": res.binary_probability,
                    "threshold": (res.thresholds or {}).get("Abnormal"),
                    "validation_context": "IN-CXR (90% Sensitivity ROC Operating Point)",
                }
            else:
                binary_failed += 1
                binary_decisions[m_id] = {
                    "model_id": m_id,
                    "display_name": res.display_name,
                    "short_name": _short_model_label(res.display_name, m_id),
                    "status": "FAILED",
                    "error": res.error or "Binary classifier did not return a valid prediction.",
                }

        binary_summary = BinaryScreeningSummary(
            models_executed=binary_executed,
            models_succeeded=binary_succeeded,
            models_failed=binary_failed,
            abnormal_votes=binary_abnormal_votes,
            normal_votes=binary_normal_votes,
            has_abnormal_signal=(binary_abnormal_votes > 0),
            model_decisions=binary_decisions,
        )

        positive_disease_names = primary_findings + additional_findings + disagreements
        quality_blocked = bool(quality_report and quality_report.get("can_proceed") is False)

        # Documented & validated overall screening decision logic (States A, B, C)
        binary_abnormal_without_disease_match = False
        findings_notice: Optional[str] = None

        if quality_blocked:
            screening_status = "inconclusive"
            screening_headline = "Screening result inconclusive"
            screening_supporting_text = (
                "The available model outputs were insufficient to produce a reliable screening summary."
            )
            decision_source = "image_quality_gate_rejection"
            decision_basis = quality_report.get("rejection_reason") or (
                "Image failed pre-inference quality criteria."
            )
            overall_status = "INCONCLUSIVE: Image Quality Insufficient"
        elif len(consensus_matrix) == 0 and binary_abnormal_votes == 0:
            screening_status = "inconclusive"
            screening_headline = "Screening result inconclusive"
            screening_supporting_text = (
                "The available model outputs were insufficient to produce a reliable screening summary."
            )
            decision_source = "insufficient_model_outputs"
            decision_basis = (
                "No consensus-eligible pathology model returned valid evaluated predictions."
            )
            overall_status = "INCONCLUSIVE: Insufficient Model Outputs"
        elif len(positive_disease_names) > 0 or binary_abnormal_votes > 0:
            screening_status = "abnormal"
            screening_headline = "Abnormal pattern detected"
            screening_supporting_text = (
                "The AI screening system identified one or more abnormal patterns that require further interpretation."
            )
            if len(positive_disease_names) > 0 and binary_abnormal_votes > 0:
                decision_source = "validated_multilabel_and_binary_thresholds"
                decision_basis = (
                    f"{len(positive_disease_names)} supported condition(s) and "
                    f"{binary_abnormal_votes}/{binary_succeeded} binary screener(s) crossed configured thresholds."
                )
            elif len(positive_disease_names) > 0:
                decision_source = "validated_multilabel_disease_thresholds"
                decision_basis = (
                    f"{len(positive_disease_names)} supported condition(s) crossed configured operating thresholds."
                )
            else:
                decision_source = "validated_binary_normal_abnormal_threshold"
                decision_basis = (
                    f"{binary_abnormal_votes}/{binary_succeeded} binary Normal/Abnormal screener(s) crossed "
                    f"calibrated 90%-sensitivity thresholds without a specific supported disease match."
                )
                binary_abnormal_without_disease_match = True
                findings_notice = (
                    "Abnormal screening signal detected, but no specific supported disease finding crossed its configured threshold."
                )

            if primary_findings:
                overall_status = f"ABNORMAL: {len(primary_findings)} Multi-Model Finding(s) Detected"
            elif positive_disease_names:
                overall_status = f"ABNORMAL: {len(positive_disease_names)} Threshold-Positive Finding(s) Detected"
            else:
                overall_status = "ABNORMAL: Binary Screening Signal Without Specific Supported Disease Match"
        else:
            screening_status = "no_abnormal_pattern"
            screening_headline = "No high-confidence abnormal pattern detected"
            screening_supporting_text = (
                "The evaluated screening models did not identify a supported finding above their configured decision thresholds."
            )
            decision_source = (
                "validated_multilabel_and_binary_thresholds"
                if binary_succeeded > 0
                else "validated_multilabel_disease_thresholds"
            )
            decision_basis = (
                f"0 of {len(consensus_matrix)} evaluated disease(s) and 0 of {binary_succeeded} binary screener(s) "
                f"crossed configured thresholds."
            )
            findings_notice = "No high-confidence supported disease finding detected"
            overall_status = "NO_HIGH_CONFIDENCE_ABNORMAL_PATTERN"

        # Generate clear Patient-Friendly Summary (never claims radiographic normalcy)
        if screening_status == "inconclusive":
            patient_narrative = (
                "The automated screening system could not produce a reliable summary because model outputs "
                "or image quality requirements were incomplete. Please consult your physician or retry with a clear frontal radiograph."
            )
        elif screening_status == "abnormal":
            if positive_disease_names:
                patient_narrative = (
                    f"The AI screening system flagged patterns consistent with {', '.join(positive_disease_names)}. "
                    "These screening signals are not a medical diagnosis and should be reviewed promptly with a qualified clinician."
                )
            else:
                patient_narrative = (
                    "The general abnormality screening models flagged an atypical visual pattern, though none of the "
                    "six individually modeled lung conditions crossed their specific threshold. A qualified physician "
                    "should review the complete chest X-ray."
                )
        else:
            patient_narrative = (
                "The evaluated AI screening models did not flag any of the six supported conditions above their "
                "configured thresholds. This does not rule out conditions outside the system's scope or guarantee "
                "a normal examination; follow up with a licensed clinician as appropriate."
            )

        # Generate Doctor / Researcher Technical Narrative
        eval_count = len(consensus_matrix)
        cleared_text = (
            f"{len(concurrence_negatives)}/{eval_count} evaluated pathologies below threshold"
            if eval_count > 0
            else "0 evaluated pathologies"
        )
        doctor_narrative = (
            f"MULTI-MODEL SCREENING SUMMARY\n"
            f"Screening Status: {screening_headline} ({screening_status})\n"
            f"Decision Policy Source: {decision_source}\n"
            f"Active Models Succeeded: {len(active_all_models)} | Multi-Label Evaluated Conditions: {eval_count}\n"
            f"Multi-Model Consensus Positives: {', '.join(primary_findings) if primary_findings else 'None'}\n"
            f"Single-Model / Split Positives: {', '.join(additional_findings + disagreements) if (additional_findings or disagreements) else 'None'}\n"
            f"Below Configured Thresholds: {cleared_text}\n"
            f"Binary ResNet-18 Normal/Abnormal: {binary_abnormal_votes}/{binary_succeeded} Abnormal"
        )

        summary = StudyConsensusSummary(
            screening_status=screening_status,
            screening_headline=screening_headline,
            screening_supporting_text=screening_supporting_text,
            screening_decision_source=decision_source,
            screening_decision_basis=decision_basis,
            findings_notice=findings_notice,
            binary_abnormal_without_disease_match=binary_abnormal_without_disease_match,
            binary_screening_summary=binary_summary,
            primary_consensus_findings=primary_findings,
            additional_findings=additional_findings,
            disagreements=disagreements,
            concurrence_negatives=concurrence_negatives,
            normal_study_probability=None,
            overall_clinical_status=overall_status,
            patient_friendly_summary=patient_narrative,
            doctor_technical_summary=doctor_narrative,
        )

        return consensus_matrix, summary

    def _item_ranking_confidence(self, item: DiseaseConsensusItem) -> float:
        """Computes scale-aligned calibrated evidence confidence across contributing models."""
        if item.contributing_models:
            margins: List[float] = []
            for m_id, entry in item.contributing_models.items():
                if not isinstance(entry, dict):
                    continue
                if "calibrated_margin" in entry and entry["calibrated_margin"] is not None:
                    try:
                        margins.append(float(entry["calibrated_margin"]))
                        continue
                    except (TypeError, ValueError):
                        pass
                p_val = entry.get("probability")
                t_val = entry.get("threshold")
                if p_val is not None and t_val is not None:
                    try:
                        margins.append(
                            compute_calibrated_evidence_margin(
                                float(p_val),
                                float(t_val),
                                str(entry.get("model_id") or m_id),
                                item.disease,
                            )
                        )
                    except (TypeError, ValueError):
                        pass
            if margins:
                return float(np.mean(margins))
        return float(item.mean_probability)

    def build_evaluated_findings(
        self,
        consensus_matrix: Dict[str, DiseaseConsensusItem],
    ) -> List[EvaluatedFindingItem]:
        """
        Builds ordered positive detected screening findings ONLY for diseases that
        crossed their configured operating thresholds in >= 1 eligible successful model.
        """
        positive_items = [
            item
            for item in consensus_matrix.values()
            if item.positive_models_count >= 1
        ]
        # Order: highest agreement ratio, then highest positive count,
        # then scale-aligned calibrated log-likelihood margin across architectures
        # (resolves uncalibrated weighted-BCE probability scale mismatch between
        # Phase 7, Phase 10A, and DenseNet121), then raw mean_probability, then canonical order.
        positive_items.sort(
            key=lambda it: (
                -it.agreement_score,
                -it.positive_models_count,
                -self._item_ranking_confidence(it),
                -it.mean_probability,
                SUPPORTED_DISEASES.index(it.disease)
                if it.disease in SUPPORTED_DISEASES
                else 99,
            )
        )

        findings: List[EvaluatedFindingItem] = []
        for item in positive_items:
            expl = get_disease_explanation(item.disease)
            is_multi = item.positive_models_count >= 2
            findings.append(
                EvaluatedFindingItem(
                    disease=item.disease,
                    decision="positive",
                    finding_tier="multi_model_agreement" if is_multi else "single_model_flag",
                    status_label="AI Finding" if is_multi else "Model-positive",
                    positive_votes=item.positive_models_count,
                    eligible_successful_models=item.eligible_models_count,
                    agreement_ratio=item.agreement_score,
                    agreement_text=f"{item.positive_models_count} of {item.eligible_models_count} eligible models",
                    explanation_key=expl["explanation_key"],
                    contributing_models=item.contributing_models,
                )
            )
        return findings


consensus_engine = ConsensusEngine()
