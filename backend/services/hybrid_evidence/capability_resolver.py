"""
Disease-specific ML capability resolver for the Hybrid Evidence Engine.

Enforces strict eligibility before any comparison occurs:
- Binary Normal/Abnormal ResNet-18 models never vote on individual diseases.
- Failed models are excluded, not counted as negative.
- Models without a verified classification head or threshold for the disease are excluded.
"""

import math
from typing import Any, Dict, List, Tuple

from backend.app.core.model_registry import EXPECTED_6_DISEASES
from backend.app.schemas.xray import OrchestratedModelResult
from backend.services.hybrid_evidence.schemas import MLEvidenceRecord

ML_CANONICAL_FINDING_IDS: Dict[str, str] = {
    "Cardiomegaly": "cardiomegaly",
    "Edema": "edema",
    "Consolidation": "consolidation",
    "Pneumonia": "pneumonia",
    "Atelectasis": "atelectasis",
    "Pneumothorax": "pneumothorax",
}

CANONICAL_ID_TO_DISPLAY: Dict[str, str] = {v: k for k, v in ML_CANONICAL_FINDING_IDS.items()}


class CapabilityResolver:
    """Resolves disease-specific ML model eligibility and unmodified score provenance."""

    def resolve_for_disease(
        self,
        display_disease: str,
        model_results: Dict[str, OrchestratedModelResult],
    ) -> MLEvidenceRecord:
        finding_id = ML_CANONICAL_FINDING_IDS.get(display_disease, display_disease.lower())
        eligible_models: List[str] = []
        positive_models: List[str] = []
        negative_models: List[str] = []
        excluded_models: Dict[str, str] = {}
        raw_probabilities: Dict[str, float] = {}
        applied_thresholds: Dict[str, float] = {}
        threshold_profile_ids: Dict[str, str] = {}
        checkpoint_hashes: Dict[str, str] = {}
        calibration_status: Dict[str, str] = {}
        source_validation_status: Dict[str, str] = {}

        if display_disease not in EXPECTED_6_DISEASES:
            for m_id in model_results:
                excluded_models[m_id] = "unsupported_disease_category_outside_verified_6_heads"
            return MLEvidenceRecord(
                finding=finding_id,
                display_name=display_disease,
                status="INCOMPLETE",
                excluded_models=excluded_models,
            )

        for m_id, m_res in model_results.items():
            # Rule 1: Binary Normal/Abnormal models NEVER vote on individual diseases
            if (
                getattr(m_res, "model_type", "MULTILABEL_DISEASE_CLASSIFIER")
                == "BINARY_NORMAL_ABNORMAL_CLASSIFIER"
                or not getattr(m_res, "is_consensus_eligible", True)
            ):
                excluded_models[m_id] = "binary_normal_abnormal_excluded_from_disease_voting"
                continue

            # Rule 2: Failed models excluded, never counted as negative
            if m_res.status != "SUCCESS":
                excluded_models[m_id] = f"model_execution_{m_res.status.lower()}"
                continue

            # Rule 3: Missing predictions or unsupported head excluded
            preds = m_res.predictions or {}
            supported = getattr(m_res, "supported_diseases", None) or list(preds.keys())
            if display_disease not in supported or display_disease not in preds:
                excluded_models[m_id] = "disease_head_not_supported_by_checkpoint"
                continue

            pred_detail: Any = preds[display_disease]
            prob = (
                pred_detail.get("probability")
                if isinstance(pred_detail, dict)
                else getattr(pred_detail, "probability", None)
            )
            thresh = (
                pred_detail.get("threshold")
                if isinstance(pred_detail, dict)
                else getattr(pred_detail, "threshold", None)
            )

            if (
                prob is None
                or thresh is None
                or not isinstance(prob, (int, float))
                or not isinstance(thresh, (int, float))
                or math.isnan(prob)
                or math.isnan(thresh)
            ):
                excluded_models[m_id] = "invalid_or_missing_probability_or_threshold"
                continue

            # Valid eligible evaluation — preserve original score & metadata unmodified
            eligible_models.append(m_id)
            raw_probabilities[m_id] = float(prob)
            applied_thresholds[m_id] = float(thresh)
            if m_res.threshold_profile_id:
                threshold_profile_ids[m_id] = m_res.threshold_profile_id
            if m_res.checkpoint_sha256:
                checkpoint_hashes[m_id] = m_res.checkpoint_sha256
            if m_res.calibration_status:
                calibration_status[m_id] = m_res.calibration_status
            if m_res.validation_status:
                source_validation_status[m_id] = m_res.validation_status

            is_pos = (
                pred_detail.get("is_above_threshold")
                if isinstance(pred_detail, dict)
                else getattr(pred_detail, "is_above_threshold", None)
            )
            if is_pos is None:
                is_pos = float(prob) >= float(thresh)
            if bool(is_pos):
                positive_models.append(m_id)
            else:
                negative_models.append(m_id)

        if not eligible_models:
            ml_status = "INCOMPLETE"
        elif positive_models:
            ml_status = "POSITIVE"
        else:
            ml_status = "NEGATIVE"

        return MLEvidenceRecord(
            finding=finding_id,
            display_name=display_disease,
            status=ml_status,  # type: ignore[arg-type]
            eligible_models=eligible_models,
            positive_models=positive_models,
            negative_models=negative_models,
            excluded_models=excluded_models,
            raw_probabilities=raw_probabilities,
            applied_thresholds=applied_thresholds,
            threshold_profile_ids=threshold_profile_ids,
            checkpoint_hashes=checkpoint_hashes,
            calibration_status=calibration_status,
            source_validation_status=source_validation_status,
        )

    def extract_binary_screening_audit(
        self,
        model_results: Dict[str, OrchestratedModelResult],
    ) -> Dict[str, Any]:
        """Tracks binary ResNet-18 screening signals cleanly without mixing into disease votes."""
        binary_entries: Dict[str, Any] = {}
        abnormal_count = 0
        succeeded_count = 0

        for m_id, m_res in model_results.items():
            if getattr(m_res, "model_type", "") == "BINARY_NORMAL_ABNORMAL_CLASSIFIER":
                if m_res.status == "SUCCESS" and m_res.binary_classification:
                    succeeded_count += 1
                    if m_res.binary_classification.lower() == "abnormal":
                        abnormal_count += 1
                binary_entries[m_id] = {
                    "status": m_res.status,
                    "classification": m_res.binary_classification,
                    "abnormal_probability": m_res.binary_probability,
                    "threshold": (m_res.thresholds or {}).get("Abnormal"),
                    "checkpoint_sha256": m_res.checkpoint_sha256,
                    "excluded_from_disease_voting": True,
                }

        return {
            "binary_models_succeeded": succeeded_count,
            "binary_abnormal_flags": abnormal_count,
            "models": binary_entries,
        }


capability_resolver = CapabilityResolver()
