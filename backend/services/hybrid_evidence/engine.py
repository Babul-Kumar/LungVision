"""
Hybrid Evidence Engine synthesizing ML 5-model outputs and secondary clinical AI findings.
"""

from typing import Any, Dict, List, Optional

from backend.app.core.model_registry import EXPECTED_6_DISEASES
from backend.app.schemas.xray import OrchestratedModelResult, XRayOrchestrationResponse
from backend.services.clinical_ai.schemas import ClinicalAIAnalysisResult
from backend.services.hybrid_evidence.capability_resolver import (
    CANONICAL_ID_TO_DISPLAY,
    ML_CANONICAL_FINDING_IDS,
    capability_resolver,
)
from backend.services.hybrid_evidence.finding_normalizer import finding_normalizer
from backend.services.hybrid_evidence.rules import classify_finding_comparison
from backend.services.hybrid_evidence.schemas import (
    HYBRID_POLICY_VERSION,
    BranchExecutionStatus,
    CanonicalFindingTaxonomyEntry,
    ComparisonCompletionStatus,
    HybridComparisonItem,
    HybridEvidenceSynthesis,
    HybridReviewStatus,
    SecondaryAIEvidenceRecord,
    SecondaryExternalObservation,
)

NON_NEGOTIABLE_INVARIANTS: List[str] = [
    "Agreement is not a confirmed diagnosis (clinical_status remains NOT_CONFIRMED).",
    "Disagreement never erases ML or secondary AI evidence.",
    "Binary ResNet-18 Normal/Abnormal models are excluded from individual disease voting.",
    "ML probabilities and qualitative secondary states are never averaged.",
    "Missing or failed secondary AI never flips successful ML screening results.",
    "External unmapped diseases are never forced into the verified 6-disease ML taxonomy.",
]


class HybridEvidenceEngine:
    """Produces an auditable, deterministic comparison between ML and secondary clinical AI."""

    def evaluate(
        self,
        examination_id: str,
        ml_response: Optional[XRayOrchestrationResponse],
        ai_result: Optional[ClinicalAIAnalysisResult],
        *,
        provider_status_summary: Optional[Dict[str, Any]] = None,
        review_completed: bool = False,
    ) -> HybridEvidenceSynthesis:
        model_results: Dict[str, OrchestratedModelResult] = (
            dict(ml_response.model_results) if ml_response and ml_response.model_results else {}
        )

        # Determine branch completion status cleanly
        ml_succeeded_count = sum(1 for m in model_results.values() if m.status == "SUCCESS")
        ml_complete = bool(ml_response is not None and ml_succeeded_count > 0)
        ai_complete = bool(ai_result is not None and ai_result.status == "SUCCESS")

        if ml_complete and ai_complete:
            execution_status: BranchExecutionStatus = "ML_COMPLETE_AI_COMPLETE"
        elif ml_complete and not ai_complete:
            execution_status = "ML_COMPLETE_AI_FAILED"
        elif not ml_complete and ai_complete:
            execution_status = "ML_FAILED_AI_COMPLETE"
        else:
            execution_status = "BOTH_FAILED"

        mapped_ai, external_tuples = finding_normalizer.partition_secondary_findings(ai_result)
        evaluated_ai_labels_lower = {
            finding_normalizer.normalize_label(lbl)[0]
            for lbl in (ai_result.evaluated_finding_labels if ai_result else [])
        }

        comparisons: Dict[str, HybridComparisonItem] = {}
        any_incomplete_comparison = not ai_complete or not ml_complete
        disagreement_or_uncertainty_present = False
        positive_ml_count = 0
        ai_positive_count = 0

        provider_id = (ai_result.provider_id if ai_result else "disabled") or "disabled"
        provider_type = (ai_result.provider_type if ai_result else "DISABLED") or "DISABLED"
        model_version = (ai_result.model_version if ai_result else "none") or "none"
        assessment_id = ai_result.assessment_id if ai_result else None
        is_simulated = bool(ai_result.is_simulated) if ai_result else False

        for display_disease in EXPECTED_6_DISEASES:
            finding_id = ML_CANONICAL_FINDING_IDS[display_disease]
            ml_ev = capability_resolver.resolve_for_disease(display_disease, model_results)
            if ml_ev.status == "POSITIVE":
                positive_ml_count += 1
            if ml_ev.status == "INCOMPLETE":
                any_incomplete_comparison = True

            obs_entry = mapped_ai.get(finding_id)
            ai_evaluates_this = (
                ai_complete
                and (obs_entry is not None or finding_id in evaluated_ai_labels_lower)
            )

            if obs_entry is not None and ai_complete:
                obs, mapping_prov = obs_entry
                ai_status = obs.status
                ai_uncertainty = obs.uncertainty
                sec_support_status = "SUPPORTED"
                ai_prov = dict(obs.provenance or {})
                ai_prov["mapping_provenance"] = mapping_prov
                if ai_status == "SUPPORTS":
                    ai_positive_count += 1
            elif ai_complete and ai_evaluates_this:
                ai_status = "NOT_MENTIONED"
                ai_uncertainty = "RECORDED"
                sec_support_status = "SUPPORTED"
                mapping_prov = "evaluated_panel_not_flagged"
                ai_prov = {"mapping_provenance": mapping_prov}
            else:
                ai_status = "UNAVAILABLE"
                ai_uncertainty = "UNAVAILABLE"
                mapping_prov = "ml_only_taxonomy"
                if provider_type == "DISABLED":
                    sec_support_status = "UNAVAILABLE_DISABLED"
                elif not ai_complete:
                    sec_support_status = "UNAVAILABLE_FAILED"
                else:
                    sec_support_status = "UNREPORTED_BY_PROVIDER"
                ai_prov = {
                    "reason": ai_result.error_message if ai_result else "Secondary provider not active",
                    "error_code": ai_result.error_code if ai_result else "PROVIDER_DISABLED",
                }

            sec_record = SecondaryAIEvidenceRecord(
                finding=finding_id,
                display_name=display_disease,
                status=ai_status,  # type: ignore[arg-type]
                provider_id=provider_id,
                provider_type=provider_type,  # type: ignore[arg-type]
                model_version=model_version,
                assessment_id=assessment_id,
                uncertainty=ai_uncertainty,
                is_simulated=is_simulated,
                provenance=ai_prov,
            )

            comparison_outcome, summary_text = classify_finding_comparison(
                ml_status=ml_ev.status,
                secondary_status=ai_status,
                secondary_branch_available=ai_complete,
                secondary_evaluates_finding=ai_evaluates_this,
            )

            if comparison_outcome in (
                "DISAGREEMENT_ML_POSITIVE",
                "DISAGREEMENT_AI_POSITIVE",
                "ML_POSITIVE_AI_UNCERTAIN",
                "ML_NEGATIVE_AI_UNCERTAIN",
            ):
                disagreement_or_uncertainty_present = True
            if comparison_outcome in (
                "SECONDARY_AI_UNAVAILABLE_FOR_FINDING",
                "ML_EVIDENCE_INCOMPLETE",
                "BOTH_UNAVAILABLE",
            ):
                any_incomplete_comparison = True

            ml_avail = ml_ev.status in ("POSITIVE", "NEGATIVE")
            ai_avail = ai_status != "UNAVAILABLE"
            if ml_avail and ai_avail:
                avail_flag = "BOTH_AVAILABLE"
            elif ml_avail:
                avail_flag = "ML_ONLY"
            elif ai_avail:
                avail_flag = "SECONDARY_AI_ONLY"
            else:
                avail_flag = "NONE_AVAILABLE"

            taxonomy = CanonicalFindingTaxonomyEntry(
                finding_id=finding_id,
                display_name=display_disease,
                ml_support_status="SUPPORTED",
                secondary_ai_support_status=sec_support_status,  # type: ignore[arg-type]
                mapping_provenance=mapping_prov,
                evidence_availability=avail_flag,  # type: ignore[arg-type]
                uncertainty_status=ai_uncertainty,
            )

            comparisons[finding_id] = HybridComparisonItem(
                examination_id=examination_id,
                finding=finding_id,
                display_name=display_disease,
                taxonomy=taxonomy,
                ml_evidence=ml_ev,
                secondary_ai_evidence=sec_record,
                comparison=comparison_outcome,
                clinical_status="NOT_CONFIRMED",
                review_status="COMPLETED" if review_completed else "PENDING",
                interpretation_summary=summary_text,
                policy_version=HYBRID_POLICY_VERSION,
            )

        # Build external unmapped observations without touching ML taxonomy
        external_observations: List[SecondaryExternalObservation] = []
        for obs, slug, display_name, ext_prov in external_tuples:
            if obs.status in ("SUPPORTS", "UNCERTAIN"):
                ai_positive_count += 1
            external_observations.append(
                SecondaryExternalObservation(
                    examination_id=examination_id,
                    finding_id=slug,
                    display_name=display_name,
                    raw_label=obs.raw_label,
                    status=obs.status,
                    provider_id=provider_id,
                    provider_type=provider_type,  # type: ignore[arg-type]
                    model_version=model_version,
                    assessment_id=assessment_id,
                    uncertainty=obs.uncertainty,
                    is_simulated=is_simulated,
                    anatomical_location=obs.anatomical_location,
                    note=(
                        "Reported only by secondary AI outside the verified 6-disease ML panel. "
                        "Remains an unverified observation for clinician correlation."
                    ),
                    provenance={"mapping_provenance": ext_prov, **(obs.provenance or {})},
                )
            )

        comparison_status: ComparisonCompletionStatus = (
            "COMPARISON_COMPLETE" if not any_incomplete_comparison else "COMPARISON_INCOMPLETE"
        )
        review_status: HybridReviewStatus = (
            "REVIEW_COMPLETED" if review_completed else "REVIEW_PENDING"
        )

        # Documented overall status policy (never averages scores or drops binary ML flags)
        ml_binary_audit = capability_resolver.extract_binary_screening_audit(model_results)
        binary_abnormal = ml_binary_audit["binary_abnormal_flags"] > 0

        if not ml_complete:
            if ml_response is not None and ml_response.screening_status == "inconclusive":
                overall_status = "inconclusive"
                overall_headline = ml_response.screening_headline or "Screening result inconclusive"
                overall_basis = (
                    ml_response.screening_decision_basis
                    or "ML screening did not complete cleanly; secondary AI alone cannot finalize screening."
                )
            else:
                overall_status = "inconclusive"
                overall_headline = "Screening result inconclusive"
                overall_basis = (
                    "ML models failed or produced incomplete outputs. "
                    + (
                        "Secondary AI observation preserved separately for manual review."
                        if ai_complete
                        else "Both inference branches failed to complete."
                    )
                )
        else:
            ml_status = ml_response.screening_status if ml_response else "inconclusive"
            if ml_status == "abnormal" or positive_ml_count > 0 or binary_abnormal:
                overall_status = "abnormal"
                overall_headline = "Abnormal pattern detected"
                if ai_complete:
                    overall_basis = (
                        "ML screening identified abnormal pattern(s); secondary AI comparison recorded "
                        f"({disagreement_or_uncertainty_present and 'contains disagreement/uncertainty' or 'concordant/recorded'}). Non-diagnostic."
                    )
                else:
                    overall_basis = (
                        "ML screening identified abnormal pattern(s) with binary/disease thresholds preserved; "
                        "secondary clinical AI unavailable or disabled."
                    )
            elif ai_complete and ai_positive_count > 0:
                # Never overwrite negative ML with fake ML disease, nor suppress secondary AI alert
                overall_status = "abnormal"
                overall_headline = "Abnormal pattern detected"
                overall_basis = (
                    "Eligible ML models remained below disease thresholds, while secondary AI reported "
                    "a potential finding or external observation requiring clinician review."
                )
            else:
                overall_status = "no_abnormal_pattern"
                overall_headline = "No high-confidence abnormal pattern detected"
                overall_basis = (
                    "Verified ML screening models and available secondary evidence identified no "
                    "threshold-crossing abnormalities."
                    if ai_complete
                    else "Verified 5-model ML screening identified no threshold-crossing abnormalities (secondary clinical AI inactive/unavailable)."
                )

        capability_audit = {
            "ml_supported_diseases": list(EXPECTED_6_DISEASES),
            "binary_resnet_excluded_from_disease_voting": True,
            "excluded_14_taxonomy_count": 14 - len(EXPECTED_6_DISEASES),
            "external_unmapped_observations_count": len(external_observations),
            "ml_positive_findings_count": positive_ml_count,
            "secondary_ai_active": ai_complete,
            "is_simulated_secondary": is_simulated,
        }

        return HybridEvidenceSynthesis(
            examination_id=examination_id,
            policy_version=HYBRID_POLICY_VERSION,
            execution_status=execution_status,
            comparison_status=comparison_status,
            review_status=review_status,
            clinical_status="NOT_CONFIRMED",
            provider_status=provider_status_summary
            or {
                "provider_id": provider_id,
                "provider_type": provider_type,
                "status": ai_result.status if ai_result else "DISABLED",
                "is_simulated": is_simulated,
                "error_code": ai_result.error_code if ai_result else "PROVIDER_DISABLED",
                "error_message": ai_result.error_message if ai_result else "Clinical AI disabled pending approval.",
            },
            overall_screening_status=overall_status,  # type: ignore[arg-type]
            overall_screening_headline=overall_headline,
            overall_screening_basis=overall_basis,
            ml_binary_screening=ml_binary_audit,
            comparisons=comparisons,
            external_observations=external_observations,
            capability_audit=capability_audit,
            non_negotiable_invariants_enforced=list(NON_NEGOTIABLE_INVARIANTS),
        )


hybrid_evidence_engine = HybridEvidenceEngine()
