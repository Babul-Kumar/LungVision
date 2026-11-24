"""Deterministic non-diagnostic evidence comparison rules (`hybrid_rules_v1`)."""

from typing import Tuple

from backend.services.hybrid_evidence.schemas import HybridComparisonOutcome

UNCERTAIN_SECONDARY_STATES = {"UNCERTAIN", "UNABLE_TO_ASSESS", "NOT_MENTIONED"}


def classify_finding_comparison(
    ml_status: str,
    secondary_status: str,
    secondary_branch_available: bool,
    secondary_evaluates_finding: bool = True,
) -> Tuple[HybridComparisonOutcome, str]:
    """
    Applies the non-negotiable hybrid evidence matrix for a verified ML finding.

    Preserves all evidence streams without averaging scores or declaring a clinical winner.
    """
    ml_valid = ml_status in ("POSITIVE", "NEGATIVE")
    ai_valid = (
        secondary_branch_available
        and secondary_evaluates_finding
        and secondary_status != "UNAVAILABLE"
    )

    if not ml_valid and not ai_valid:
        return (
            "BOTH_UNAVAILABLE",
            "Neither the ML models nor the secondary AI provider produced evaluable evidence for this finding.",
        )

    if ml_valid and not ai_valid:
        return (
            "SECONDARY_AI_UNAVAILABLE_FOR_FINDING",
            (
                "ML pipeline produced valid thresholded evidence, while secondary clinical AI "
                "was disabled, unavailable, failed, or did not evaluate this finding. "
                "Original ML screening output is preserved."
            ),
        )

    if not ml_valid and ai_valid:
        return (
            "ML_EVIDENCE_INCOMPLETE",
            (
                "ML evidence for this finding is incomplete or unavailable, while the secondary AI "
                f"system recorded qualitative state '{secondary_status}'."
            ),
        )

    # Both ML and Secondary AI evaluated this finding
    if ml_status == "POSITIVE":
        if secondary_status == "SUPPORTS":
            return (
                "AGREEMENT",
                (
                    "Both the ML screening pipeline and the secondary AI system support this screening finding. "
                    "Agreement is a screening concurrence indicator and not a confirmed diagnosis."
                ),
            )
        if secondary_status == "DOES_NOT_SUPPORT":
            return (
                "DISAGREEMENT_ML_POSITIVE",
                (
                    "The ML pipeline identifies a positive screening signal, while the secondary AI system "
                    "does not support it. Original ML finding is preserved for clinician review."
                ),
            )
        if secondary_status in UNCERTAIN_SECONDARY_STATES:
            return (
                "ML_POSITIVE_AI_UNCERTAIN",
                (
                    f"The ML pipeline crossed its configured screening threshold, while secondary AI "
                    f"returned '{secondary_status}'. Original ML finding is preserved."
                ),
            )

    if ml_status == "NEGATIVE":
        if secondary_status == "DOES_NOT_SUPPORT":
            return (
                "AGREEMENT_NEGATIVE",
                "Neither the ML pipeline nor the secondary AI system flagged this supported finding.",
            )
        if secondary_status == "SUPPORTS":
            return (
                "DISAGREEMENT_AI_POSITIVE",
                (
                    "Eligible ML models remained below threshold while the secondary AI system "
                    "supports a possible finding. Flagged for independent clinician review."
                ),
            )
        if secondary_status in UNCERTAIN_SECONDARY_STATES:
            return (
                "ML_NEGATIVE_AI_UNCERTAIN",
                (
                    f"Eligible ML models remained below threshold, while secondary AI reported "
                    f"uncertainty ('{secondary_status}')."
                ),
            )

    return (
        "BOTH_UNAVAILABLE",
        "Evidence state could not be classified under hybrid comparison policy.",
    )
