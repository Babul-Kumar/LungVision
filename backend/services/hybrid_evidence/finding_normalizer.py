"""
Canonical finding normalizer decoupling verified ML findings from external observations.

Strict rule: Only the 6 verified ML pathologies are mapped into ML comparison slots.
External clinical AI findings (e.g., pleural effusion, pulmonary nodule, fracture) remain
cleanly separated as external unmapped observations and NEVER pollute ML taxonomy.
"""

import re
from typing import Dict, List, Optional, Tuple

from backend.services.clinical_ai.schemas import (
    ClinicalAIAnalysisResult,
    ClinicalAIFindingObservation,
)
from backend.services.hybrid_evidence.capability_resolver import (
    CANONICAL_ID_TO_DISPLAY,
    ML_CANONICAL_FINDING_IDS,
)

CANONICAL_FINDING_METADATA: Dict[str, Dict[str, str]] = {
    "cardiomegaly": {"display_name": "Cardiomegaly", "system": "Cardiovascular"},
    "edema": {"display_name": "Edema", "system": "Pulmonary Vascular"},
    "consolidation": {"display_name": "Consolidation", "system": "Pulmonary Parenchyma"},
    "pneumonia": {"display_name": "Pneumonia", "system": "Infectious Pulmonary"},
    "atelectasis": {"display_name": "Atelectasis", "system": "Pulmonary Volume Loss"},
    "pneumothorax": {"display_name": "Pneumothorax", "system": "Pleural Cavity"},
}

# Controlled synonym map STRICTLY into the 6 verified ML pathologies
CONTROLLED_ML_SYNONYMS: Dict[str, str] = {
    "cardiomegaly": "cardiomegaly",
    "cardiac enlargement": "cardiomegaly",
    "enlarged heart": "cardiomegaly",
    "enlarged cardiomediastinum": "cardiomegaly",
    "edema": "edema",
    "pulmonary edema": "edema",
    "pulmonary congestion": "edema",
    "consolidation": "consolidation",
    "airspace consolidation": "consolidation",
    "alveolar consolidation": "consolidation",
    "pneumonia": "pneumonia",
    "infectious infiltrate": "pneumonia",
    "atelectasis": "atelectasis",
    "lung collapse": "atelectasis",
    "volume loss": "atelectasis",
    "pneumothorax": "pneumothorax",
}


def _slugify(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return cleaned or "unknown_finding"


class FindingNormalizer:
    """Normalizes external clinical AI labels with explicit mapping provenance."""

    def normalize_label(self, raw_label: str) -> Tuple[str, str, bool, str]:
        """
        Returns (canonical_id, display_name, is_ml_supported, mapping_provenance).
        Never forces non-supported diseases into ML taxonomy.
        """
        normalized_key = re.sub(r"[\s_/-]+", " ", raw_label.strip().lower())
        if normalized_key in CONTROLLED_ML_SYNONYMS:
            canon_id = CONTROLLED_ML_SYNONYMS[normalized_key]
            display = CANONICAL_ID_TO_DISPLAY[canon_id]
            provenance = (
                "exact_ml_taxonomy_match"
                if normalized_key == canon_id
                else f"normalized_synonym_to_ml_taxonomy ({raw_label} -> {display})"
            )
            return canon_id, display, True, provenance

        # External observation outside the 6-disease ML heads
        slug = _slugify(raw_label)
        pretty = " ".join(part.capitalize() for part in slug.split("_"))
        return slug, pretty, False, f"external_provider_only_unmapped ({raw_label})"

    def partition_secondary_findings(
        self,
        ai_result: Optional[ClinicalAIAnalysisResult],
    ) -> Tuple[
        Dict[str, Tuple[ClinicalAIFindingObservation, str]],
        List[Tuple[ClinicalAIFindingObservation, str, str, str]],
    ]:
        """
        Partitions secondary AI observations into:
        1. mapped_ml_observations: dict[canonical_id -> (observation, mapping_provenance)]
        2. external_observations: list of (observation, slug, display_name, provenance)
        """
        mapped: Dict[str, Tuple[ClinicalAIFindingObservation, str]] = {}
        external: List[Tuple[ClinicalAIFindingObservation, str, str, str]] = []

        if not ai_result or ai_result.status != "SUCCESS":
            return mapped, external

        for obs in ai_result.findings:
            canon_id, display_name, is_ml, prov = self.normalize_label(obs.raw_label)
            if is_ml:
                # Preserve first or highest-specificity entry deterministically
                if canon_id not in mapped:
                    mapped[canon_id] = (obs, prov)
            else:
                external.append((obs, canon_id, display_name, prov))

        return mapped, external


finding_normalizer = FindingNormalizer()
