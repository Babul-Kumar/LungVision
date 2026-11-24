"""Hybrid Evidence synthesis package combining 5-model ML outputs with clinical secondary AI."""

from backend.services.hybrid_evidence.capability_resolver import (
    ML_CANONICAL_FINDING_IDS,
    CapabilityResolver,
    capability_resolver,
)
from backend.services.hybrid_evidence.engine import HybridEvidenceEngine, hybrid_evidence_engine
from backend.services.hybrid_evidence.exceptions import HybridEvidenceError, InvalidPolicyInputError
from backend.services.hybrid_evidence.finding_normalizer import (
    CANONICAL_FINDING_METADATA,
    FindingNormalizer,
    finding_normalizer,
)
from backend.services.hybrid_evidence.rules import classify_finding_comparison
from backend.services.hybrid_evidence.schemas import (
    HYBRID_POLICY_VERSION,
    CanonicalFindingTaxonomyEntry,
    HybridComparisonItem,
    HybridComparisonOutcome,
    HybridEvidenceSynthesis,
    MLEvidenceRecord,
    SecondaryAIEvidenceRecord,
    SecondaryExternalObservation,
)

__all__ = [
    "HYBRID_POLICY_VERSION",
    "ML_CANONICAL_FINDING_IDS",
    "CANONICAL_FINDING_METADATA",
    "CapabilityResolver",
    "capability_resolver",
    "FindingNormalizer",
    "finding_normalizer",
    "classify_finding_comparison",
    "HybridEvidenceEngine",
    "hybrid_evidence_engine",
    "HybridEvidenceError",
    "InvalidPolicyInputError",
    "CanonicalFindingTaxonomyEntry",
    "MLEvidenceRecord",
    "SecondaryAIEvidenceRecord",
    "HybridComparisonItem",
    "SecondaryExternalObservation",
    "HybridEvidenceSynthesis",
    "HybridComparisonOutcome",
]
