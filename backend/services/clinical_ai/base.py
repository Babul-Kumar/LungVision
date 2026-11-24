"""Abstract base class for provider-independent clinical medical imaging AI adapters."""

from abc import ABC, abstractmethod
from typing import Any, Dict

from backend.services.clinical_ai.schemas import (
    ClinicalAIAnalysisResult,
    ClinicalAIProviderMetadata,
    ExaminationContext,
)


class ClinicalImagingProvider(ABC):
    """Contract that every clinical secondary imaging AI adapter must satisfy."""

    @property
    @abstractmethod
    def metadata(self) -> ClinicalAIProviderMetadata:
        """Returns non-sensitive provider capabilities and regulatory metadata."""
        raise NotImplementedError

    @abstractmethod
    async def analyze_image(
        self,
        image: bytes,
        examination_context: ExaminationContext,
    ) -> ClinicalAIAnalysisResult:
        """Evaluates a chest radiograph and returns structured qualitative observations."""
        raise NotImplementedError

    async def health_check(self) -> Dict[str, Any]:
        """Reports current provider readiness without leaking credentials."""
        meta = self.metadata
        return {
            "provider_id": meta.provider_id,
            "provider_type": meta.provider_type,
            "is_clinical_approved": meta.is_clinical_approved,
            "is_simulated": meta.is_simulated,
            "regulatory_status": meta.regulatory_status,
        }
