"""Registry and governance guardrails for secondary clinical imaging AI providers."""

from typing import Dict, List

from backend.services.clinical_ai.exceptions import (
    ProviderNotFoundError,
    ProviderPolicyViolationError,
)
from backend.services.clinical_ai.schemas import ClinicalAIProviderMetadata


PROHIBITED_GENERAL_LLM_IDS = {
    "gemini",
    "gemini-api",
    "gemini-pro-vision",
    "gemini-2.0-flash",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "openai-gpt4o",
    "general-llm",
}


class ClinicalProviderRegistry:
    """Maintains sanitized metadata of available and governance-blocked provider profiles."""

    def __init__(self) -> None:
        self._entries: Dict[str, ClinicalAIProviderMetadata] = {
            "disabled": ClinicalAIProviderMetadata(
                provider_id="disabled",
                display_name="Secondary Clinical AI Disabled (Default Safe Mode)",
                provider_type="DISABLED",
                regulatory_status="DISABLED_PENDING_PROVIDER_APPROVAL",
                intended_use="Clinical secondary AI remains disabled until approved SaMD vendor agreement and validation complete.",
                is_clinical_approved=False,
                is_simulated=False,
                model_version="none",
                data_residency="local_only",
                supported_findings=[],
            ),
            "approved_enterprise_cxr": ClinicalAIProviderMetadata(
                provider_id="approved_enterprise_cxr",
                display_name="Enterprise Regulated CXR Adapter (Qure.ai qXR / Lunit / Annalise Compatible)",
                provider_type="APPROVED_CLINICAL_SAMD",
                regulatory_status="REQUIRES_SITE_CDSCO_FDA_CONTRACT_AND_B2B_CREDENTIALS",
                intended_use="Clinical chest X-ray decision support via encrypted HTTPS enterprise endpoint.",
                is_clinical_approved=False,
                is_simulated=False,
                model_version="external_configured",
                data_residency="configured_india_or_on_prem",
                supported_findings=[
                    "cardiomegaly",
                    "edema",
                    "consolidation",
                    "pneumonia",
                    "atelectasis",
                    "pneumothorax",
                    "pleural_effusion",
                    "pulmonary_nodule",
                ],
            ),
            "mock_sandbox_provider": ClinicalAIProviderMetadata(
                provider_id="mock_sandbox_provider",
                display_name="Simulated Clinical AI (Non-Clinical Test Sandbox)",
                provider_type="SIMULATED_MOCK",
                regulatory_status="NON_CLINICAL_SIMULATION_ONLY",
                intended_use="Automated testing and developer sandbox ONLY. Strictly blocked from patient-facing clinical assessments.",
                is_clinical_approved=False,
                is_simulated=True,
                model_version="mock-sim-v1",
                data_residency="local_in_memory_only",
                supported_findings=[
                    "cardiomegaly",
                    "edema",
                    "consolidation",
                    "pneumonia",
                    "atelectasis",
                    "pneumothorax",
                    "pleural_effusion",
                ],
            ),
        }

    def list_providers(self) -> List[ClinicalAIProviderMetadata]:
        return list(self._entries.values())

    def get_metadata(self, provider_id: str) -> ClinicalAIProviderMetadata:
        normalized = (provider_id or "").strip().lower()
        if normalized in PROHIBITED_GENERAL_LLM_IDS or "gemini" in normalized:
            raise ProviderPolicyViolationError(
                f"Provider '{provider_id}' is a general generative model prohibited for clinical X-ray interpretation.",
                provider_id=provider_id,
            )
        if normalized not in self._entries:
            raise ProviderNotFoundError(provider_id)
        return self._entries[normalized]


provider_registry = ClinicalProviderRegistry()
