"""Factory resolving safe clinical AI provider instances from application settings."""

from typing import Optional
import httpx

from backend.services.clinical_ai.base import ClinicalImagingProvider
from backend.services.clinical_ai.exceptions import (
    ProviderDisabledError,
    ProviderNotFoundError,
    ProviderPolicyViolationError,
)
from backend.services.clinical_ai.provider_registry import (
    PROHIBITED_GENERAL_LLM_IDS,
    provider_registry,
)
from backend.services.clinical_ai.providers.approved_provider import (
    ApprovedEnterpriseClinicalProvider,
)
from backend.services.clinical_ai.providers.mock_provider import (
    MockClinicalImagingProvider,
)


class ClinicalProviderFactory:
    """Enforces clinical suitability & sandbox isolation when constructing providers."""

    @staticmethod
    def create(
        provider_id: Optional[str],
        *,
        clinical_ai_enabled: bool = False,
        clinical_ai_approved: bool = False,
        allow_mock: bool = False,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model_version: str = "external_configured",
        data_residency: str = "UNCONFIGURED",
        timeout_seconds: float = 8.0,
        max_retries: int = 2,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> ClinicalImagingProvider:
        target = (provider_id or "disabled").strip().lower()

        if target in PROHIBITED_GENERAL_LLM_IDS or "gemini" in target:
            raise ProviderPolicyViolationError(
                f"General generative model '{target}' is not permitted for clinical chest X-ray interpretation.",
                provider_id=target,
            )

        if target == "disabled":
            raise ProviderDisabledError(
                "Secondary clinical AI provider is disabled by policy pending provider approval and BAA/DPDP sign-off.",
                provider_id="disabled",
            )

        if target == "mock_sandbox_provider":
            if not allow_mock:
                raise ProviderPolicyViolationError(
                    "Simulated mock provider is strictly isolated from clinical workflows unless explicit non-clinical mock opt-in is active.",
                    provider_id=target,
                )
            return MockClinicalImagingProvider(provider_id=target)

        if target == "approved_enterprise_cxr":
            return ApprovedEnterpriseClinicalProvider(
                provider_id=target,
                enabled=clinical_ai_enabled,
                clinical_approved=clinical_ai_approved,
                api_url=api_url,
                api_key=api_key,
                model_version=model_version,
                regulatory_status="APPROVED_SITE_DEPLOYMENT" if clinical_ai_approved else "PENDING_SITE_VERIFICATION",
                data_residency=data_residency,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                transport=transport,
            )

        # Ensure registry lookup fails closed on unknown IDs
        provider_registry.get_metadata(target)
        raise ProviderNotFoundError(target)
