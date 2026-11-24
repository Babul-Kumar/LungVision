"""
Enterprise approved medical-imaging SaMD HTTPS adapter.

Designed for regulated clinical CXR APIs (e.g., Qure.ai qXR, Lunit INSIGHT CXR, Annalise CXR)
once organizational contracts, CDSCO/FDA/CE verification, and DPDP/HIPAA DPA/BAA are active.
Refuses execution cleanly whenever disabled, unapproved, or missing backend credentials.
"""

import asyncio
import time
import uuid
from typing import Any, Dict, List, Optional
import httpx

from backend.services.clinical_ai.base import ClinicalImagingProvider
from backend.services.clinical_ai.exceptions import (
    ClinicalAIError,
    ProviderAuthError,
    ProviderDisabledError,
    ProviderInvalidResponseError,
    ProviderNotConfiguredError,
    ProviderPolicyViolationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from backend.services.clinical_ai.schemas import (
    ALLOWED_SECONDARY_STATES,
    ClinicalAIAnalysisResult,
    ClinicalAIFindingObservation,
    ClinicalAIProviderMetadata,
    ExaminationContext,
)


class ApprovedEnterpriseClinicalProvider(ClinicalImagingProvider):
    """Async REST client adapter for a regulated clinical CXR AI endpoint."""

    def __init__(
        self,
        provider_id: str = "approved_enterprise_cxr",
        display_name: str = "Approved Clinical CXR AI Provider",
        enabled: bool = False,
        clinical_approved: bool = False,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model_version: str = "unconfigured",
        regulatory_status: str = "PENDING_SITE_VERIFICATION",
        data_residency: str = "UNCONFIGURED",
        timeout_seconds: float = 8.0,
        max_retries: int = 2,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self._provider_id = provider_id
        self._display_name = display_name
        self._enabled = bool(enabled)
        self._clinical_approved = bool(clinical_approved)
        self._api_url = (api_url or "").strip()
        self._api_key = (api_key or "").strip()
        self._model_version = model_version
        self._regulatory_status = regulatory_status
        self._data_residency = data_residency
        self._timeout_seconds = max(0.5, float(timeout_seconds))
        self._max_retries = max(0, min(3, int(max_retries)))
        self._transport = transport

    @property
    def metadata(self) -> ClinicalAIProviderMetadata:
        return ClinicalAIProviderMetadata(
            provider_id=self._provider_id,
            display_name=self._display_name,
            provider_type="APPROVED_CLINICAL_SAMD" if self._enabled else "DISABLED",
            regulatory_status=self._regulatory_status,
            intended_use="Clinical radiology second-reader decision support (non-autonomous).",
            is_clinical_approved=self._clinical_approved,
            is_simulated=False,
            model_version=self._model_version,
            data_residency=self._data_residency,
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
        )

    def _validate_readiness(self) -> None:
        if not self._enabled:
            raise ProviderDisabledError(
                "External clinical AI provider is disabled until institutional approval and credentials are provisioned.",
                provider_id=self._provider_id,
            )
        if not self._clinical_approved:
            raise ProviderPolicyViolationError(
                "Configured external provider has not passed clinical suitability and contractual approval.",
                provider_id=self._provider_id,
            )
        if not self._api_url or not self._api_key:
            raise ProviderNotConfiguredError(
                "Approved clinical AI provider requires HTTPS API URL and backend credential configuration.",
                provider_id=self._provider_id,
            )
        if not (self._api_url.startswith("https://") or "://127.0.0.1" in self._api_url or "://localhost" in self._api_url):
            raise ProviderPolicyViolationError(
                "Clinical AI provider endpoints must use encrypted HTTPS transport.",
                provider_id=self._provider_id,
            )

    def _parse_upstream_payload(
        self,
        payload: Any,
        examination_context: ExaminationContext,
        latency_ms: float,
        attempts: int,
    ) -> ClinicalAIAnalysisResult:
        if not isinstance(payload, dict):
            raise ProviderInvalidResponseError("Provider response root must be a JSON object.", provider_id=self._provider_id)

        raw_findings = payload.get("findings")
        if not isinstance(raw_findings, list):
            raise ProviderInvalidResponseError("Provider response missing required 'findings' list.", provider_id=self._provider_id)

        parsed_findings: List[ClinicalAIFindingObservation] = []
        evaluated_labels: List[str] = []

        for item in raw_findings:
            if not isinstance(item, dict):
                raise ProviderInvalidResponseError("Invalid finding item structure.", provider_id=self._provider_id)
            label = str(item.get("label") or item.get("finding") or "").strip()
            status_val = str(item.get("status") or "").strip().upper()
            if not label or status_val not in ALLOWED_SECONDARY_STATES:
                raise ProviderInvalidResponseError(
                    f"Unsupported secondary finding status '{status_val}' for label '{label}'.",
                    provider_id=self._provider_id,
                )
            evaluated_labels.append(label)
            parsed_findings.append(
                ClinicalAIFindingObservation(
                    raw_label=label,
                    status=status_val,  # type: ignore[arg-type]
                    uncertainty=str(item.get("uncertainty") or "RECORDED"),
                    anatomical_location=item.get("anatomical_location"),
                    provenance={
                        "provider_assessment_ref": item.get("ref_id"),
                        "raw_qualitative_tag": item.get("qualitative_tag"),
                    },
                )
            )

        return ClinicalAIAnalysisResult(
            examination_id=examination_context.examination_id,
            assessment_id=str(payload.get("assessment_id") or f"ext_{uuid.uuid4().hex[:12]}"),
            provider_id=self._provider_id,
            provider_type="APPROVED_CLINICAL_SAMD",
            model_version=str(payload.get("model_version") or self._model_version),
            status="SUCCESS",
            is_simulated=False,
            findings=parsed_findings,
            evaluated_finding_labels=list(payload.get("evaluated_findings") or evaluated_labels),
            uncertainty=str(payload.get("overall_uncertainty") or "RECORDED"),
            latency_ms=latency_ms,
            attempts=attempts,
            provenance={
                "regulatory_status": self._regulatory_status,
                "data_residency": self._data_residency,
                "phi_minimized": True,
                "image_sha256": examination_context.image_sha256,
            },
        )

    async def analyze_image(
        self,
        image: bytes,
        examination_context: ExaminationContext,
    ) -> ClinicalAIAnalysisResult:
        self._validate_readiness()
        started = time.perf_counter()
        attempts = 0
        last_error: Optional[ClinicalAIError] = None

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "X-Examination-Id": examination_context.examination_id,
            "X-Image-SHA256": examination_context.image_sha256,
            "X-Correlation-Id": examination_context.correlation_id or examination_context.examination_id,
        }
        data = {
            "examination_id": examination_context.examination_id,
            "modality": examination_context.modality,
            "view_position": examination_context.view_position or "FRONTAL",
            "image_sha256": examination_context.image_sha256,
        }
        files = {"file": (f"{examination_context.examination_id}.png", image, "image/png")}

        async with httpx.AsyncClient(timeout=self._timeout_seconds, transport=self._transport) as client:
            for attempt in range(self._max_retries + 1):
                attempts = attempt + 1
                try:
                    resp = await client.post(self._api_url, headers=headers, data=data, files=files)
                    if resp.status_code in (401, 403):
                        raise ProviderAuthError(
                            f"Clinical AI provider rejected credentials (HTTP {resp.status_code}).",
                            http_status=resp.status_code,
                            provider_id=self._provider_id,
                        )
                    if resp.status_code == 429:
                        raise ProviderRateLimitError(provider_id=self._provider_id)
                    if resp.status_code >= 500:
                        raise ProviderUnavailableError(
                            f"Clinical AI provider returned server error HTTP {resp.status_code}.",
                            http_status=resp.status_code,
                            provider_id=self._provider_id,
                        )
                    if resp.status_code >= 400:
                        raise ProviderInvalidResponseError(
                            f"Clinical AI provider rejected request (HTTP {resp.status_code}).",
                            provider_id=self._provider_id,
                        )

                    try:
                        payload = resp.json()
                    except Exception as exc:
                        raise ProviderInvalidResponseError(
                            f"Invalid JSON from clinical AI provider: {exc}",
                            provider_id=self._provider_id,
                        ) from exc

                    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    return self._parse_upstream_payload(payload, examination_context, latency_ms, attempts)
                except (httpx.TimeoutException, asyncio.TimeoutError):
                    last_error = ProviderTimeoutError(
                        f"Clinical AI request exceeded {self._timeout_seconds}s timeout.",
                        provider_id=self._provider_id,
                    )
                except httpx.RequestError as exc:
                    last_error = ProviderUnavailableError(
                        f"Clinical AI transport failure: {exc}",
                        provider_id=self._provider_id,
                    )
                except ClinicalAIError as exc:
                    last_error = exc
                    if not exc.retryable:
                        raise

                if attempt < self._max_retries and last_error and last_error.retryable:
                    await asyncio.sleep(0.05 * (2 ** attempt))
                    continue
                if last_error:
                    raise last_error

        raise last_error or ProviderUnavailableError(provider_id=self._provider_id)
