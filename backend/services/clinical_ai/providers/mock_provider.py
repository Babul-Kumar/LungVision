"""
Development & automated testing simulated provider.

Strictly prohibited from producing patient-facing clinical assessments.
All outputs are clearly labeled simulated test data (`is_simulated=True`) and rejected
with ProviderPolicyViolationError unless `examination_context.allow_simulated=True`.
"""

import asyncio
import time
import uuid
from typing import Dict, List

from backend.services.clinical_ai.base import ClinicalImagingProvider
from backend.services.clinical_ai.exceptions import (
    ProviderInvalidResponseError,
    ProviderPolicyViolationError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from backend.services.clinical_ai.schemas import (
    ClinicalAIAnalysisResult,
    ClinicalAIFindingObservation,
    ClinicalAIProviderMetadata,
    ExaminationContext,
)


SIMULATED_EVALUATED_PANEL: List[str] = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
]


class MockClinicalImagingProvider(ClinicalImagingProvider):
    """Deterministic simulated secondary provider strictly restricted to test/sandbox contexts."""

    def __init__(self, provider_id: str = "mock_sandbox_provider"):
        self._provider_id = provider_id

    @property
    def metadata(self) -> ClinicalAIProviderMetadata:
        return ClinicalAIProviderMetadata(
            provider_id=self._provider_id,
            display_name="Simulated Clinical AI (Non-Clinical Test Sandbox)",
            provider_type="SIMULATED_MOCK",
            regulatory_status="NON_CLINICAL_SIMULATION_ONLY",
            intended_use="Automated testing and UI verification ONLY. Never for patient clinical decisions.",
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
        )

    async def analyze_image(
        self,
        image: bytes,
        examination_context: ExaminationContext,
    ) -> ClinicalAIAnalysisResult:
        if examination_context.clinical_mode or not examination_context.allow_simulated:
            raise ProviderPolicyViolationError(
                "Simulated MockClinicalImagingProvider cannot execute in clinical patient-facing mode.",
                provider_id=self._provider_id,
            )

        started = time.perf_counter()
        scenario = (examination_context.scenario_hint or "agreement").strip().lower()

        if scenario == "timeout":
            await asyncio.sleep(0.01)
            raise ProviderTimeoutError("Simulated provider timeout for resilience test.", provider_id=self._provider_id)
        if scenario == "unavailable":
            raise ProviderUnavailableError("Simulated provider outage for fault-isolation test.", provider_id=self._provider_id)
        if scenario == "invalid_response":
            raise ProviderInvalidResponseError("Simulated malformed upstream response.", provider_id=self._provider_id)

        scenarios: Dict[str, List[ClinicalAIFindingObservation]] = {
            "agreement": [
                ClinicalAIFindingObservation(raw_label="Cardiomegaly", status="SUPPORTS", uncertainty="MODERATE"),
                ClinicalAIFindingObservation(raw_label="Edema", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
                ClinicalAIFindingObservation(raw_label="Consolidation", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
                ClinicalAIFindingObservation(raw_label="Pneumonia", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
                ClinicalAIFindingObservation(raw_label="Atelectasis", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
                ClinicalAIFindingObservation(raw_label="Pneumothorax", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
            ],
            "disagreement_ml_positive": [
                ClinicalAIFindingObservation(raw_label="Cardiomegaly", status="DOES_NOT_SUPPORT", uncertainty="MODERATE"),
                ClinicalAIFindingObservation(raw_label="Consolidation", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
                ClinicalAIFindingObservation(raw_label="Edema", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
                ClinicalAIFindingObservation(raw_label="Pneumonia", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
                ClinicalAIFindingObservation(raw_label="Atelectasis", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
                ClinicalAIFindingObservation(raw_label="Pneumothorax", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
            ],
            "disagreement_ai_positive": [
                ClinicalAIFindingObservation(raw_label="Consolidation", status="SUPPORTS", uncertainty="MODERATE"),
                ClinicalAIFindingObservation(raw_label="Edema", status="SUPPORTS", uncertainty="MODERATE"),
                ClinicalAIFindingObservation(raw_label="Cardiomegaly", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
            ],
            "ai_external_only": [
                ClinicalAIFindingObservation(
                    raw_label="Pleural Effusion",
                    status="SUPPORTS",
                    uncertainty="MODERATE",
                    anatomical_location="Right costophrenic angle",
                ),
                ClinicalAIFindingObservation(raw_label="Cardiomegaly", status="UNCERTAIN", uncertainty="HIGH"),
            ],
            "uncertain": [
                ClinicalAIFindingObservation(raw_label="Cardiomegaly", status="UNCERTAIN", uncertainty="HIGH"),
                ClinicalAIFindingObservation(raw_label="Consolidation", status="UNABLE_TO_ASSESS", uncertainty="HIGH"),
            ],
        }

        observations = scenarios.get(scenario, scenarios["agreement"])
        latency_ms = round((time.perf_counter() - started) * 1000.0 + 1.0, 2)

        return ClinicalAIAnalysisResult(
            examination_id=examination_context.examination_id,
            assessment_id=f"sim_{uuid.uuid4().hex[:12]}",
            provider_id=self._provider_id,
            provider_type="SIMULATED_MOCK",
            model_version="mock-sim-v1",
            status="SUCCESS",
            is_simulated=True,
            findings=observations,
            evaluated_finding_labels=list(SIMULATED_EVALUATED_PANEL),
            uncertainty="SIMULATED",
            latency_ms=latency_ms,
            attempts=1,
            provenance={
                "simulation_warning": "SIMULATED TEST DATA — NOT FOR CLINICAL USE",
                "scenario": scenario,
                "image_sha256": examination_context.image_sha256,
            },
        )
