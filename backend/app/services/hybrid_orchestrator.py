"""
Asynchronous Hybrid Inference Orchestrator.

Runs the existing 5-model ML screening pipeline and secondary clinical AI branch independently:
- ML inference NEVER waits indefinitely for secondary AI.
- Secondary AI outage, timeout, malformed payload, or policy block NEVER invalidates ML outputs.
- Preserves full image provenance (hash, format, dimensions, EXIF/DICOM conversion metadata).
- Supports idempotent retries, examination isolation, cancellation, and encrypted audit records.
"""

import asyncio
import hashlib
import io
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from PIL import Image
from starlette.concurrency import run_in_threadpool

from backend.app.config import settings
from backend.app.core.auth import AuthenticatedUser, minimize_patient_identifier
from backend.app.core.logging import logger
from backend.app.schemas.xray import XRayOrchestrationResponse
from backend.app.services.audit_store import hybrid_audit_store
from backend.app.services.model_orchestrator import model_orchestrator
from backend.services.clinical_ai.exceptions import ClinicalAIError, ProviderPolicyViolationError
from backend.services.clinical_ai.provider_factory import ClinicalProviderFactory
from backend.services.clinical_ai.schemas import (
    ClinicalAIAnalysisResult,
    ExaminationContext,
)
from backend.services.hybrid_evidence.engine import hybrid_evidence_engine
from backend.services.hybrid_evidence.schemas import HybridEvidenceSynthesis

PIPELINE_STAGES: List[str] = [
    "EXAMINATION_CREATED",
    "IMAGE_VALIDATED",
    "ML_INFERENCE",
    "CLINICAL_AI_INFERENCE",
    "ML_COMPLETED",
    "AI_COMPLETED",
    "FINDING_NORMALIZATION",
    "EVIDENCE_COMPARISON",
    "POLICY_VALIDATION",
    "SAVE_AUDIT_RECORD",
    "RESULT_AVAILABLE",
]


def _extract_image_provenance_and_sanitized_bytes(
    image_bytes: bytes,
    *,
    filename: str,
    examination_id: str,
) -> Dict[str, Any]:
    """Computes traceable image metadata and prepares PHI-stripped PNG bytes."""
    image_sha256 = hashlib.sha256(image_bytes).hexdigest()
    fmt = "UNKNOWN"
    dimensions = [0, 0]
    color_mode = "UNKNOWN"
    orientation_tag: Optional[int] = None
    exif_present = False
    is_dicom = filename.lower().endswith(".dcm") or (
        len(image_bytes) > 132 and image_bytes[128:132] == b"DICM"
    )

    sanitized_bytes = image_bytes
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = str(img.format or "UNKNOWN")
            dimensions = [int(img.width), int(img.height)]
            color_mode = str(img.mode)
            exif = img.getexif()
            if exif:
                exif_present = True
                if 274 in exif:
                    orientation_tag = int(exif[274])
            # Re-encode stripped RGB copy without EXIF metadata for any external branch
            clean = Image.new(img.mode if img.mode in ("RGB", "L") else "RGB", img.size)
            rgb = img.convert("RGB") if img.mode not in ("RGB", "L") else img
            clean.paste(rgb)
            buf = io.BytesIO()
            clean.save(buf, format="PNG")
            sanitized_bytes = buf.getvalue()
    except Exception as exc:
        logger.warning(f"Image metadata extraction fallback for {examination_id}: {exc}")

    return {
        "examination_id": examination_id,
        "original_filename": filename,
        "original_image_hash": image_sha256,
        "byte_length": len(image_bytes),
        "format": fmt,
        "dimensions": dimensions,
        "color_mode": color_mode,
        "orientation": orientation_tag if orientation_tag is not None else "standard_unrotated",
        "exif_tags_stripped": exif_present,
        "conversion_metadata": {
            "dicom_input": is_dicom,
            "windowing_altered": False,
            "external_transfer_format": "PNG_EXIF_STRIPPED",
        },
        "ml_preprocessing_configuration": {
            "phase7_and_10a": "RGB_224x224_bilinear_imagenet",
            "densenet121_and_resnet18": "RGB_224x224_bilinear_imagenet",
        },
        "_sanitized_external_bytes": sanitized_bytes,
    }


class HybridOrchestratorService:
    """Coordinates independent ML + clinical AI execution with cancellation & idempotency."""

    def __init__(self) -> None:
        self._active_tasks: Dict[str, asyncio.Task[Any]] = {}

    async def _run_secondary_branch(
        self,
        *,
        examination_id: str,
        sanitized_image_bytes: bytes,
        image_provenance: Dict[str, Any],
        patient_ref_hash: Optional[str],
        use_mock_sandbox: bool,
        mock_scenario: Optional[str],
        provider_override: Optional[Any] = None,
    ) -> ClinicalAIAnalysisResult:
        requested_provider_id = (
            "mock_sandbox_provider" if use_mock_sandbox else settings.CLINICAL_AI_PROVIDER
        )
        allow_mock = bool(use_mock_sandbox and settings.CLINICAL_AI_ALLOW_MOCK)
        clinical_mode = not allow_mock

        ctx = ExaminationContext(
            examination_id=examination_id,
            patient_ref_hash=patient_ref_hash,
            modality="DX_CHEST",
            view_position="FRONTAL",
            image_sha256=image_provenance["original_image_hash"],
            image_format=image_provenance["format"],
            image_dimensions=image_provenance["dimensions"],
            clinical_mode=clinical_mode,
            allow_simulated=allow_mock,
            correlation_id=examination_id,
            scenario_hint=mock_scenario,
        )

        # Explicitly reject simulated sandbox invocation when clinical mock opt-in is disabled
        if use_mock_sandbox and not allow_mock and provider_override is None:
            raise_err = ProviderPolicyViolationError(
                "Mock clinical AI sandbox is disabled on this server (CLINICAL_AI_ALLOW_MOCK=false).",
                provider_id="mock_sandbox_provider",
            )
            return ClinicalAIAnalysisResult(
                examination_id=examination_id,
                assessment_id=f"blocked_{uuid.uuid4().hex[:10]}",
                provider_id="mock_sandbox_provider",
                provider_type="SIMULATED_MOCK",
                model_version="mock-sim-v1",
                status="POLICY_BLOCKED",
                is_simulated=True,
                uncertainty="UNAVAILABLE",
                error_code=raise_err.error_code,
                error_message=raise_err.message,
                provenance={"transmitted": False, "reason": "CLINICAL_AI_ALLOW_MOCK=false"},
            )

        try:
            provider = (
                provider_override
                if provider_override is not None
                else ClinicalProviderFactory.create(
                    requested_provider_id,
                    clinical_ai_enabled=settings.CLINICAL_AI_ENABLED,
                    clinical_ai_approved=settings.CLINICAL_AI_APPROVED,
                    allow_mock=allow_mock,
                    api_url=settings.CLINICAL_AI_API_URL,
                    api_key=settings.CLINICAL_AI_API_KEY,
                    model_version=settings.CLINICAL_AI_MODEL_VERSION,
                    data_residency=settings.CLINICAL_AI_DATA_RESIDENCY,
                    timeout_seconds=settings.CLINICAL_AI_TIMEOUT_SECONDS,
                    max_retries=settings.CLINICAL_AI_MAX_RETRIES,
                )
            )
            timeout_cap = max(1.0, float(settings.CLINICAL_AI_TIMEOUT_SECONDS) * 2.0)
            return await asyncio.wait_for(
                provider.analyze_image(sanitized_image_bytes, ctx),
                timeout=timeout_cap,
            )
        except ClinicalAIError as exc:
            status_val = (
                "DISABLED"
                if exc.error_code == "PROVIDER_DISABLED"
                else "POLICY_BLOCKED"
                if exc.error_code == "PROVIDER_POLICY_VIOLATION"
                else "TIMEOUT"
                if exc.error_code == "PROVIDER_TIMEOUT"
                else "FAILED"
            )
            meta_type = (
                "DISABLED"
                if exc.error_code == "PROVIDER_DISABLED"
                else "SIMULATED_MOCK"
                if "mock" in (exc.provider_id or "")
                else "APPROVED_CLINICAL_SAMD"
            )
            return ClinicalAIAnalysisResult(
                examination_id=examination_id,
                assessment_id=f"sec_{uuid.uuid4().hex[:10]}",
                provider_id=exc.provider_id or requested_provider_id,
                provider_type=meta_type,  # type: ignore[arg-type]
                model_version="none",
                status=status_val,  # type: ignore[arg-type]
                is_simulated=(meta_type == "SIMULATED_MOCK"),
                uncertainty="UNAVAILABLE",
                error_code=exc.error_code,
                error_message=exc.message,
                provenance={"transmitted": False, "failure_isolated": True},
            )
        except asyncio.TimeoutError:
            return ClinicalAIAnalysisResult(
                examination_id=examination_id,
                assessment_id=f"to_{uuid.uuid4().hex[:10]}",
                provider_id=requested_provider_id,
                provider_type="APPROVED_CLINICAL_SAMD",
                model_version="none",
                status="TIMEOUT",
                is_simulated=False,
                uncertainty="UNAVAILABLE",
                error_code="PROVIDER_TIMEOUT",
                error_message="Secondary clinical AI branch exceeded outer orchestration timeout.",
                provenance={"transmitted": False, "failure_isolated": True},
            )
        except Exception as exc:
            logger.error(f"Unexpected secondary clinical AI exception ({examination_id}): {exc}", exc_info=True)
            return ClinicalAIAnalysisResult(
                examination_id=examination_id,
                assessment_id=f"err_{uuid.uuid4().hex[:10]}",
                provider_id=requested_provider_id,
                provider_type="APPROVED_CLINICAL_SAMD",
                model_version="none",
                status="FAILED",
                is_simulated=False,
                uncertainty="UNAVAILABLE",
                error_code="PROVIDER_UNEXPECTED_ERROR",
                error_message=str(exc),
                provenance={"transmitted": False, "failure_isolated": True},
            )

    async def execute_examination(
        self,
        *,
        image_bytes: bytes,
        filename: str,
        user: AuthenticatedUser,
        patient_identifier: Optional[str] = None,
        image_source: Optional[str] = "unknown",
        operating_point: Optional[str] = None,
        generate_cam: bool = True,
        cam_target_disease: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        use_mock_sandbox: bool = False,
        mock_scenario: Optional[str] = None,
        provider_override: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Executes both branches independently and persists an encrypted audit record."""
        if idempotency_key:
            cached = hybrid_audit_store.get_by_idempotency_key(idempotency_key, user.user_id)
            if cached:
                payload = dict(cached["payload"])
                payload["idempotent_replay"] = True
                hybrid_audit_store.log_access_event(
                    examination_id=cached["examination_id"],
                    actor_id=user.user_id,
                    actor_role=user.role,
                    action="CREATE_EXAMINATION_IDEMPOTENT_REPLAY",
                    outcome="ALLOWED",
                )
                return payload

        examination_id = f"exam_{uuid.uuid4().hex[:12]}"
        started = time.perf_counter()
        patient_ref_hash = minimize_patient_identifier(patient_identifier)

        prov_raw = _extract_image_provenance_and_sanitized_bytes(
            image_bytes,
            filename=filename,
            examination_id=examination_id,
        )
        sanitized_bytes = prov_raw.pop("_sanitized_external_bytes")
        lifecycle_trace: List[str] = ["EXAMINATION_CREATED", "IMAGE_VALIDATED"]

        # Create initial persisted audit state
        hybrid_audit_store.save_examination(
            examination_id=examination_id,
            owner_user_id=user.user_id,
            patient_ref_hash=patient_ref_hash,
            idempotency_key=idempotency_key,
            image_sha256=prov_raw["original_image_hash"],
            lifecycle_state="ML_INFERENCE",
            execution_status="ML_COMPLETE_AI_FAILED",
            comparison_status="COMPARISON_INCOMPLETE",
            review_status="REVIEW_PENDING",
            payload={
                "examination_id": examination_id,
                "lifecycle_state": "ML_INFERENCE",
                "lifecycle_trace": lifecycle_trace,
                "image_provenance": prov_raw,
            },
        )

        lifecycle_trace.extend(["ML_INFERENCE", "CLINICAL_AI_INFERENCE"])

        async def _ml_branch() -> XRayOrchestrationResponse:
            return await run_in_threadpool(
                model_orchestrator.orchestrate,
                image_bytes,
                image_source=image_source,
                operating_point=operating_point,
                generate_cam=generate_cam,
                cam_target_disease=cam_target_disease,
            )

        async def _ai_branch() -> ClinicalAIAnalysisResult:
            return await self._run_secondary_branch(
                examination_id=examination_id,
                sanitized_image_bytes=sanitized_bytes,
                image_provenance=prov_raw,
                patient_ref_hash=patient_ref_hash,
                use_mock_sandbox=use_mock_sandbox,
                mock_scenario=mock_scenario,
                provider_override=provider_override,
            )

        ml_task = asyncio.create_task(_ml_branch())
        ai_task = asyncio.create_task(_ai_branch())

        try:
            ml_outcome, ai_outcome = await asyncio.gather(
                ml_task, ai_task, return_exceptions=True
            )
        except asyncio.CancelledError:
            ml_task.cancel()
            ai_task.cancel()
            lifecycle_trace.append("CANCELLED")
            hybrid_audit_store.save_examination(
                examination_id=examination_id,
                owner_user_id=user.user_id,
                patient_ref_hash=patient_ref_hash,
                idempotency_key=idempotency_key,
                image_sha256=prov_raw["original_image_hash"],
                lifecycle_state="CANCELLED",
                execution_status="BOTH_FAILED",
                comparison_status="COMPARISON_INCOMPLETE",
                review_status="REVIEW_PENDING",
                payload={
                    "examination_id": examination_id,
                    "lifecycle_state": "CANCELLED",
                    "lifecycle_trace": lifecycle_trace,
                },
            )
            raise

        ml_response: Optional[XRayOrchestrationResponse] = (
            None if isinstance(ml_outcome, BaseException) else ml_outcome
        )
        if isinstance(ml_outcome, BaseException):
            logger.error(f"ML branch failure in hybrid execution {examination_id}: {ml_outcome}")

        if isinstance(ai_outcome, BaseException):
            ai_result = ClinicalAIAnalysisResult(
                examination_id=examination_id,
                assessment_id=f"sec_err_{uuid.uuid4().hex[:8]}",
                provider_id="disabled",
                provider_type="DISABLED",
                model_version="none",
                status="FAILED",
                error_code="BRANCH_EXCEPTION",
                error_message=str(ai_outcome),
                provenance={"transmitted": False},
            )
        else:
            ai_result = ai_outcome

        if ml_response is not None:
            lifecycle_trace.append("ML_COMPLETED")
        if ai_result.status == "SUCCESS":
            lifecycle_trace.append("AI_COMPLETED")

        lifecycle_trace.extend(["FINDING_NORMALIZATION", "EVIDENCE_COMPARISON", "POLICY_VALIDATION"])

        prov_raw["secondary_ai_input_provenance"] = {
            "provider_id": ai_result.provider_id,
            "transmitted": bool(
                ai_result.provider_type == "APPROVED_CLINICAL_SAMD"
                and ai_result.status == "SUCCESS"
            ),
            "is_simulated": ai_result.is_simulated,
            "phi_stripped": True,
        }

        hybrid_synthesis: HybridEvidenceSynthesis = hybrid_evidence_engine.evaluate(
            examination_id=examination_id,
            ml_response=ml_response,
            ai_result=ai_result,
        )

        lifecycle_trace.extend(["SAVE_AUDIT_RECORD", "RESULT_AVAILABLE"])
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)

        result_payload: Dict[str, Any] = {
            "success": True,
            "examination_id": examination_id,
            "idempotent_replay": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "total_hybrid_latency_ms": total_ms,
            "lifecycle_state": "RESULT_AVAILABLE",
            "lifecycle_trace": lifecycle_trace,
            "execution_status": hybrid_synthesis.execution_status,
            "comparison_status": hybrid_synthesis.comparison_status,
            "review_status": hybrid_synthesis.review_status,
            "owner_user_id": user.user_id,
            "patient_ref_hash": patient_ref_hash,
            "image_provenance": prov_raw,
            "ml_orchestration": ml_response.model_dump() if ml_response else None,
            "secondary_ai_result": ai_result.model_dump(),
            "hybrid_evidence": hybrid_synthesis.model_dump(),
        }

        hybrid_audit_store.save_examination(
            examination_id=examination_id,
            owner_user_id=user.user_id,
            patient_ref_hash=patient_ref_hash,
            idempotency_key=idempotency_key,
            image_sha256=prov_raw["original_image_hash"],
            lifecycle_state="RESULT_AVAILABLE",
            execution_status=hybrid_synthesis.execution_status,
            comparison_status=hybrid_synthesis.comparison_status,
            review_status=hybrid_synthesis.review_status,
            payload=result_payload,
        )
        hybrid_audit_store.log_access_event(
            examination_id=examination_id,
            actor_id=user.user_id,
            actor_role=user.role,
            action="CREATE_EXAMINATION",
            outcome="ALLOWED",
        )
        return result_payload

    def start_background_examination(
        self,
        **kwargs: Any,
    ) -> str:
        """Schedules asynchronous background hybrid examination returning immediate tracking ID."""
        exam_id = f"bg_{uuid.uuid4().hex[:12]}"
        user: AuthenticatedUser = kwargs["user"]
        prov = _extract_image_provenance_and_sanitized_bytes(
            kwargs["image_bytes"],
            filename=kwargs["filename"],
            examination_id=exam_id,
        )
        prov.pop("_sanitized_external_bytes", None)
        hybrid_audit_store.save_examination(
            examination_id=exam_id,
            owner_user_id=user.user_id,
            patient_ref_hash=minimize_patient_identifier(kwargs.get("patient_identifier")),
            idempotency_key=kwargs.get("idempotency_key"),
            image_sha256=prov["original_image_hash"],
            lifecycle_state="EXAMINATION_CREATED",
            execution_status="ML_COMPLETE_AI_FAILED",
            comparison_status="COMPARISON_INCOMPLETE",
            review_status="REVIEW_PENDING",
            payload={
                "success": True,
                "examination_id": exam_id,
                "lifecycle_state": "EXAMINATION_CREATED",
                "lifecycle_trace": ["EXAMINATION_CREATED"],
                "image_provenance": prov,
            },
        )

        async def _runner() -> None:
            try:
                res = await self.execute_examination(**kwargs)
                res_copy = dict(res)
                res_copy["examination_id"] = exam_id
                hybrid_audit_store.save_examination(
                    examination_id=exam_id,
                    owner_user_id=user.user_id,
                    patient_ref_hash=res_copy.get("patient_ref_hash"),
                    idempotency_key=kwargs.get("idempotency_key"),
                    image_sha256=prov["original_image_hash"],
                    lifecycle_state="RESULT_AVAILABLE",
                    execution_status=res_copy["execution_status"],
                    comparison_status=res_copy["comparison_status"],
                    review_status=res_copy["review_status"],
                    payload=res_copy,
                )
            except asyncio.CancelledError:
                logger.info(f"Background examination {exam_id} cancelled cleanly.")
            finally:
                self._active_tasks.pop(exam_id, None)

        task = asyncio.create_task(_runner())
        self._active_tasks[exam_id] = task
        return exam_id

    def cancel_examination(self, examination_id: str) -> bool:
        task = self._active_tasks.get(examination_id)
        if task and not task.done():
            task.cancel()
            return True
        return False


hybrid_orchestrator = HybridOrchestratorService()
