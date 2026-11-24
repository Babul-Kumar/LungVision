"""
Hybrid Clinical AI Evidence & Examination REST API Router.

All endpoints enforce Bearer authentication, role-based authorization,
examination-scoped isolation, PHI minimization, and encrypted audit trails.
"""

from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.app.config import settings
from backend.app.core.auth import (
    CLINICAL_STAFF_ROLES,
    AuthenticatedUser,
    InsufficientPermissionsError,
    require_authenticated_user,
    require_roles,
    verify_examination_access,
)
from backend.app.core.security import validate_image_file
from backend.app.services.audit_store import hybrid_audit_store
from backend.app.services.hybrid_orchestrator import hybrid_orchestrator
from backend.services.clinical_ai.provider_registry import provider_registry

router = APIRouter(prefix="/hybrid", tags=["Hybrid Clinical AI & Evidence Comparison"])


class ClinicianReviewRequest(BaseModel):
    review_notes: Optional[str] = None


@router.get(
    "/providers",
    status_code=status.HTTP_200_OK,
    summary="List Registered Secondary Clinical AI Provider Capabilities",
)
async def list_clinical_ai_providers(
    user: AuthenticatedUser = Depends(require_authenticated_user),
) -> Dict[str, Any]:
    """Returns sanitized capability metadata & active policy state (zero credentials exposed)."""
    return {
        "active_provider_id": settings.CLINICAL_AI_PROVIDER,
        "clinical_ai_enabled": settings.CLINICAL_AI_ENABLED,
        "clinical_ai_approved": settings.CLINICAL_AI_APPROVED,
        "allow_mock_sandbox": settings.CLINICAL_AI_ALLOW_MOCK,
        "timeout_seconds": settings.CLINICAL_AI_TIMEOUT_SECONDS,
        "max_retries": settings.CLINICAL_AI_MAX_RETRIES,
        "viewer_role": user.role,
        "providers": [p.model_dump() for p in provider_registry.list_providers()],
    }


@router.post(
    "/examinations",
    status_code=status.HTTP_200_OK,
    summary="Execute Asynchronous Hybrid ML + Clinical AI Examination",
)
async def create_hybrid_examination(
    file: UploadFile = File(..., description="Frontal chest X-ray image (PNG, JPEG, WebP)"),
    image_source: Optional[str] = Form("unknown"),
    operating_point: Optional[str] = Form(None),
    generate_cam: bool = Form(True),
    cam_target_disease: Optional[str] = Form(None),
    patient_identifier: Optional[str] = Form(None),
    run_in_background: bool = Form(False),
    use_mock_sandbox: bool = Form(False),
    mock_scenario: Optional[str] = Form(None),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_authenticated_user),
):
    """
    Runs 5-model ML screening and secondary clinical AI branch asynchronously with full
    fault isolation, PHI minimization, and encrypted examination persistence.
    """
    if use_mock_sandbox and user.role == "patient":
        raise InsufficientPermissionsError(
            "Patient role cannot invoke simulated mock sandbox scenarios."
        )

    content = await file.read()
    validate_image_file(file, content, settings.MAX_IMAGE_SIZE_BYTES)
    filename = file.filename or "chest_xray.png"

    if run_in_background:
        exam_id = hybrid_orchestrator.start_background_examination(
            image_bytes=content,
            filename=filename,
            user=user,
            patient_identifier=patient_identifier,
            image_source=image_source,
            operating_point=operating_point,
            generate_cam=generate_cam,
            cam_target_disease=cam_target_disease,
            idempotency_key=idempotency_key,
            use_mock_sandbox=use_mock_sandbox,
            mock_scenario=mock_scenario,
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "success": True,
                "examination_id": exam_id,
                "lifecycle_state": "EXAMINATION_CREATED",
                "poll_url": f"/api/v1/hybrid/examinations/{exam_id}",
            },
        )

    return await hybrid_orchestrator.execute_examination(
        image_bytes=content,
        filename=filename,
        user=user,
        patient_identifier=patient_identifier,
        image_source=image_source,
        operating_point=operating_point,
        generate_cam=generate_cam,
        cam_target_disease=cam_target_disease,
        idempotency_key=idempotency_key,
        use_mock_sandbox=use_mock_sandbox,
        mock_scenario=mock_scenario,
    )


@router.get(
    "/examinations/{examination_id}",
    status_code=status.HTTP_200_OK,
    summary="Retrieve Hybrid Examination Result & Provenance",
)
async def get_hybrid_examination(
    examination_id: str,
    user: AuthenticatedUser = Depends(require_authenticated_user),
) -> Dict[str, Any]:
    rec = hybrid_audit_store.get_examination(examination_id)
    try:
        verify_examination_access(user, rec["owner_user_id"])
    except InsufficientPermissionsError:
        hybrid_audit_store.log_access_event(
            examination_id=examination_id,
            actor_id=user.user_id,
            actor_role=user.role,
            action="READ_EXAMINATION",
            outcome="DENIED",
        )
        raise

    hybrid_audit_store.log_access_event(
        examination_id=examination_id,
        actor_id=user.user_id,
        actor_role=user.role,
        action="READ_EXAMINATION",
        outcome="ALLOWED",
    )
    payload = dict(rec["payload"])
    payload["review_status"] = rec["review_status"]
    payload["lifecycle_state"] = rec["lifecycle_state"]
    if user.role in CLINICAL_STAFF_ROLES:
        payload["access_audit_events"] = hybrid_audit_store.get_access_events(examination_id)
    return payload


@router.post(
    "/examinations/{examination_id}/review",
    status_code=status.HTTP_200_OK,
    summary="Record Clinician Review Completion for Hybrid Evidence",
)
async def complete_hybrid_review(
    examination_id: str,
    body: ClinicianReviewRequest,
    user: AuthenticatedUser = Depends(require_roles(*CLINICAL_STAFF_ROLES)),
) -> Dict[str, Any]:
    rec = hybrid_audit_store.mark_review_completed(
        examination_id=examination_id,
        reviewer_id=user.user_id,
        review_notes=body.review_notes,
    )
    hybrid_audit_store.log_access_event(
        examination_id=examination_id,
        actor_id=user.user_id,
        actor_role=user.role,
        action="COMPLETE_CLINICAL_REVIEW",
        outcome="ALLOWED",
    )
    return {
        "success": True,
        "examination_id": examination_id,
        "review_status": rec["review_status"],
        "reviewer_id": rec["reviewer_id"],
        "review_notes": rec["review_notes"],
    }


@router.post(
    "/examinations/{examination_id}/cancel",
    status_code=status.HTTP_200_OK,
    summary="Cancel In-Flight Background Hybrid Examination",
)
async def cancel_hybrid_examination(
    examination_id: str,
    user: AuthenticatedUser = Depends(require_authenticated_user),
) -> Dict[str, Any]:
    rec = hybrid_audit_store.get_examination(examination_id)
    verify_examination_access(user, rec["owner_user_id"])
    cancelled = hybrid_orchestrator.cancel_examination(examination_id)
    hybrid_audit_store.log_access_event(
        examination_id=examination_id,
        actor_id=user.user_id,
        actor_role=user.role,
        action="CANCEL_EXAMINATION",
        outcome="CANCELLED" if cancelled else "NO_ACTIVE_TASK",
    )
    return {
        "success": True,
        "examination_id": examination_id,
        "cancelled": cancelled,
    }


@router.delete(
    "/examinations/{examination_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete Stored Examination Record (Retention / Privacy Erasure)",
)
async def delete_hybrid_examination(
    examination_id: str,
    user: AuthenticatedUser = Depends(require_authenticated_user),
) -> Dict[str, Any]:
    rec = hybrid_audit_store.get_examination(examination_id)
    verify_examination_access(user, rec["owner_user_id"])
    deleted = hybrid_audit_store.delete_examination(examination_id)
    hybrid_audit_store.log_access_event(
        examination_id=examination_id,
        actor_id=user.user_id,
        actor_role=user.role,
        action="DELETE_EXAMINATION",
        outcome="DELETED" if deleted else "NOT_FOUND",
    )
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Examination not found")
    return {"success": True, "examination_id": examination_id, "deleted": True}
