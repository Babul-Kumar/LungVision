"""Workstation Authentication & Session Token API."""

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field

from backend.app.core.auth import (
    AuthenticatedUser,
    issue_workstation_token,
    require_authenticated_user,
)

router = APIRouter(prefix="/auth", tags=["Authentication & Authorization"])


class SessionLoginRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=64)
    role: str = Field(default="clinician", description="'patient', 'clinician', 'researcher', or 'admin'")
    ttl_minutes: int = Field(default=240, ge=5, le=1440)


class SessionLoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthenticatedUser


@router.post(
    "/session",
    response_model=SessionLoginResponse,
    status_code=status.HTTP_200_OK,
    summary="Issue Signed Workstation Bearer Token",
)
async def create_workstation_session(body: SessionLoginRequest) -> SessionLoginResponse:
    """Issues an HMAC-SHA256 signed workstation session token for role-based API access."""
    token, user = issue_workstation_token(
        user_id=body.user_id,
        role=body.role,
        ttl_minutes=body.ttl_minutes,
    )
    return SessionLoginResponse(access_token=token, user=user)


@router.get(
    "/me",
    response_model=AuthenticatedUser,
    status_code=status.HTTP_200_OK,
    summary="Inspect Current Authenticated Workstation Identity",
)
async def get_current_session(
    user: AuthenticatedUser = Depends(require_authenticated_user),
) -> AuthenticatedUser:
    return user
