"""
Authentication, role-based authorization, and PHI minimization utilities.

Note: Implementing authentication and encryption does NOT imply regulatory compliance
(HIPAA/DPDP/DISHA); institutional legal and organizational controls remain mandatory.
"""

import hashlib
import hmac
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional, Tuple
import jwt
from fastapi import Depends, Header, status
from pydantic import BaseModel

from backend.app.config import settings
from backend.app.core.errors import LungVisionException

VALID_ROLES = ("patient", "clinician", "researcher", "admin")
CLINICAL_STAFF_ROLES = ("clinician", "researcher", "admin")


class AuthenticatedUser(BaseModel):
    """Verified caller identity extracted from signed workstation bearer token."""

    user_id: str
    role: str
    issued_at: str
    expires_at: str


class AuthRequiredError(LungVisionException):
    """Raised when missing or invalid authentication credentials are supplied."""

    def __init__(self, message: str = "Authentication required to access this clinical endpoint."):
        super().__init__(
            message=message,
            error_code="AUTH_REQUIRED",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )


class InsufficientPermissionsError(LungVisionException):
    """Raised when an authenticated caller lacks required role or resource scope."""

    def __init__(self, message: str = "You do not have permission to perform this action."):
        super().__init__(
            message=message,
            error_code="FORBIDDEN",
            status_code=status.HTTP_403_FORBIDDEN,
        )


def minimize_patient_identifier(raw_patient_id: Optional[str]) -> Optional[str]:
    """One-way keyed HMAC-SHA256 pseudonymization so raw patient identifiers are never stored or sent."""
    if not raw_patient_id or not raw_patient_id.strip():
        return None
    digest = hmac.new(
        settings.HYBRID_PHI_HMAC_SALT.encode("utf-8"),
        raw_patient_id.strip().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"pid_{digest[:24]}"


def issue_workstation_token(
    user_id: str,
    role: str,
    ttl_minutes: int = 240,
) -> Tuple[str, AuthenticatedUser]:
    """Issues a short-lived signed JWT bearer token for workstation authorization."""
    clean_user = (user_id or "").strip()
    clean_role = (role or "").strip().lower()
    if not clean_user:
        raise AuthRequiredError("A non-empty user_id is required.")
    if clean_role not in VALID_ROLES:
        raise InsufficientPermissionsError(f"Role '{role}' is invalid. Allowed: {', '.join(VALID_ROLES)}")

    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=max(5, min(1440, int(ttl_minutes))))
    payload = {
        "sub": clean_user,
        "role": clean_role,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "iss": "lungvision-ai-workstation",
    }
    token = jwt.encode(payload, settings.HYBRID_AUTH_SECRET, algorithm="HS256")
    user = AuthenticatedUser(
        user_id=clean_user,
        role=clean_role,
        issued_at=now.isoformat(),
        expires_at=exp.isoformat(),
    )
    return token, user


def decode_workstation_token(token: str) -> AuthenticatedUser:
    """Verifies JWT signature and expiration (fail-closed)."""
    try:
        decoded = jwt.decode(
            token,
            settings.HYBRID_AUTH_SECRET,
            algorithms=["HS256"],
            issuer="lungvision-ai-workstation",
        )
        sub = str(decoded.get("sub") or "").strip()
        role = str(decoded.get("role") or "").strip().lower()
        if not sub or role not in VALID_ROLES:
            raise AuthRequiredError("Invalid authentication token claims.")
        return AuthenticatedUser(
            user_id=sub,
            role=role,
            issued_at=datetime.fromtimestamp(decoded["iat"], tz=timezone.utc).isoformat(),
            expires_at=datetime.fromtimestamp(decoded["exp"], tz=timezone.utc).isoformat(),
        )
    except AuthRequiredError:
        raise
    except Exception as exc:
        raise AuthRequiredError(f"Invalid or expired workstation bearer token: {exc}") from exc


async def require_authenticated_user(
    authorization: Optional[str] = Header(default=None),
) -> AuthenticatedUser:
    """FastAPI dependency enforcing Bearer token authentication on protected routes."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthRequiredError("Missing Authorization: Bearer <token> header.")
    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise AuthRequiredError("Empty bearer token.")
    return decode_workstation_token(token)


def require_roles(*allowed_roles: str) -> Callable[..., AuthenticatedUser]:
    """Dependency factory enforcing role-based access control (RBAC)."""

    async def _dependency(user: AuthenticatedUser = Depends(require_authenticated_user)) -> AuthenticatedUser:
        if user.role not in allowed_roles:
            raise InsufficientPermissionsError(
                f"Role '{user.role}' cannot access this endpoint. Required: {', '.join(allowed_roles)}."
            )
        return user

    return _dependency


def verify_examination_access(user: AuthenticatedUser, owner_user_id: str) -> None:
    """Enforces examination-level ownership checks: patients can only access their own scans."""
    if user.role in CLINICAL_STAFF_ROLES:
        return
    if user.user_id != owner_user_id:
        raise InsufficientPermissionsError(
            "Access denied: patient role cannot access another user's examination record."
        )
