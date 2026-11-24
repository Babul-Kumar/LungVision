"""Typed exceptions for external and simulated clinical imaging AI providers."""

from typing import Optional


class ClinicalAIError(Exception):
    """Base error raised by clinical AI provider adapters and governance checks."""

    def __init__(
        self,
        message: str,
        error_code: str = "CLINICAL_AI_ERROR",
        retryable: bool = False,
        http_status: Optional[int] = None,
        provider_id: Optional[str] = None,
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.retryable = retryable
        self.http_status = http_status
        self.provider_id = provider_id


class ProviderDisabledError(ClinicalAIError):
    """Raised when secondary clinical AI inference is disabled by configuration or policy."""

    def __init__(self, message: str = "Clinical AI secondary provider is disabled pending approval.", provider_id: Optional[str] = None):
        super().__init__(message=message, error_code="PROVIDER_DISABLED", retryable=False, provider_id=provider_id)


class ProviderNotConfiguredError(ClinicalAIError):
    """Raised when an approved provider lacks required URL or backend credentials."""

    def __init__(self, message: str = "Clinical AI provider endpoint or credentials are not configured.", provider_id: Optional[str] = None):
        super().__init__(message=message, error_code="PROVIDER_NOT_CONFIGURED", retryable=False, provider_id=provider_id)


class ProviderNotFoundError(ClinicalAIError):
    """Raised when a requested provider ID is not registered."""

    def __init__(self, provider_id: str):
        super().__init__(
            message=f"Clinical AI provider '{provider_id}' is not registered.",
            error_code="PROVIDER_NOT_FOUND",
            retryable=False,
            provider_id=provider_id,
        )


class ProviderAuthError(ClinicalAIError):
    """Raised when upstream authentication or authorization fails (401/403)."""

    def __init__(self, message: str = "Clinical AI upstream authentication failed.", http_status: Optional[int] = 401, provider_id: Optional[str] = None):
        super().__init__(message=message, error_code="PROVIDER_AUTH_ERROR", retryable=False, http_status=http_status, provider_id=provider_id)


class ProviderTimeoutError(ClinicalAIError):
    """Raised when upstream inference exceeds configured request timeout."""

    def __init__(self, message: str = "Clinical AI provider request timed out.", provider_id: Optional[str] = None):
        super().__init__(message=message, error_code="PROVIDER_TIMEOUT", retryable=True, http_status=504, provider_id=provider_id)


class ProviderRateLimitError(ClinicalAIError):
    """Raised when upstream rate limit (HTTP 429) rejects requests."""

    def __init__(self, message: str = "Clinical AI provider rate limit exceeded.", provider_id: Optional[str] = None):
        super().__init__(message=message, error_code="PROVIDER_RATE_LIMITED", retryable=True, http_status=429, provider_id=provider_id)


class ProviderUnavailableError(ClinicalAIError):
    """Raised on network/transport outages or upstream 5xx errors."""

    def __init__(self, message: str = "Clinical AI provider service unavailable.", http_status: Optional[int] = 503, provider_id: Optional[str] = None):
        super().__init__(message=message, error_code="PROVIDER_UNAVAILABLE", retryable=True, http_status=http_status, provider_id=provider_id)


class ProviderInvalidResponseError(ClinicalAIError):
    """Raised when a provider returns malformed JSON or unsupported evidence states."""

    def __init__(self, message: str = "Clinical AI provider returned an invalid or unparseable response.", provider_id: Optional[str] = None):
        super().__init__(message=message, error_code="PROVIDER_INVALID_RESPONSE", retryable=False, provider_id=provider_id)


class ProviderPolicyViolationError(ClinicalAIError):
    """Raised when a policy constraint is violated (e.g., mock in clinical mode or banned LLM)."""

    def __init__(self, message: str, provider_id: Optional[str] = None):
        super().__init__(message=message, error_code="PROVIDER_POLICY_VIOLATION", retryable=False, http_status=403, provider_id=provider_id)
