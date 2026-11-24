"""Exceptions raised inside the hybrid evidence synthesis and normalization layer."""


class HybridEvidenceError(Exception):
    """Base error for hybrid evidence comparison failures."""

    def __init__(self, message: str, error_code: str = "HYBRID_EVIDENCE_ERROR"):
        super().__init__(message)
        self.message = message
        self.error_code = error_code


class InvalidPolicyInputError(HybridEvidenceError):
    """Raised when evidence inputs violate capability or schema invariants."""

    def __init__(self, message: str):
        super().__init__(message=message, error_code="INVALID_POLICY_INPUT")
