"""Structured domain errors for rigpod."""

from __future__ import annotations

from typing import Any


class RigpodError(Exception):
    """Base error with HTTP status code and machine-readable code."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": {
                "code": self.code,
                "message": self.message,
            }
        }
        if self.details:
            payload["error"]["details"] = self.details
        return payload


class ValidationError(RigpodError):
    status_code = 400
    code = "validation_error"


class NotFoundError(RigpodError):
    status_code = 404
    code = "not_found"


class ConflictError(RigpodError):
    status_code = 409
    code = "conflict"


class InsufficientResourcesError(RigpodError):
    status_code = 409
    code = "insufficient_resources"


class ServiceUnavailableError(RigpodError):
    status_code = 503
    code = "service_unavailable"
