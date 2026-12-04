"""Exceptions raised by the NeuLab SDK.

Every HTTP failure is an :class:`APIError` subclass chosen by status code, carrying the server's
machine-readable ``error_code`` (for example ``API_KEY_SCOPE_MISSING``) and ``detail``::

    try:
        client.training.create(lab, name="x", spec=spec)
    except neulab.PermissionDeniedError as e:
        print(e.error_code, e.detail)
"""

from __future__ import annotations

from typing import Any, Optional

_HINTS = {
    "INVALID_API_KEY": "check the key, or run `neulab configure`",
    "API_KEY_REVOKED": "create or rotate a key in the dashboard: Account & billing → Developer API",
    "API_KEY_EXPIRED": "create or rotate a key in the dashboard: Account & billing → Developer API",
    "API_KEY_SCOPE_MISSING": "create a key with this scope",
    "API_KEY_PROJECT_FORBIDDEN": "the key is restricted to other projects",
    "API_KEY_ROUTE_FORBIDDEN": "this operation is only available in the dashboard",
    "SESSION_REQUIRED": "this operation is only available in the dashboard",
}


class NeuLabError(RuntimeError):
    """Base class of every SDK error. ``status_code`` is 0 when no HTTP response was received."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"HTTP {status_code}: {message}" if status_code else message)
        self.status_code = status_code
        self.message = message


class APIError(NeuLabError):
    """The API answered with a non-2xx status."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        *,
        error_code: Optional[str] = None,
        method: str = "",
        path: str = "",
        body: Any = None,
        request_id: Optional[str] = None,
    ):
        self.error_code = error_code
        self.detail = detail
        self.method = method
        self.path = path
        self.body = body
        self.request_id = request_id
        self.hint = _HINTS.get(error_code or "")
        where = f"{method} {path}: " if method else ""
        label = error_code or _STATUS_TEXT.get(status_code, "error")
        message = f"{where}{status_code} {label}: {detail}" + (f" ({self.hint})" if self.hint else "")
        super().__init__(status_code, message)
        self.args = (message,)

    def __str__(self) -> str:
        return self.args[0]


class BadRequestError(APIError):
    """400"""


class AuthenticationError(APIError):
    """401: missing, invalid, revoked or expired API key."""


class PermissionDeniedError(APIError):
    """403: the key lacks a scope, the project is outside its allow-list, or the route is dashboard-only."""


class NotFoundError(APIError):
    """404"""


class ConflictError(APIError):
    """409: for example a deployment that an agent still uses, or a stale revision."""


class UnprocessableEntityError(APIError):
    """422: the request was understood but rejected (validation or a quality gate)."""


class RateLimitError(APIError):
    """429"""


class InternalServerError(APIError):
    """5xx"""


class APIConnectionError(NeuLabError):
    """The API could not be reached."""

    def __init__(self, message: str):
        super().__init__(0, message)


class APITimeoutError(APIConnectionError):
    """The request timed out."""


class WaitTimeoutError(NeuLabError, TimeoutError):
    """A waiter (job, deployment, export, chat run) did not reach a final state in time."""

    def __init__(self, message: str, last: Any = None):
        super().__init__(0, message)
        self.last = last


class OperationFailedError(NeuLabError):
    """A waited-for operation finished in a failed state (training job, deployment, export)."""

    def __init__(self, message: str, result: Any = None):
        super().__init__(0, message)
        self.result = result


class ConfigurationError(NeuLabError):
    """No API key or base URL, or an unsafe configuration (an API key over plain HTTP)."""

    def __init__(self, message: str):
        super().__init__(0, message)


_STATUS_TEXT = {
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    409: "Conflict",
    422: "Unprocessable Entity",
    429: "Too Many Requests",
    500: "Internal Server Error",
    502: "Bad Gateway",
    503: "Service Unavailable",
    504: "Gateway Timeout",
}

_BY_STATUS = {
    400: BadRequestError,
    401: AuthenticationError,
    403: PermissionDeniedError,
    404: NotFoundError,
    409: ConflictError,
    422: UnprocessableEntityError,
    429: RateLimitError,
}


def error_for(status: int) -> type:
    if status >= 500:
        return InternalServerError
    return _BY_STATUS.get(status, APIError)


__all__ = [
    "NeuLabError",
    "APIError",
    "BadRequestError",
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "ConflictError",
    "UnprocessableEntityError",
    "RateLimitError",
    "InternalServerError",
    "APIConnectionError",
    "APITimeoutError",
    "WaitTimeoutError",
    "OperationFailedError",
    "ConfigurationError",
]
