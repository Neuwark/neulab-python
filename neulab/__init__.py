"""NeuLab Python SDK: traces → datasets → training → models → agents, with an account API key.

from neulab import Neulab
client = Neulab()  # NEULAB_API_KEY + NEULAB_API_URL, or a `neulab configure` profile
"""

from ._client import Neulab
from ._version import __version__
from .client import NeuLabClient  # session-based client kept for existing scripts
from .errors import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    ConfigurationError,
    ConflictError,
    InternalServerError,
    NeuLabError,
    NotFoundError,
    OperationFailedError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
    WaitTimeoutError,
)

__all__ = [
    "Neulab",
    "NeuLabClient",
    "__version__",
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
