"""Public exception hierarchy for pandora_lfm3_1p7b."""

from __future__ import annotations


class PandoraError(RuntimeError):
    """Base error for LFM3-1.7B SDK operations."""

    _category: str = "internal"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code

    @property
    def category(self) -> str:
        """LM contract v2 error category."""
        return self._category


class InputError(PandoraError, ValueError):
    """Raised when messages, parameters, model files, or context limits are invalid."""

    _category = "input"


InvalidInputError = InputError


class UnsupportedFeatureError(PandoraError, NotImplementedError):
    """Raised when an unsupported capability, runtime option, or modality is explicitly requested."""

    _category = "unsupported"


class ModelPackageError(PandoraError):
    """Raised when the model file cannot be found or accessed."""

    _category = "resource"


class ResourceError(PandoraError):
    """Raised when a native runtime or hardware resource setting cannot be applied."""

    _category = "resource"


class AuthorizationError(PandoraError):
    """Raised when Aidlux LMS authorization fails."""

    _category = "authorization"


class BackendError(PandoraError):
    """Raised when the native PNPU backend reports an execution failure."""

    _category = "backend"


class StateError(PandoraError):
    """Raised when a model, stream, or cache is used in a closed, superseded, or invalid lifecycle state."""

    _category = "closed"


class BusyError(StateError):
    """Raised when a model operation is attempted while another stream is active."""

    _category = "busy"


_STATUS_MAP: dict[int, tuple[type[PandoraError], str | None]] = {
    1: (InputError, None),
    2: (UnsupportedFeatureError, None),
    3: (ModelPackageError, None),
    4: (AuthorizationError, None),
    5: (ResourceError, None),
    6: (BackendError, None),
    7: (StateError, None),
    8: (BusyError, None),
    9: (StateError, None),
    10: (PandoraError, None),
    11: (InputError, "context_length_exceeded"),
}


def raise_for_status(status: int, message: str) -> None:
    if status == 0:
        return
    cls, code = _STATUS_MAP.get(status, (PandoraError, None))
    raise cls(message or f"Native error (status={status})", code=code)
