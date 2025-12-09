"""Device selection helpers shared across retrievers."""

from __future__ import annotations

import logging
from typing import Optional

try:  # Torch might not be installed in minimal environments.
    import torch  # type: ignore
except Exception:  # pragma: no cover - defensive guard
    torch = None  # type: ignore


def _is_mps_available() -> bool:
    if torch is None:
        return False
    backends = getattr(torch, "backends", None)
    if backends is None:
        return False
    mps = getattr(backends, "mps", None)
    if mps is None:
        return False
    is_available = getattr(mps, "is_available", None)
    is_built = getattr(mps, "is_built", None)
    try:
        available = bool(is_available()) if callable(is_available) else False
        built = bool(is_built()) if callable(is_built) else False
    except TypeError:
        return False
    return available and built


def resolve_device(preferred: Optional[str] = None, *, logger: Optional[logging.Logger] = None) -> str:
    """Resolve the execution device with graceful fallbacks.

    Parameters
    ----------
    preferred:
        Desired device label (`"cpu"`, `"cuda"`, `"mps"`, or `"auto"`). `None` behaves like `"auto"`.
    logger:
        Optional logger used to surface warnings about fallbacks.
    """

    requested = (preferred or "auto").lower()

    def _log(level: int, message: str) -> None:
        if logger is not None:
            logger.log(level, message)

    if torch is None:
        if requested not in {"cpu", "auto"}:
            _log(logging.WARNING, f"PyTorch not available; falling back to CPU (requested '{requested}').")
        return "cpu"

    available: list[str] = ["cpu"]
    if torch.cuda.is_available():
        available.insert(0, "cuda")
    if _is_mps_available():
        insert_pos = 0 if "cuda" not in available else 1
        available.insert(insert_pos, "mps")

    if requested == "auto":
        chosen = available[0]
        if len(available) > 1:
            _log(logging.INFO, f"Auto-selected device '{chosen}'.")
        return chosen

    if requested in available:
        return requested

    _log(logging.WARNING, f"Requested device '{requested}' unavailable; using '{available[-1]}'.")
    return available[-1]


__all__ = ["resolve_device"]
