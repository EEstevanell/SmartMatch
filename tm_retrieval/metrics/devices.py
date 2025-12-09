"""Helpers for selecting compute devices when scoring metrics."""

from __future__ import annotations

from typing import Optional, Tuple

_VALID_CHOICES = {"auto", "cpu", "cuda", "mps"}


def _torch_cuda_is_available() -> bool:
    try:
        import torch  # type: ignore
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def _torch_mps_is_available() -> bool:
    try:
        import torch  # type: ignore
    except Exception:
        return False
    backends = getattr(torch, "backends", None)
    if backends is None:
        return False
    mps = getattr(backends, "mps", None)
    if mps is None:
        return False
    return bool(mps.is_available())


def _auto_detect_device() -> str:
    if _torch_cuda_is_available():
        return "cuda"
    if _torch_mps_is_available():
        return "mps"
    return "cpu"


def resolve_device(preferred: Optional[str]) -> Tuple[str, bool]:
    """Normalize the requested device and optionally auto-detect accelerators.

    Returns the resolved device ("cpu", "cuda", or "mps") and whether it was
    automatically selected (True) versus explicitly requested (False).
    """

    normalized = preferred.strip().lower() if preferred else "auto"
    if normalized not in _VALID_CHOICES:
        valid = ", ".join(sorted(_VALID_CHOICES))
        raise ValueError(f"Unsupported device '{preferred}'. Choose from: {valid}.")

    if normalized == "auto":
        return _auto_detect_device(), True

    if normalized == "cuda" and not _torch_cuda_is_available():
        raise RuntimeError("Requested CUDA device but no GPU is available.")

    if normalized == "mps" and not _torch_mps_is_available():
        raise RuntimeError("Requested MPS device but no compatible Metal backend is available.")

    return normalized, False
