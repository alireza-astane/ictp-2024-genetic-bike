"""Device and dtype selection.

The whole simulator is written with PyTorch tensors, so the same code runs on a
CPU, an NVIDIA GPU (CUDA) or Apple silicon (MPS).  ``"auto"`` picks the best
available accelerator and silently falls back to the CPU.
"""

from __future__ import annotations

import torch

_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
}


def resolve_device(name: str = "auto") -> torch.device:
    """Turn a user string into a :class:`torch.device`.

    ``"cuda"`` is honoured only if CUDA is actually usable; otherwise a
    ``RuntimeError`` explains why, rather than failing deep inside the
    simulation.
    """
    name = (name or "auto").lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available (no NVIDIA driver, or PyTorch was installed without CUDA support)."
        )
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available on this machine.")
    return device


def resolve_dtype(name: str = "float32", device: torch.device | None = None) -> torch.dtype:
    try:
        dtype = _DTYPES[name]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype {name!r}; use one of {sorted(_DTYPES)}") from exc
    if device is not None and device.type == "mps" and dtype == torch.float64:
        raise ValueError("MPS does not support float64")
    return dtype


def describe(device: torch.device) -> str:
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        return f"cuda:{index} ({torch.cuda.get_device_name(index)})"
    return str(device)
