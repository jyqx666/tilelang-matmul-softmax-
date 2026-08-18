"""Validation helpers for the two-GPU benchmark."""

from __future__ import annotations

from typing import Sequence

import torch


def validate_cuda_devices(device_ids: Sequence[int]) -> None:
    """Fail early when the requested CUDA devices are not available."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device_count = torch.cuda.device_count()
    missing = [device_id for device_id in device_ids if device_id < 0 or device_id >= device_count]
    if missing:
        raise ValueError(
            f"requested CUDA devices {missing} are unavailable; detected device count: {device_count}"
        )
