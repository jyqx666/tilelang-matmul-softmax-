"""Shared definitions for splitting GEMM + Softmax work across GPUs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class RowShard:
    """A contiguous range of output rows assigned to one CUDA device."""

    device_id: int
    row_start: int
    row_end: int

    @property
    def rows(self) -> int:
        return self.row_end - self.row_start


def make_row_shards(M: int, device_ids: Sequence[int]) -> list[RowShard]:
    """Split M rows as evenly as possible across the requested devices."""

    if M <= 0:
        raise ValueError("M must be positive")
    if len(device_ids) < 2:
        raise ValueError("multi-GPU execution requires at least two devices")
    if len(set(device_ids)) != len(device_ids):
        raise ValueError("device IDs must be unique")
    if M < len(device_ids):
        raise ValueError("M must be at least the number of devices")

    base_rows, remainder = divmod(M, len(device_ids))
    shards: list[RowShard] = []
    row_start = 0
    for index, device_id in enumerate(device_ids):
        rows = base_rows + (1 if index < remainder else 0)
        row_end = row_start + rows
        shards.append(RowShard(device_id, row_start, row_end))
        row_start = row_end
    return shards
