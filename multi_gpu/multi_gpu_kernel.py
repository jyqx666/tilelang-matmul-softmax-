"""Common execution primitives for sharding GEMM + Softmax across GPUs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch


TensorPair = tuple[torch.Tensor, torch.Tensor]
KernelRun = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
KernelBuilder = Callable[[int, int, int], KernelRun]
EventPair = tuple[torch.cuda.Event, torch.cuda.Event]


@dataclass(frozen=True)
class RowShard:
    """A contiguous range of output rows assigned to one CUDA device."""

    device_id: int
    row_start: int
    row_end: int

    @property
    def rows(self) -> int:
        return self.row_end - self.row_start


@dataclass(frozen=True)
class ShardInputs:
    """Inputs already resident on the device that owns a row shard."""

    shard: RowShard
    a: torch.Tensor
    b: torch.Tensor


@dataclass(frozen=True)
class DeviceKernel:
    """A kernel compiled and launched in one CUDA device context."""

    shard: RowShard
    run: KernelRun


def make_row_shards(M: int, device_ids: Sequence[int], alignment: int = 1) -> list[RowShard]:
    """Split M rows evenly while preserving the requested row alignment."""

    if M <= 0:
        raise ValueError("M must be positive")
    if len(device_ids) < 2:
        raise ValueError("multi-GPU execution requires at least two devices")
    if len(set(device_ids)) != len(device_ids):
        raise ValueError("device IDs must be unique")
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    if M % alignment:
        raise ValueError(f"M={M} must be divisible by alignment={alignment}")

    aligned_tiles = M // alignment
    if aligned_tiles < len(device_ids):
        raise ValueError("M must provide at least one aligned row tile per device")

    base_tiles, remainder = divmod(aligned_tiles, len(device_ids))
    shards: list[RowShard] = []
    row_start = 0
    for index, device_id in enumerate(device_ids):
        rows = (base_tiles + (1 if index < remainder else 0)) * alignment
        row_end = row_start + rows
        shards.append(RowShard(device_id, row_start, row_end))
        row_start = row_end
    return shards


def prepare_shard_inputs(
    a: torch.Tensor,
    b: torch.Tensor,
    shards: Sequence[RowShard],
) -> tuple[ShardInputs, ...]:
    """Copy each A row shard and one B replica to its destination device once."""

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("A and B must both be rank-2 tensors")
    if a.shape[0] != shards[-1].row_end or a.shape[1] != b.shape[0]:
        raise ValueError("input shapes do not match the row partition")

    prepared: list[ShardInputs] = []
    for shard in shards:
        device = torch.device("cuda", shard.device_id)
        with torch.cuda.device(device):
            a_shard = a[shard.row_start : shard.row_end].to(device).contiguous()
            b_replica = b.to(device).contiguous()
        prepared.append(ShardInputs(shard, a_shard, b_replica))
    synchronize_devices([shard.device_id for shard in shards])
    return tuple(prepared)


def gather_shard_outputs(
    outputs: Sequence[torch.Tensor],
    output_device: int,
) -> torch.Tensor:
    """Copy row shards to one device and restore the original row order."""

    if not outputs:
        raise ValueError("at least one output shard is required")
    destination = torch.device("cuda", output_device)
    with torch.cuda.device(destination):
        return torch.cat([output.to(destination) for output in outputs], dim=0)


def synchronize_devices(device_ids: Sequence[int]) -> None:
    for device_id in device_ids:
        torch.cuda.synchronize(device_id)


class MultiGpuRunner:
    """Compile one shape-specialized kernel per device and launch all shards."""

    def __init__(
        self,
        shards: Sequence[RowShard],
        N: int,
        K: int,
        kernel_builder: KernelBuilder,
    ) -> None:
        self.device_kernels: tuple[DeviceKernel, ...] = tuple(
            self._build_device_kernel(shard, N, K, kernel_builder) for shard in shards
        )

    @staticmethod
    def _build_device_kernel(
        shard: RowShard,
        N: int,
        K: int,
        kernel_builder: KernelBuilder,
    ) -> DeviceKernel:
        with torch.cuda.device(shard.device_id):
            run = kernel_builder(shard.rows, N, K)
        return DeviceKernel(shard, run)

    @property
    def device_ids(self) -> tuple[int, ...]:
        return tuple(item.shard.device_id for item in self.device_kernels)

    def __call__(self, inputs: Sequence[ShardInputs]) -> tuple[torch.Tensor, ...]:
        if len(inputs) != len(self.device_kernels):
            raise ValueError("one input shard is required for every device kernel")

        outputs: list[torch.Tensor] = []
        for device_kernel, shard_inputs in zip(self.device_kernels, inputs):
            if device_kernel.shard != shard_inputs.shard:
                raise ValueError("input shards do not match the compiled device kernels")
            with torch.cuda.device(device_kernel.shard.device_id):
                outputs.append(device_kernel.run(shard_inputs.a, shard_inputs.b))
        return tuple(outputs)

    def profiled_call(
        self,
        inputs: Sequence[ShardInputs],
    ) -> tuple[tuple[torch.Tensor, ...], tuple[EventPair, ...]]:
        """Launch every shard with events adjacent to that device's kernel call."""

        if len(inputs) != len(self.device_kernels):
            raise ValueError("one input shard is required for every device kernel")

        outputs: list[torch.Tensor] = []
        event_pairs: list[EventPair] = []
        for device_kernel, shard_inputs in zip(self.device_kernels, inputs):
            if device_kernel.shard != shard_inputs.shard:
                raise ValueError("input shards do not match the compiled device kernels")
            with torch.cuda.device(device_kernel.shard.device_id):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                outputs.append(device_kernel.run(shard_inputs.a, shard_inputs.b))
                end.record()
            event_pairs.append((start, end))
        return tuple(outputs), tuple(event_pairs)
