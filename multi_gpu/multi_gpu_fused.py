"""Two-GPU wrapper around the existing fused TileLang kernel."""

from __future__ import annotations

from collections.abc import Sequence

from fused_kernel import fused_gemm_softmax

from .multi_gpu_kernel import MultiGpuRunner, RowShard


def make_multi_gpu_fused(
    shards: Sequence[RowShard],
    N: int,
    K: int,
    *,
    block_m: int = 32,
    block_k: int = 32,
    threads: int = 128,
    num_stages: int = 3,
) -> MultiGpuRunner:
    """Build the fused kernel separately in every destination device context."""

    def build(M: int, shard_N: int, shard_K: int):
        return fused_gemm_softmax(
            M,
            shard_N,
            shard_K,
            block_M=block_m,
            block_K=block_k,
            threads=threads,
            num_stages=num_stages,
        )

    return MultiGpuRunner(shards, N, K, build)
