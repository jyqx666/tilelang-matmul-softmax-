"""Two-GPU wrapper around the existing unfused TileLang kernels."""

from __future__ import annotations

from collections.abc import Sequence

from unfused_kernels import unfused_gemm_softmax

from .multi_gpu_kernel import MultiGpuRunner, RowShard


def make_multi_gpu_unfused(
    shards: Sequence[RowShard],
    N: int,
    K: int,
    *,
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 32,
    softmax_block_m: int = 16,
    threads: int = 128,
    num_stages: int = 3,
) -> MultiGpuRunner:
    """Build the two-kernel unfused path on every destination device."""

    def build(M: int, shard_N: int, shard_K: int):
        return unfused_gemm_softmax(
            M,
            shard_N,
            shard_K,
            block_M=min(block_m, M),
            block_N=min(block_n, shard_N),
            block_K=block_k,
            softmax_block_M=min(softmax_block_m, M),
            threads=threads,
            num_stages=num_stages,
        )

    return MultiGpuRunner(shards, N, K, build)
