"""Compare single-GPU and two-GPU GEMM + Softmax implementations."""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from bench_harness import load_best_config, make_inputs, reference_output, validate_output
from fused_kernel import fused_gemm_softmax
from unfused_kernels import unfused_gemm_softmax

from .multi_gpu_fused import make_multi_gpu_fused
from .multi_gpu_kernel import (
    MultiGpuRunner,
    RowShard,
    ShardInputs,
    gather_shard_outputs,
    make_row_shards,
    prepare_shard_inputs,
    synchronize_devices,
)
from .multi_gpu_unfused import make_multi_gpu_unfused


Output = torch.Tensor | tuple[torch.Tensor, ...]
Run = Callable[[], Output]
Gather = Callable[[Output], torch.Tensor]


@dataclass(frozen=True)
class Variant:
    name: str
    devices: tuple[int, ...]
    run: Run
    gather: Gather
    config: str
    matching_single: str


@dataclass(frozen=True)
class Measurement:
    variant: Variant
    compute_latency_ms: float
    end_to_end_latency_ms: float
    max_abs_error: float


def parse_device_ids(value: str) -> list[int]:
    try:
        device_ids = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("device IDs must be comma-separated integers") from error
    if len(device_ids) != 2:
        raise argparse.ArgumentTypeError("this experiment requires exactly two device IDs")
    return device_ids


def validate_cuda_devices(device_ids: Sequence[int]) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if len(set(device_ids)) != len(device_ids):
        raise ValueError("device IDs must be unique")

    device_count = torch.cuda.device_count()
    missing = [device_id for device_id in device_ids if device_id < 0 or device_id >= device_count]
    if missing:
        raise ValueError(
            f"requested CUDA devices {missing} are unavailable; detected device count: {device_count}"
        )


def check_shape(M: int, N: int, K: int, device_count: int) -> None:
    if min(M, N, K) <= 0:
        raise ValueError("M, N, and K must be positive")
    if any(value % 16 for value in (M, N, K)):
        raise ValueError("current Tensor Core kernels require M, N, and K to be multiples of 16")
    if M % (16 * device_count):
        raise ValueError("M must split into 16-row-aligned shards of equal size")

    shard_M = M // device_count
    for name, size, block in (
        ("single-GPU M", M, min(128, M)),
        ("per-GPU M", shard_M, min(128, shard_M)),
        ("N", N, min(128, N)),
    ):
        if size % block:
            raise ValueError(f"{name}={size} must be divisible by the unfused block size {block}")
    if M % 32 or shard_M % 32:
        raise ValueError("single- and per-GPU M must be divisible by the default fused block_M=32")
    if K % 32:
        raise ValueError("K must be divisible by the default block_K=32")


def make_multi_gpu_torch(shards: Sequence[RowShard], N: int, K: int) -> MultiGpuRunner:
    def build(_M: int, _N: int, _K: int):
        return lambda a, b: torch.softmax(a @ b, dim=-1)

    return MultiGpuRunner(shards, N, K, build)


def _record_event(device_id: int) -> torch.cuda.Event:
    with torch.cuda.device(device_id):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
    return event


def benchmark_compute(
    run: Run,
    device_ids: Sequence[int],
    warmup: int,
    iters: int,
) -> float:
    """Median GPU critical-path latency with inputs already resident on each device."""

    for _ in range(warmup):
        run()
    synchronize_devices(device_ids)

    event_pairs: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = []
    for _ in range(iters):
        starts = [_record_event(device_id) for device_id in device_ids]
        run()
        ends = [_record_event(device_id) for device_id in device_ids]
        event_pairs.append(list(zip(starts, ends)))
    synchronize_devices(device_ids)

    critical_paths = [
        max(start.elapsed_time(end) for start, end in pairs) for pairs in event_pairs
    ]
    return float(statistics.median(critical_paths))


def benchmark_end_to_end(
    run: Run,
    gather: Gather,
    device_ids: Sequence[int],
    warmup: int,
    iters: int,
) -> float:
    """Median host-observed latency including dispatch, synchronization, and output gathering."""

    for _ in range(warmup):
        gather(run())
    synchronize_devices(device_ids)

    samples: list[float] = []
    for _ in range(iters):
        synchronize_devices(device_ids)
        start = time.perf_counter_ns()
        gather(run())
        synchronize_devices(device_ids)
        samples.append((time.perf_counter_ns() - start) / 1_000_000)
    return float(statistics.median(samples))


def measure_variant(
    variant: Variant,
    reference: torch.Tensor,
    warmup: int,
    iters: int,
) -> Measurement:
    output = variant.gather(variant.run())
    synchronize_devices(variant.devices)
    max_abs_error = validate_output(output, reference)
    compute_latency = benchmark_compute(variant.run, variant.devices, warmup, iters)
    end_to_end_latency = benchmark_end_to_end(
        variant.run,
        variant.gather,
        variant.devices,
        warmup,
        iters,
    )
    return Measurement(variant, compute_latency, end_to_end_latency, max_abs_error)


def _config_text(config: dict[str, int]) -> str:
    return ", ".join(f"{key}={value}" for key, value in config.items())


def build_variants(
    M: int,
    N: int,
    K: int,
    device_ids: Sequence[int],
    a: torch.Tensor,
    b: torch.Tensor,
    shard_inputs: Sequence[ShardInputs],
    shards: Sequence[RowShard],
    single_tuning_log: str | Path,
    shard_tuning_log: str | Path,
) -> list[Variant]:
    primary = device_ids[0]
    single_devices = (primary,)
    multi_devices = tuple(device_ids)

    def single_gather(output: Output) -> torch.Tensor:
        if not isinstance(output, torch.Tensor):
            raise TypeError("single-GPU variant returned sharded output")
        return output

    def multi_gather(output: Output) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            raise TypeError("multi-GPU variant returned a single tensor")
        return gather_shard_outputs(output, primary)

    with torch.cuda.device(primary):
        single_unfused = unfused_gemm_softmax(
            M,
            N,
            K,
            block_M=min(128, M),
            block_N=min(128, N),
            block_K=32,
            softmax_block_M=min(16, M),
        )
        single_fused_default = fused_gemm_softmax(
            M,
            N,
            K,
            block_M=32,
            block_K=32,
            threads=128,
            num_stages=3,
        )

    multi_torch = make_multi_gpu_torch(shards, N, K)
    multi_unfused = make_multi_gpu_unfused(shards, N, K)
    multi_fused_default = make_multi_gpu_fused(shards, N, K)

    variants = [
        Variant(
            "single_gpu_torch",
            single_devices,
            lambda: torch.softmax(a @ b, dim=-1),
            single_gather,
            "PyTorch eager",
            "single_gpu_torch",
        ),
        Variant(
            "two_gpu_torch",
            multi_devices,
            lambda: multi_torch(shard_inputs),
            multi_gather,
            "M-row sharding, PyTorch eager per GPU",
            "single_gpu_torch",
        ),
        Variant(
            "single_gpu_unfused",
            single_devices,
            lambda: single_unfused(a, b),
            single_gather,
            "2 TileLang kernels",
            "single_gpu_unfused",
        ),
        Variant(
            "two_gpu_unfused",
            multi_devices,
            lambda: multi_unfused(shard_inputs),
            multi_gather,
            "M-row sharding, 2 TileLang kernels per GPU",
            "single_gpu_unfused",
        ),
        Variant(
            "single_gpu_fused_default",
            single_devices,
            lambda: single_fused_default(a, b),
            single_gather,
            "block_m=32, block_k=32, threads=128, num_stages=3",
            "single_gpu_fused_default",
        ),
        Variant(
            "two_gpu_fused_default",
            multi_devices,
            lambda: multi_fused_default(shard_inputs),
            multi_gather,
            "M-row sharding, block_m=32, block_k=32, threads=128, num_stages=3",
            "single_gpu_fused_default",
        ),
    ]

    single_tuned_config = load_best_config(single_tuning_log, M, N, K)
    shard_rows = shards[0].rows
    shard_tuned_config = load_best_config(shard_tuning_log, shard_rows, N, K)
    if single_tuned_config is not None:
        with torch.cuda.device(primary):
            single_fused_tuned = fused_gemm_softmax(
                M,
                N,
                K,
                block_M=single_tuned_config["block_m"],
                block_K=single_tuned_config["block_k"],
                threads=single_tuned_config["threads"],
                num_stages=single_tuned_config["num_stages"],
            )
        variants.append(
            Variant(
                "single_gpu_fused_tuned",
                single_devices,
                lambda: single_fused_tuned(a, b),
                single_gather,
                _config_text(single_tuned_config),
                "single_gpu_fused_tuned",
            )
        )
    else:
        print(f"No single-GPU tuned config for M={M}, N={N}, K={K}; variant omitted.")

    if shard_tuned_config is not None:
        multi_fused_tuned = make_multi_gpu_fused(
            shards,
            N,
            K,
            block_m=shard_tuned_config["block_m"],
            block_k=shard_tuned_config["block_k"],
            threads=shard_tuned_config["threads"],
            num_stages=shard_tuned_config["num_stages"],
        )
        variants.append(
            Variant(
                "two_gpu_fused_tuned",
                multi_devices,
                lambda: multi_fused_tuned(shard_inputs),
                multi_gather,
                f"M-row sharding, {_config_text(shard_tuned_config)}",
                "single_gpu_fused_tuned",
            )
        )
    else:
        print(
            f"No shard tuned config for M={shard_rows}, N={N}, K={K}; variant omitted."
        )

    return variants


def write_measurements(
    measurements: Sequence[Measurement],
    M: int,
    N: int,
    K: int,
    output_path: Path,
) -> None:
    by_name = {measurement.variant.name: measurement for measurement in measurements}
    baseline = by_name["single_gpu_torch"].compute_latency_ms
    rows: list[dict[str, object]] = []
    for measurement in measurements:
        variant = measurement.variant
        matching = by_name.get(variant.matching_single)
        matching_latency = matching.compute_latency_ms if matching is not None else baseline
        row = {
            "variant": variant.name,
            "devices": ",".join(str(device_id) for device_id in variant.devices),
            "M": M,
            "N": N,
            "K": K,
            "compute_latency_ms": measurement.compute_latency_ms,
            "end_to_end_latency_ms": measurement.end_to_end_latency_ms,
            "speedup_vs_single_torch": baseline / measurement.compute_latency_ms,
            "speedup_vs_matching_single": matching_latency / measurement.compute_latency_ms,
            "max_abs_error": measurement.max_abs_error,
            "config": variant.config,
        }
        rows.append(row)
        print(
            f"{variant.name:28s} compute={measurement.compute_latency_ms:.6f} ms  "
            f"end_to_end={measurement.end_to_end_latency_ms:.6f} ms  "
            f"vs_matching_single={row['speedup_vs_matching_single']:.3f}x  "
            f"error={measurement.max_abs_error:.6g}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results written to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=parse_device_ids, default=parse_device_ids("0,1"))
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--single-tuning-log", default="multi_gpu/results/single_gpu_tuning_log.csv")
    parser.add_argument("--shard-tuning-log", default="multi_gpu/results/shard_tuning_log.csv")
    parser.add_argument("--out", default="multi_gpu/results/benchmark.csv")
    args = parser.parse_args()

    validate_cuda_devices(args.devices)
    check_shape(args.M, args.N, args.K, len(args.devices))
    shards = make_row_shards(args.M, args.devices, alignment=16)
    if len({shard.rows for shard in shards}) != 1:
        raise ValueError("the current tuned comparison requires equal shard sizes")

    primary = args.devices[0]
    with torch.cuda.device(primary):
        a, b = make_inputs(args.M, args.N, args.K, args.seed)
        reference = reference_output(a, b)
    shard_inputs = prepare_shard_inputs(a, b, shards)

    print(
        "Devices: "
        + ", ".join(
            f"cuda:{device_id}={torch.cuda.get_device_name(device_id)}" for device_id in args.devices
        )
    )
    print(
        "Peer access: "
        f"{args.devices[0]}->{args.devices[1]}="
        f"{torch.cuda.can_device_access_peer(args.devices[0], args.devices[1])}, "
        f"{args.devices[1]}->{args.devices[0]}="
        f"{torch.cuda.can_device_access_peer(args.devices[1], args.devices[0])}"
    )
    print(
        "Shards: "
        + ", ".join(
            f"cuda:{shard.device_id} rows[{shard.row_start}:{shard.row_end}]" for shard in shards
        )
    )

    variants = build_variants(
        args.M,
        args.N,
        args.K,
        args.devices,
        a,
        b,
        shard_inputs,
        shards,
        args.single_tuning_log,
        args.shard_tuning_log,
    )
    measurements = [
        measure_variant(variant, reference, args.warmup, args.iters) for variant in variants
    ]
    write_measurements(measurements, args.M, args.N, args.K, Path(args.out))


if __name__ == "__main__":
    main()
