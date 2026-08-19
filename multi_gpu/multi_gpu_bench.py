"""Compare single-GPU and two-GPU GEMM + Softmax implementations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import tilelang
import torch

from bench_harness import make_inputs, reference_output, validate_output
from fused_kernel import fused_gemm_softmax
from unfused_kernels import unfused_gemm_softmax

from .multi_gpu_fused import make_multi_gpu_fused
from .multi_gpu_kernel import (
    EventPair,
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
Profile = Callable[[], tuple[Output, tuple[EventPair, ...]]]
Config = dict[str, int]


@dataclass(frozen=True)
class Variant:
    name: str
    devices: tuple[int, ...]
    run: Run
    profile: Profile
    gather: Gather
    config: str
    matching_single: str


@dataclass(frozen=True)
class Measurement:
    variant: Variant
    per_device_kernel_samples_ms: tuple[tuple[float, ...], ...]
    resident_dispatch_samples_ms: tuple[float, ...]
    materialized_output_samples_ms: tuple[float, ...]
    max_abs_error: float

    @property
    def per_device_kernel_ms(self) -> tuple[float, ...]:
        return tuple(statistics.median(samples) for samples in self.per_device_kernel_samples_ms)

    @property
    def ideal_kernel_critical_path_ms(self) -> float:
        return max(self.per_device_kernel_ms)

    @property
    def resident_dispatch_ms(self) -> float:
        return float(statistics.median(self.resident_dispatch_samples_ms))

    @property
    def materialized_output_ms(self) -> float:
        return float(statistics.median(self.materialized_output_samples_ms))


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


def make_single_profile(run: Run, device_id: int) -> Profile:
    def profile() -> tuple[Output, tuple[EventPair, ...]]:
        with torch.cuda.device(device_id):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            output = run()
            end.record()
        return output, ((start, end),)

    return profile


def benchmark_kernel_service(
    profile: Profile,
    device_ids: Sequence[int],
    warmup: int,
    iters: int,
) -> tuple[tuple[float, ...], ...]:
    """Measure each device with events immediately bracketing only its own kernel calls."""

    for _ in range(warmup):
        profile()
    synchronize_devices(device_ids)

    iterations: list[tuple[EventPair, ...]] = []
    for _ in range(iters):
        _, event_pairs = profile()
        if len(event_pairs) != len(device_ids):
            raise RuntimeError("profile did not return one event pair per device")
        iterations.append(event_pairs)
    synchronize_devices(device_ids)

    return tuple(
        tuple(iteration[index][0].elapsed_time(iteration[index][1]) for iteration in iterations)
        for index in range(len(device_ids))
    )


def benchmark_host_path(
    run: Run,
    gather: Gather | None,
    device_ids: Sequence[int],
    warmup: int,
    iters: int,
) -> tuple[float, ...]:
    """Measure resident-input execution with optional output materialization on the primary GPU."""

    for _ in range(warmup):
        output = run()
        if gather is not None:
            gather(output)
    synchronize_devices(device_ids)

    samples: list[float] = []
    for _ in range(iters):
        synchronize_devices(device_ids)
        start = time.perf_counter_ns()
        output = run()
        if gather is not None:
            gather(output)
        synchronize_devices(device_ids)
        samples.append((time.perf_counter_ns() - start) / 1_000_000)
    return tuple(samples)


def measure_variant(
    variant: Variant,
    reference: torch.Tensor,
    warmup: int,
    iters: int,
) -> Measurement:
    output = variant.gather(variant.run())
    synchronize_devices(variant.devices)
    max_abs_error = validate_output(output, reference)
    return Measurement(
        variant=variant,
        per_device_kernel_samples_ms=benchmark_kernel_service(
            variant.profile, variant.devices, warmup, iters
        ),
        resident_dispatch_samples_ms=benchmark_host_path(
            variant.run, None, variant.devices, warmup, iters
        ),
        materialized_output_samples_ms=benchmark_host_path(
            variant.run, variant.gather, variant.devices, warmup, iters
        ),
        max_abs_error=max_abs_error,
    )


def _config_key(row: dict[str, str]) -> tuple[int, int, int, int]:
    return tuple(int(row[name]) for name in ("block_M", "block_K", "threads", "num_stages"))


def _config_from_key(key: tuple[int, int, int, int]) -> Config:
    return dict(zip(("block_m", "block_k", "threads", "num_stages"), key))


def _valid_tuning_rows(
    path: str | Path,
    M: int,
    N: int,
    K: int,
    expected_device: int,
) -> dict[tuple[int, int, int, int], float]:
    tuning_path = Path(path)
    if not tuning_path.exists():
        return {}
    expected_uuid = str(torch.cuda.get_device_properties(expected_device).uuid)
    rows: dict[tuple[int, int, int, int], float] = {}
    with tuning_path.open(newline="") as file:
        for row in csv.DictReader(file):
            if row.get("status") != "ok" or not row.get("latency_ms"):
                continue
            if any(int(row[name]) != expected for name, expected in (("M", M), ("N", N), ("K", K))):
                continue
            if int(row.get("device_id", -1)) != expected_device:
                continue
            if row.get("device_uuid") != expected_uuid:
                continue
            rows[_config_key(row)] = float(row["latency_ms"])
    return rows


def load_device_best_config(
    path: str | Path,
    M: int,
    N: int,
    K: int,
    device_id: int,
) -> Config | None:
    rows = _valid_tuning_rows(path, M, N, K, device_id)
    if not rows:
        return None
    return _config_from_key(min(rows, key=rows.get))


def load_joint_best_config(
    paths: Sequence[str | Path],
    M: int,
    N: int,
    K: int,
    device_ids: Sequence[int],
) -> Config | None:
    if len(paths) != len(device_ids):
        raise ValueError("one shard tuning log is required per device")
    per_device = [
        _valid_tuning_rows(path, M, N, K, device_id)
        for path, device_id in zip(paths, device_ids)
    ]
    if not all(per_device):
        return None
    common = set(per_device[0]).intersection(*(set(rows) for rows in per_device[1:]))
    if not common:
        return None
    best = min(
        common,
        key=lambda config: (max(rows[config] for rows in per_device), config),
    )
    return _config_from_key(best)


def _config_text(config: Config) -> str:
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
    shard_tuning_logs: Sequence[str | Path],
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
            M, N, K, block_M=min(128, M), block_N=min(128, N), block_K=32,
            softmax_block_M=min(16, M)
        )
        single_fused_default = fused_gemm_softmax(
            M, N, K, block_M=32, block_K=32, threads=128, num_stages=3
        )

    multi_torch = make_multi_gpu_torch(shards, N, K)
    multi_unfused = make_multi_gpu_unfused(shards, N, K)
    multi_fused_default = make_multi_gpu_fused(shards, N, K)

    single_runs: list[tuple[str, Run, str]] = [
        ("single_gpu_torch", lambda: torch.softmax(a @ b, dim=-1), "PyTorch eager"),
        ("single_gpu_unfused", lambda: single_unfused(a, b), "2 TileLang kernels"),
        (
            "single_gpu_fused_default",
            lambda: single_fused_default(a, b),
            "block_m=32, block_k=32, threads=128, num_stages=3",
        ),
    ]
    multi_runs: list[tuple[str, MultiGpuRunner, str, str]] = [
        ("two_gpu_torch", multi_torch, "M-row sharding, PyTorch eager per GPU", "single_gpu_torch"),
        (
            "two_gpu_unfused", multi_unfused,
            "M-row sharding, 2 TileLang kernels per GPU", "single_gpu_unfused",
        ),
        (
            "two_gpu_fused_default", multi_fused_default,
            "M-row sharding, block_m=32, block_k=32, threads=128, num_stages=3",
            "single_gpu_fused_default",
        ),
    ]

    single_tuned = load_device_best_config(single_tuning_log, M, N, K, primary)
    shard_tuned = load_joint_best_config(
        shard_tuning_logs, shards[0].rows, N, K, device_ids
    )
    if single_tuned is None:
        raise RuntimeError("no valid single-GPU tuned config matching shape and device identity")
    if shard_tuned is None:
        raise RuntimeError("no joint shard config succeeded on both requested GPUs")

    with torch.cuda.device(primary):
        single_fused_tuned = fused_gemm_softmax(
            M, N, K,
            block_M=single_tuned["block_m"], block_K=single_tuned["block_k"],
            threads=single_tuned["threads"], num_stages=single_tuned["num_stages"],
        )
    multi_fused_tuned = make_multi_gpu_fused(
        shards, N, K,
        block_m=shard_tuned["block_m"], block_k=shard_tuned["block_k"],
        threads=shard_tuned["threads"], num_stages=shard_tuned["num_stages"],
    )
    single_runs.append(
        ("single_gpu_fused_tuned", lambda: single_fused_tuned(a, b), _config_text(single_tuned))
    )
    multi_runs.append(
        (
            "two_gpu_fused_tuned", multi_fused_tuned,
            f"M-row sharding, joint minimax, {_config_text(shard_tuned)}",
            "single_gpu_fused_tuned",
        )
    )

    variants = [
        Variant(name, single_devices, run, make_single_profile(run, primary), single_gather, config, name)
        for name, run, config in single_runs
    ]
    variants.extend(
        Variant(
            name, multi_devices, lambda runner=runner: runner(shard_inputs),
            lambda runner=runner: runner.profiled_call(shard_inputs),
            multi_gather, config, matching,
        )
        for name, runner, config, matching in multi_runs
    )
    return variants


def _speedup(baseline: Measurement | None, value: float, metric: str) -> float | str:
    if baseline is None:
        return ""
    return float(getattr(baseline, metric)) / value


def write_results(
    measurements: Sequence[Measurement],
    M: int,
    N: int,
    K: int,
    output_path: Path,
    samples_path: Path,
) -> None:
    by_name = {measurement.variant.name: measurement for measurement in measurements}
    torch_baseline = by_name["single_gpu_torch"]
    rows: list[dict[str, object]] = []
    sample_data: dict[str, object] = {}
    for measurement in measurements:
        variant = measurement.variant
        matching = by_name.get(variant.matching_single)
        row = {
            "variant": variant.name,
            "devices": ",".join(str(device_id) for device_id in variant.devices),
            "M": M,
            "N": N,
            "K": K,
            "per_device_kernel_ms": json.dumps(measurement.per_device_kernel_ms),
            "ideal_kernel_critical_path_ms": measurement.ideal_kernel_critical_path_ms,
            "resident_dispatch_ms": measurement.resident_dispatch_ms,
            "materialized_output_ms": measurement.materialized_output_ms,
            "ideal_speedup_vs_single_torch": (
                torch_baseline.ideal_kernel_critical_path_ms
                / measurement.ideal_kernel_critical_path_ms
            ),
            "ideal_speedup_vs_matching_single": _speedup(
                matching, measurement.ideal_kernel_critical_path_ms,
                "ideal_kernel_critical_path_ms",
            ),
            "resident_speedup_vs_matching_single": _speedup(
                matching, measurement.resident_dispatch_ms, "resident_dispatch_ms"
            ),
            "materialized_speedup_vs_matching_single": _speedup(
                matching, measurement.materialized_output_ms, "materialized_output_ms"
            ),
            "max_abs_error": measurement.max_abs_error,
            "config": variant.config,
        }
        rows.append(row)
        sample_data[variant.name] = {
            "per_device_kernel_ms": measurement.per_device_kernel_samples_ms,
            "resident_dispatch_ms": measurement.resident_dispatch_samples_ms,
            "materialized_output_ms": measurement.materialized_output_samples_ms,
        }
        print(
            f"{variant.name:28s} kernel={measurement.per_device_kernel_ms} ms  "
            f"ideal={measurement.ideal_kernel_critical_path_ms:.6f} ms  "
            f"resident={measurement.resident_dispatch_ms:.6f} ms  "
            f"materialized={measurement.materialized_output_ms:.6f} ms  "
            f"error={measurement.max_abs_error:.6g}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    samples_path.write_text(json.dumps(sample_data, indent=2) + "\n", encoding="utf-8")
    print(f"Summary written to {output_path}")
    print(f"Raw samples written to {samples_path}")


def _command_output(command: list[str]) -> str:
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    output = completed.stdout.strip() if completed.returncode == 0 else "unavailable"
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", output)


def _source_fingerprint(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_metadata(
    path: Path,
    args: argparse.Namespace,
) -> None:
    devices = []
    for device_id in args.devices:
        properties = torch.cuda.get_device_properties(device_id)
        devices.append(
            {
                "logical_id": device_id,
                "uuid": str(properties.uuid),
                "name": properties.name,
                "compute_capability": f"{properties.major}.{properties.minor}",
                "total_memory_bytes": properties.total_memory,
            }
        )
    metadata = {
        "metric_contract": {
            "ideal_kernel_critical_path_ms": (
                "max of per-device CUDA Event medians; events bracket only that device's "
                "kernel calls; an ideal service-time bound, not observed multi-GPU elapsed time"
            ),
            "resident_dispatch_ms": (
                "host-observed launch-to-all-devices-complete time with A shards and B replicas "
                "already resident; outputs remain sharded"
            ),
            "materialized_output_ms": (
                "resident_dispatch plus copying shard outputs to the primary GPU and concatenating"
            ),
        },
        "shape": {"M": args.M, "N": args.N, "K": args.K},
        "dtype": {"input": "float16", "accumulator": "float32", "output": "float16"},
        "seed": args.seed,
        "warmup": args.warmup,
        "iterations": args.iters,
        "versions": {
            "torch": torch.__version__,
            "tilelang": tilelang.__version__,
            "cuda_runtime": torch.version.cuda,
            "driver": _command_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
            ).splitlines()[0],
        },
        "source": {
            "base_git_commit": _command_output(["git", "rev-parse", "HEAD"]),
            "worktree_dirty": bool(_command_output(["git", "status", "--porcelain"])),
            "benchmark_source_sha256": _source_fingerprint(
                [
                    Path("bench_harness.py"),
                    Path("fused_kernel.py"),
                    Path("unfused_kernels.py"),
                    Path("multi_gpu/multi_gpu_bench.py"),
                    Path("multi_gpu/multi_gpu_fused.py"),
                    Path("multi_gpu/multi_gpu_kernel.py"),
                    Path("multi_gpu/multi_gpu_unfused.py"),
                ]
            ),
        },
        "devices": devices,
        "peer_access": {
            f"{args.devices[0]}->{args.devices[1]}": torch.cuda.can_device_access_peer(
                args.devices[0], args.devices[1]
            ),
            f"{args.devices[1]}->{args.devices[0]}": torch.cuda.can_device_access_peer(
                args.devices[1], args.devices[0]
            ),
        },
        "topology": _command_output(["nvidia-smi", "topo", "-m"]),
    }
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Metadata written to {path}")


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
    parser.add_argument(
        "--shard-tuning-logs", nargs=2,
        default=[
            "multi_gpu/results/shard_tuning_device_0.csv",
            "multi_gpu/results/shard_tuning_device_1.csv",
        ],
    )
    parser.add_argument("--out", default="multi_gpu/results/benchmark.csv")
    parser.add_argument("--samples-out", default="multi_gpu/results/benchmark_samples.json")
    parser.add_argument("--metadata-out", default="multi_gpu/results/run_metadata.json")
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
            f"cuda:{device_id}={torch.cuda.get_device_name(device_id)} "
            f"uuid={torch.cuda.get_device_properties(device_id).uuid}"
            for device_id in args.devices
        )
    )
    print(
        "Shards: "
        + ", ".join(
            f"cuda:{shard.device_id} rows[{shard.row_start}:{shard.row_end}]" for shard in shards
        )
    )

    variants = build_variants(
        args.M, args.N, args.K, args.devices, a, b, shard_inputs, shards,
        args.single_tuning_log, args.shard_tuning_logs,
    )
    measurements = [
        measure_variant(variant, reference, args.warmup, args.iters) for variant in variants
    ]
    output_path = Path(args.out)
    write_results(measurements, args.M, args.N, args.K, output_path, Path(args.samples_out))
    write_metadata(Path(args.metadata_out), args)


if __name__ == "__main__":
    main()
