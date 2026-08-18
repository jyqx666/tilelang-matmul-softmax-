"""Run tuning, two-GPU benchmarking, and shard-kernel artifact export."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .multi_gpu_bench import check_shape, parse_device_ids, validate_cuda_devices
from .multi_gpu_kernel import make_row_shards


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_step(label: str, args: list[str], environment: dict[str, str] | None = None) -> None:
    print(f"\n=== {label} ===", flush=True)
    step_environment = dict(environment or os.environ)
    step_environment["PYTHONUNBUFFERED"] = "1"
    subprocess.run(
        [sys.executable, *args],
        cwd=PROJECT_ROOT,
        env=step_environment,
        check=True,
    )


def tuning_command(
    M: int,
    N: int,
    K: int,
    warmup: int,
    iters: int,
    output: Path,
) -> list[str]:
    return [
        "tune_gemm_softmax.py",
        "--M",
        str(M),
        "--N",
        str(N),
        "--K",
        str(K),
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
        "--out",
        str(output),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=parse_device_ids, default=parse_device_ids("0,1"))
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=1024)
    parser.add_argument("--tune-warmup", type=int, default=10)
    parser.add_argument("--tune-iters", type=int, default=50)
    parser.add_argument("--bench-warmup", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=200)
    parser.add_argument("--skip-tuning", action="store_true")
    args = parser.parse_args()

    validate_cuda_devices(args.devices)
    check_shape(args.M, args.N, args.K, len(args.devices))
    shards = make_row_shards(args.M, args.devices, alignment=16)
    if len({shard.rows for shard in shards}) != 1:
        raise ValueError("the current tuned comparison requires equal shard sizes")
    shard_M = shards[0].rows

    results_dir = PROJECT_ROOT / "multi_gpu" / "results"
    dumps_dir = PROJECT_ROOT / "multi_gpu" / "dumps"
    single_tuning_log = results_dir / "single_gpu_tuning_log.csv"
    shard_tuning_log = results_dir / "shard_tuning_log.csv"
    benchmark_log = results_dir / "benchmark.csv"

    tuning_environment = os.environ.copy()
    tuning_environment["CUDA_VISIBLE_DEVICES"] = str(args.devices[0])
    if not args.skip_tuning:
        run_step(
            "single-GPU fused tuning",
            tuning_command(
                args.M,
                args.N,
                args.K,
                args.tune_warmup,
                args.tune_iters,
                single_tuning_log,
            ),
            tuning_environment,
        )
        run_step(
            "per-shard fused tuning",
            tuning_command(
                shard_M,
                args.N,
                args.K,
                args.tune_warmup,
                args.tune_iters,
                shard_tuning_log,
            ),
            tuning_environment,
        )
    elif not single_tuning_log.exists() or not shard_tuning_log.exists():
        raise FileNotFoundError("--skip-tuning requires both existing tuning logs")

    run_step(
        "single-GPU versus two-GPU benchmark",
        [
            "-m",
            "multi_gpu.multi_gpu_bench",
            "--devices",
            ",".join(str(device_id) for device_id in args.devices),
            "--M",
            str(args.M),
            "--N",
            str(args.N),
            "--K",
            str(args.K),
            "--warmup",
            str(args.bench_warmup),
            "--iters",
            str(args.bench_iters),
            "--single-tuning-log",
            str(single_tuning_log),
            "--shard-tuning-log",
            str(shard_tuning_log),
            "--out",
            str(benchmark_log),
        ],
    )
    run_step(
        "per-shard TileLang artifact export",
        [
            "dump_artifacts.py",
            "--M",
            str(shard_M),
            "--N",
            str(args.N),
            "--K",
            str(args.K),
            "--tuning-log",
            str(shard_tuning_log),
            "--out-dir",
            str(dumps_dir),
        ],
        tuning_environment,
    )
    print(
        f"\nMulti-GPU pipeline complete: {benchmark_log}, tuning logs in {results_dir}, "
        f"and artifacts in {dumps_dir}"
    )


if __name__ == "__main__":
    main()
