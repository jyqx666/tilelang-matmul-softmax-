"""Run correctness checks, tuning, benchmarking, and artifact export end to end."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(label: str, args: list[str]) -> None:
    print(f"\n=== {label} ===", flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=1024)
    parser.add_argument("--tune-warmup", type=int, default=10)
    parser.add_argument("--tune-iters", type=int, default=50)
    parser.add_argument("--bench-warmup", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=200)
    args = parser.parse_args()

    results_dir = Path("results")
    dumps_dir = Path("dumps")
    tuning_log = results_dir / "tuning_log.csv"
    benchmark_log = results_dir / "benchmark.csv"

    run_step("unfused correctness", ["unfused_kernels.py"])
    run_step("fused correctness", ["fused_kernel.py"])
    run_step(
        "fused tuning",
        [
            "tune_gemm_softmax.py",
            "--M",
            str(args.M),
            "--N",
            str(args.N),
            "--K",
            str(args.K),
            "--warmup",
            str(args.tune_warmup),
            "--iters",
            str(args.tune_iters),
            "--out",
            str(tuning_log),
        ],
    )
    run_step(
        "four-variant benchmark",
        [
            "bench_harness.py",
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
            "--tuning-log",
            str(tuning_log),
            "--out",
            str(benchmark_log),
        ],
    )
    run_step(
        "artifact export",
        [
            "dump_artifacts.py",
            "--M",
            str(args.M),
            "--N",
            str(args.N),
            "--K",
            str(args.K),
            "--tuning-log",
            str(tuning_log),
            "--out-dir",
            str(dumps_dir),
        ],
    )
    print(f"\nPipeline complete: {benchmark_log}, {tuning_log}, and {dumps_dir}/manifest.json")


if __name__ == "__main__":
    main()
