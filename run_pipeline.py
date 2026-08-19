"""Run correctness checks, tuning, benchmarking, and artifact export end to end."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(label: str, args: list[str]) -> None:
    print(f"\n=== {label} ===", flush=True)
    subprocess.run([sys.executable, *args], check=True)


def run_experiment(
    label: str,
    M: int,
    N: int,
    K: int,
    results_dir: Path,
    dumps_dir: Path,
    args: argparse.Namespace,
) -> None:
    fused_tuning_log = results_dir / "tuning_log.csv"
    unfused_tuning_log = results_dir / "unfused_tuning_log.csv"
    benchmark_log = results_dir / "benchmark.csv"

    if not args.skip_tuning:
        run_step(
            f"{label}: fused tuning (54 candidates)",
            [
                "tune_gemm_softmax.py",
                "--M", str(M), "--N", str(N), "--K", str(K),
                "--warmup", str(args.tune_warmup), "--iters", str(args.tune_iters),
                "--scale-logits",
                "--out", str(fused_tuning_log),
            ],
        )
        run_step(
            f"{label}: unfused tuning (108 GEMM + 6 Softmax candidates)",
            [
                "tune_unfused.py",
                "--M", str(M), "--N", str(N), "--K", str(K),
                "--warmup", str(args.tune_warmup), "--iters", str(args.tune_iters),
                "--scale-logits",
                "--out", str(unfused_tuning_log),
            ],
        )
    elif not fused_tuning_log.exists() or not unfused_tuning_log.exists():
        raise FileNotFoundError(
            f"--skip-tuning requires {fused_tuning_log} and {unfused_tuning_log}"
        )

    run_step(
        f"{label}: fair five-variant benchmark",
        [
            "bench_harness.py",
            "--M", str(M), "--N", str(N), "--K", str(K),
            "--warmup", str(args.bench_warmup), "--iters", str(args.bench_iters),
            "--tuning-log", str(fused_tuning_log),
            "--unfused-tuning-log", str(unfused_tuning_log),
            "--require-tuned",
            "--scale-logits",
            "--out", str(benchmark_log),
        ],
    )
    if not args.skip_artifacts:
        run_step(
            f"{label}: artifact export",
            [
                "dump_artifacts.py",
                "--M", str(M), "--N", str(N), "--K", str(K),
                "--tuning-log", str(fused_tuning_log),
                "--unfused-tuning-log", str(unfused_tuning_log),
                "--require-tuned-config",
                "--out-dir", str(dumps_dir),
            ],
        )
    print(f"{label} complete: {benchmark_log}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=1024)
    parser.add_argument("--tune-warmup", type=int, default=10)
    parser.add_argument("--tune-iters", type=int, default=50)
    parser.add_argument("--bench-warmup", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=200)
    parser.add_argument("--large-M", type=int, default=8192)
    parser.add_argument("--large-N", type=int, default=256)
    parser.add_argument("--large-K", type=int, default=4096)
    parser.add_argument("--only", choices=("small", "large", "both"), default="both")
    parser.add_argument("--skip-tuning", action="store_true")
    parser.add_argument("--skip-artifacts", action="store_true")
    args = parser.parse_args()

    if not args.skip_tuning:
        run_step("unfused correctness", ["unfused_kernels.py"])
        run_step("fused correctness", ["fused_kernel.py"])

    if args.only in ("small", "both"):
        run_experiment(
            "small shape",
            args.M,
            args.N,
            args.K,
            Path("results"),
            Path("dumps"),
            args,
        )
    if args.only in ("large", "both"):
        run_experiment(
            "large shape",
            args.large_M,
            args.large_N,
            args.large_K,
            Path("results/large"),
            Path("dumps/large"),
            args,
        )
    print("\nFair fused/unfused comparison pipeline complete")


if __name__ == "__main__":
    main()
