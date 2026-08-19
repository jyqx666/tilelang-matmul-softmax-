"""Benchmark PyTorch, unfused TileLang, and fused TileLang GEMM + Softmax."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections.abc import Callable
from pathlib import Path

import torch

from fused_kernel import fused_gemm_softmax
from unfused_kernels import unfused_gemm_softmax


TensorPair = tuple[torch.Tensor, torch.Tensor]


def make_inputs(M: int, N: int, K: int, seed: int = 0) -> TensorPair:
    torch.manual_seed(seed)
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    return a, b


def reference_output(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.softmax(a.float() @ b.float(), dim=-1).half()


def benchmark_cuda(run: Callable[[], torch.Tensor], warmup: int = 10, iters: int = 100) -> float:
    """Return median GPU latency in milliseconds using CUDA events."""
    if warmup < 1 or iters < 1:
        raise ValueError("warmup and iters must both be positive")

    for _ in range(warmup):
        run()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for start, end in zip(starts, ends):
        start.record()
        run()
        end.record()
    torch.cuda.synchronize()

    return float(statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends)))


def validate_output(output: torch.Tensor, reference: torch.Tensor) -> float:
    if not bool(torch.isfinite(output).all().item()):
        raise AssertionError("softmax output contains NaN or infinity")
    if float(output.float().min().item()) < -1e-6:
        raise AssertionError("softmax output contains negative probabilities")

    torch.testing.assert_close(output, reference, rtol=2e-2, atol=2e-2)
    row_sums = output.float().sum(dim=-1)
    torch.testing.assert_close(
        row_sums,
        torch.ones_like(row_sums),
        rtol=2e-3,
        atol=2e-3,
        msg="softmax output rows must sum to one",
    )
    return float((output.float() - reference.float()).abs().max().item())


def baseline_torch(
    M: int,
    N: int,
    K: int,
    warmup: int = 10,
    iters: int = 100,
    inputs: TensorPair | None = None,
) -> float:
    a, b = inputs or make_inputs(M, N, K)
    return benchmark_cuda(lambda: torch.softmax(a @ b, dim=-1), warmup, iters)


def unfused_tilelang(
    M: int,
    N: int,
    K: int,
    warmup: int = 10,
    iters: int = 100,
    inputs: TensorPair | None = None,
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 32,
    softmax_block_m: int = 16,
    threads: int = 128,
    num_stages: int = 3,
) -> float:
    a, b = inputs or make_inputs(M, N, K)
    run = unfused_gemm_softmax(
        M,
        N,
        K,
        block_M=block_m,
        block_N=block_n,
        block_K=block_k,
        softmax_block_M=softmax_block_m,
        threads=threads,
        num_stages=num_stages,
    )
    return benchmark_cuda(lambda: run(a, b), warmup, iters)


def fused_tilelang(
    M: int,
    N: int,
    K: int,
    warmup: int = 10,
    iters: int = 100,
    inputs: TensorPair | None = None,
    block_m: int = 32,
    block_k: int = 32,
    threads: int = 128,
    num_stages: int = 3,
) -> float:
    a, b = inputs or make_inputs(M, N, K)
    run = fused_gemm_softmax(
        M,
        N,
        K,
        block_M=block_m,
        block_K=block_k,
        threads=threads,
        num_stages=num_stages,
    )
    return benchmark_cuda(lambda: run(a, b), warmup, iters)


def load_best_config(path: str | Path, M: int, N: int, K: int) -> dict[str, int] | None:
    tuning_path = Path(path)
    if not tuning_path.exists():
        return None

    candidates: list[dict[str, str]] = []
    with tuning_path.open(newline="") as file:
        for row in csv.DictReader(file):
            if row.get("status") != "ok" or not row.get("latency_ms"):
                continue
            if any(int(row[name]) != expected for name, expected in (("M", M), ("N", N), ("K", K))):
                continue
            candidates.append(row)

    if not candidates:
        return None
    best = min(candidates, key=lambda row: float(row["latency_ms"]))
    return {
        "block_m": int(best["block_M"]),
        "block_k": int(best["block_K"]),
        "threads": int(best["threads"]),
        "num_stages": int(best["num_stages"]),
    }


def _check_shape(M: int, N: int, K: int) -> None:
    if min(M, N, K) <= 0:
        raise ValueError("M, N, and K must be positive")
    if any(value % 16 for value in (M, N, K)):
        raise ValueError("current Tensor Core kernels require M, N, and K to be multiples of 16")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/benchmark.csv")
    parser.add_argument("--tuning-log", default="results/tuning_log.csv")
    args = parser.parse_args()
    _check_shape(args.M, args.N, args.K)

    inputs = make_inputs(args.M, args.N, args.K, args.seed)
    a, b = inputs
    reference = reference_output(a, b)

    unfused = unfused_gemm_softmax(
        args.M,
        args.N,
        args.K,
        block_M=min(128, args.M),
        block_N=min(128, args.N),
        block_K=32,
        softmax_block_M=min(16, args.M),
    )
    fused_default_config = {"block_m": 32, "block_k": 32, "threads": 128, "num_stages": 3}
    fused_default = fused_gemm_softmax(
        args.M,
        args.N,
        args.K,
        block_M=fused_default_config["block_m"],
        block_K=fused_default_config["block_k"],
        threads=fused_default_config["threads"],
        num_stages=fused_default_config["num_stages"],
    )

    variants: list[tuple[str, Callable[[], torch.Tensor], str]] = [
        ("baseline_torch", lambda: torch.softmax(a @ b, dim=-1), "PyTorch eager"),
        ("unfused_tilelang", lambda: unfused(a, b), "2 kernels"),
        (
            "fused_tilelang_default",
            lambda: fused_default(a, b),
            "block_M=32, block_K=32, threads=128, stages=3",
        ),
    ]

    tuned_config = load_best_config(args.tuning_log, args.M, args.N, args.K)
    if tuned_config is not None:
        fused_tuned = fused_gemm_softmax(
            args.M,
            args.N,
            args.K,
            block_M=tuned_config["block_m"],
            block_K=tuned_config["block_k"],
            threads=tuned_config["threads"],
            num_stages=tuned_config["num_stages"],
        )
        variants.append(
            (
                "fused_tilelang_tuned",
                lambda: fused_tuned(a, b),
                ", ".join(f"{key}={value}" for key, value in tuned_config.items()),
            )
        )
    else:
        print(f"No valid tuned config for this shape in {args.tuning_log}; tuned variant omitted.")

    measurements: list[dict[str, object]] = []
    baseline_latency = 0.0
    for name, run, config in variants:
        output = run()
        max_abs_error = validate_output(output, reference)
        latency = benchmark_cuda(run, args.warmup, args.iters)
        if name == "baseline_torch":
            baseline_latency = latency
        speedup = baseline_latency / latency
        measurements.append(
            {
                "variant": name,
                "M": args.M,
                "N": args.N,
                "K": args.K,
                "latency_ms": latency,
                "speedup_vs_baseline": speedup,
                "max_abs_error": max_abs_error,
                "config": config,
            }
        )
        print(
            f"{name:26s} {latency:.6f} ms  "
            f"speedup={speedup:.3f}x  max_abs_error={max_abs_error:.6g}"
        )

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(measurements[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(measurements)
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()
