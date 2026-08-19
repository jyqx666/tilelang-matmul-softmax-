"""Benchmark PyTorch, unfused TileLang, and fused TileLang GEMM + Softmax."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections.abc import Callable
from pathlib import Path

import torch

from fused_kernel import fused_gemm_softmax
from unfused_kernels import unfused_gemm_softmax


TensorPair = tuple[torch.Tensor, torch.Tensor]


def make_inputs(
    M: int,
    N: int,
    K: int,
    seed: int = 0,
    scale_logits: bool = False,
) -> TensorPair:
    torch.manual_seed(seed)
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    if scale_logits:
        a.mul_(1 / math.sqrt(K))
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
            if "stable" in row and row.get("stable") != "yes":
                continue
            if any(int(row[name]) != expected for name, expected in (("M", M), ("N", N), ("K", K))):
                continue
            candidates.append(row)

    if not candidates:
        return None
    best = min(
        candidates,
        key=lambda row: float(row.get("validated_latency_ms") or row["latency_ms"]),
    )
    return {
        "block_m": int(best["block_M"]),
        "block_k": int(best["block_K"]),
        "threads": int(best["threads"]),
        "num_stages": int(best["num_stages"]),
    }


def load_best_unfused_configs(
    path: str | Path,
    M: int,
    N: int,
    K: int,
) -> dict[str, dict[str, int]] | None:
    tuning_path = Path(path)
    if not tuning_path.exists():
        return None
    candidates: dict[str, list[dict[str, str]]] = {"matmul": [], "softmax": []}
    with tuning_path.open(newline="") as file:
        for row in csv.DictReader(file):
            component = row.get("component", "")
            if component not in candidates or row.get("status") != "ok" or not row.get("latency_ms"):
                continue
            if "stable" in row and row.get("stable") != "yes":
                continue
            if any(int(row[name]) != expected for name, expected in (("M", M), ("N", N), ("K", K))):
                continue
            candidates[component].append(row)
    if not all(candidates.values()):
        return None

    latency = lambda row: float(row.get("validated_latency_ms") or row["latency_ms"])
    matmul = min(candidates["matmul"], key=latency)
    softmax = min(candidates["softmax"], key=latency)
    return {
        "matmul": {
            "block_m": int(matmul["block_M"]),
            "block_n": int(matmul["block_N"]),
            "block_k": int(matmul["block_K"]),
            "threads": int(matmul["threads"]),
            "num_stages": int(matmul["num_stages"]),
        },
        "softmax": {
            "block_m": int(softmax["block_M"]),
            "threads": int(softmax["threads"]),
        },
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
    parser.add_argument("--unfused-tuning-log", default="results/unfused_tuning_log.csv")
    parser.add_argument("--require-tuned", action="store_true")
    parser.add_argument("--scale-logits", action="store_true")
    args = parser.parse_args()
    _check_shape(args.M, args.N, args.K)

    inputs = make_inputs(args.M, args.N, args.K, args.seed, args.scale_logits)
    a, b = inputs
    reference = reference_output(a, b)

    unfused_default = unfused_gemm_softmax(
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
        (
            "unfused_tilelang_default",
            lambda: unfused_default(a, b),
            "matmul(block_M=128, block_N=128, block_K=32, threads=128, stages=3); "
            "softmax(block_M=16, threads=128)",
        ),
    ]

    unfused_tuned = load_best_unfused_configs(
        args.unfused_tuning_log, args.M, args.N, args.K
    )
    if unfused_tuned is None:
        if args.require_tuned:
            raise RuntimeError(
                f"no valid tuned GEMM and Softmax configs for this shape in "
                f"{args.unfused_tuning_log}"
            )
    else:
        matmul_config = unfused_tuned["matmul"]
        softmax_config = unfused_tuned["softmax"]
        unfused_tuned_run = unfused_gemm_softmax(
            args.M,
            args.N,
            args.K,
            block_M=matmul_config["block_m"],
            block_N=matmul_config["block_n"],
            block_K=matmul_config["block_k"],
            softmax_block_M=softmax_config["block_m"],
            threads=matmul_config["threads"],
            num_stages=matmul_config["num_stages"],
            softmax_threads=softmax_config["threads"],
        )
        variants.append(
            (
                "unfused_tilelang_tuned",
                lambda: unfused_tuned_run(a, b),
                f"matmul({matmul_config}); softmax({softmax_config})",
            )
        )

    variants.append(
        (
            "fused_tilelang_default",
            lambda: fused_default(a, b),
            "block_M=32, block_K=32, threads=128, stages=3",
        )
    )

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
        if args.require_tuned:
            raise RuntimeError(f"no valid fused config for this shape in {args.tuning_log}")
        print(f"No valid tuned config for this shape in {args.tuning_log}; tuned variant omitted.")

    measurements: list[dict[str, object]] = []
    for name, run, config in variants:
        output = run()
        max_abs_error = validate_output(output, reference)
        latency = benchmark_cuda(run, args.warmup, args.iters)
        measurements.append(
            {
                "variant": name,
                "M": args.M,
                "N": args.N,
                "K": args.K,
                "latency_ms": latency,
                "effective_gemm_tflops": (2 * args.M * args.N * args.K) / (latency * 1e9),
                "max_abs_error": max_abs_error,
                "config": config,
            }
        )

    by_name = {str(row["variant"]): row for row in measurements}
    baseline_latency = float(by_name["baseline_torch"]["latency_ms"])
    unfused_tuned_latency = (
        float(by_name["unfused_tilelang_tuned"]["latency_ms"])
        if "unfused_tilelang_tuned" in by_name
        else None
    )
    for measurement in measurements:
        latency = float(measurement["latency_ms"])
        measurement["speedup_vs_baseline"] = baseline_latency / latency
        measurement["speedup_vs_unfused_tuned"] = (
            unfused_tuned_latency / latency if unfused_tuned_latency is not None else ""
        )
        print(
            f"{str(measurement['variant']):28s} {latency:.6f} ms  "
            f"effective={float(measurement['effective_gemm_tflops']):.3f} TFLOP/s  "
            f"max_abs_error={float(measurement['max_abs_error']):.6g}"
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
