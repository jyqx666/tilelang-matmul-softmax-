"""Grid-search the parameters that are real degrees of freedom in the fused kernel."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from bench_harness import benchmark_cuda, make_inputs, reference_output, validate_output
from fused_kernel import make_fused_gemm_softmax


BLOCK_M_CANDIDATES = [16, 32, 64]
BLOCK_K_CANDIDATES = [16, 32, 64]
THREADS_CANDIDATES = [128, 256]
NUM_STAGES_CANDIDATES = [1, 2, 3]
RESULT_PREFIX = "TILELANG_TUNE_RESULT="


def _validate_config(M: int, N: int, K: int, block_m: int, block_k: int, threads: int) -> None:
    if M % block_m:
        raise ValueError("M must be divisible by block_M")
    if K % block_k:
        raise ValueError("K must be divisible by block_K")
    if N % 16:
        raise ValueError("N must be a multiple of 16")
    if block_m % 16 or block_k % 16:
        raise ValueError("Tensor Core block sizes must be multiples of 16")
    if threads % 32:
        raise ValueError("threads must be a multiple of one warp (32)")


def build_and_bench(
    M: int,
    N: int,
    K: int,
    block_m: int,
    block_k: int,
    threads: int,
    num_stages: int,
    inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
    reference: torch.Tensor | None = None,
    seed: int = 0,
    warmup: int = 10,
    iters: int = 50,
) -> tuple[float, float]:
    _validate_config(M, N, K, block_m, block_k, threads)
    a, b = inputs or make_inputs(M, N, K, seed)
    reference = reference if reference is not None else reference_output(a, b)

    kernel = make_fused_gemm_softmax(
        M,
        N,
        K,
        block_M=block_m,
        block_K=block_k,
        threads=threads,
        num_stages=num_stages,
    )
    run = lambda: kernel(a, b)
    max_abs_error = validate_output(run(), reference)
    latency = benchmark_cuda(run, warmup=warmup, iters=iters)
    return latency, max_abs_error


def run_isolated_config(
    M: int,
    N: int,
    K: int,
    block_m: int,
    block_k: int,
    threads: int,
    num_stages: int,
    device: int,
    seed: int,
    warmup: int,
    iters: int,
) -> dict[str, object]:
    worker = Path(__file__).with_name("tune_worker.py")
    command = [
        sys.executable,
        str(worker),
        "--M",
        str(M),
        "--N",
        str(N),
        "--K",
        str(K),
        "--block-m",
        str(block_m),
        "--block-k",
        str(block_k),
        "--threads",
        str(threads),
        "--num-stages",
        str(num_stages),
        "--device",
        str(device),
        "--seed",
        str(seed),
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
    ]
    environment = os.environ.copy()
    environment["TILELANG_DISABLE_CACHE"] = "1"
    completed = subprocess.run(command, capture_output=True, text=True, env=environment)
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line.removeprefix(RESULT_PREFIX))

    message = completed.stderr.strip() or completed.stdout.strip() or f"worker exited {completed.returncode}"
    return {"status": "failed", "error": message[-500:]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", default="results/tuning_log.csv")
    args = parser.parse_args()
    if args.device < 0 or args.device >= torch.cuda.device_count():
        raise ValueError(
            f"CUDA device {args.device} is unavailable; detected {torch.cuda.device_count()} devices"
        )
    properties = torch.cuda.get_device_properties(args.device)

    configs = list(
        itertools.product(
            BLOCK_M_CANDIDATES,
            BLOCK_K_CANDIDATES,
            THREADS_CANDIDATES,
            NUM_STAGES_CANDIDATES,
        )
    )
    print(
        f"Searching {len(configs)} fused configurations in isolated cache-disabled processes; "
        f"block_N is fixed to N={args.N}; device=cuda:{args.device} ({properties.name}, "
        f"uuid={properties.uuid})."
    )

    rows: list[dict[str, object]] = []
    for index, (block_m, block_k, threads, num_stages) in enumerate(configs, start=1):
        label = (
            f"[{index:02d}/{len(configs)}] block_M={block_m} block_K={block_k} "
            f"threads={threads} stages={num_stages}"
        )
        row: dict[str, object] = {
            "M": args.M,
            "N": args.N,
            "K": args.K,
            "device_id": args.device,
            "device_uuid": str(properties.uuid),
            "device_name": properties.name,
            "block_M": block_m,
            "block_N": args.N,
            "block_K": block_k,
            "threads": threads,
            "num_stages": num_stages,
            "latency_ms": "",
            "max_abs_error": "",
            "status": "failed",
            "error": "",
        }
        result = run_isolated_config(
            args.M,
            args.N,
            args.K,
            block_m,
            block_k,
            threads,
            num_stages,
            args.device,
            args.seed,
            args.warmup,
            args.iters,
        )
        if result["status"] == "ok":
            if result.get("device_uuid") != str(properties.uuid):
                row["error"] = "worker device UUID did not match the requested CUDA device"
                print(f"{label}: failed")
                rows.append(row)
                continue
            latency = float(result["latency_ms"])
            max_abs_error = float(result["max_abs_error"])
            row.update(
                latency_ms=f"{latency:.9f}",
                max_abs_error=f"{max_abs_error:.9g}",
                status="ok",
            )
            print(f"{label}: {latency:.6f} ms")
        else:
            row["error"] = str(result.get("error", "unknown worker failure"))[:500]
            print(f"{label}: failed")
        rows.append(row)

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    valid = [row for row in rows if row["status"] == "ok"]
    if not valid:
        raise RuntimeError(f"no valid fused configuration; details written to {output_path}")
    best = min(valid, key=lambda row: float(row["latency_ms"]))
    print(
        "Best config: "
        f"block_M={best['block_M']} block_N={best['block_N']} block_K={best['block_K']} "
        f"threads={best['threads']} stages={best['num_stages']} -> {best['latency_ms']} ms"
    )
    print(f"Tuning log written to {output_path}")


if __name__ == "__main__":
    main()
