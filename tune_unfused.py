"""Tune the unfused GEMM and Softmax kernels in isolated worker processes."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch


MATMUL_BLOCK_M = [32, 64, 128]
MATMUL_BLOCK_N = [64, 128]
MATMUL_BLOCK_K = [16, 32, 64]
MATMUL_THREADS = [128, 256]
MATMUL_STAGES = [1, 2, 3]
SOFTMAX_BLOCK_M = [8, 16, 32]
SOFTMAX_THREADS = [128, 256]
RESULT_PREFIX = "TILELANG_UNFUSED_TUNE_RESULT="


def _run_worker(
    component: str,
    M: int,
    N: int,
    K: int,
    device: int,
    seed: int,
    warmup: int,
    iters: int,
    block_m: int,
    block_n: int,
    block_k: int,
    threads: int,
    num_stages: int,
    scale_logits: bool,
) -> dict[str, object]:
    command = [
        sys.executable,
        str(Path(__file__).with_name("tune_unfused_worker.py")),
        "--component",
        component,
        "--M",
        str(M),
        "--N",
        str(N),
        "--K",
        str(K),
        "--device",
        str(device),
        "--seed",
        str(seed),
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
        "--block-m",
        str(block_m),
        "--block-n",
        str(block_n),
        "--block-k",
        str(block_k),
        "--threads",
        str(threads),
        "--num-stages",
        str(num_stages),
    ]
    if scale_logits:
        command.append("--scale-logits")
    environment = dict(os.environ)
    environment["TILELANG_DISABLE_CACHE"] = "1"
    completed = subprocess.run(command, capture_output=True, text=True, env=environment)
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line.removeprefix(RESULT_PREFIX))
    message = completed.stderr.strip() or completed.stdout.strip() or f"worker exited {completed.returncode}"
    return {"status": "failed", "error": message[-500:]}


def _candidate_rows() -> list[tuple[str, int, int, int, int, int]]:
    matmul = [
        ("matmul", block_m, block_n, block_k, threads, stages)
        for block_m, block_n, block_k, threads, stages in itertools.product(
            MATMUL_BLOCK_M,
            MATMUL_BLOCK_N,
            MATMUL_BLOCK_K,
            MATMUL_THREADS,
            MATMUL_STAGES,
        )
    ]
    softmax = [
        ("softmax", block_m, 0, 0, threads, 0)
        for block_m, threads in itertools.product(SOFTMAX_BLOCK_M, SOFTMAX_THREADS)
    ]
    return matmul + softmax


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=1024)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out", default="results/unfused_tuning_log.csv")
    parser.add_argument("--scale-logits", action="store_true")
    parser.add_argument("--finalists", type=int, default=5)
    parser.add_argument("--finalist-repeats", type=int, default=3)
    args = parser.parse_args()
    if args.device < 0 or args.device >= torch.cuda.device_count():
        raise ValueError(
            f"CUDA device {args.device} is unavailable; detected {torch.cuda.device_count()} devices"
        )

    candidates = _candidate_rows()
    print(
        f"Searching {len(candidates)} unfused component configurations "
        f"({len(candidates) - 6} GEMM + 6 Softmax) on cuda:{args.device}."
    )
    rows: list[dict[str, object]] = []
    for index, (component, block_m, block_n, block_k, threads, stages) in enumerate(
        candidates, start=1
    ):
        label = (
            f"[{index:03d}/{len(candidates)}] {component} block_M={block_m} "
            f"block_N={block_n or '-'} block_K={block_k or '-'} "
            f"threads={threads} stages={stages or '-'}"
        )
        result = _run_worker(
            component,
            args.M,
            args.N,
            args.K,
            args.device,
            args.seed,
            args.warmup,
            args.iters,
            block_m,
            block_n,
            block_k,
            threads,
            stages,
            args.scale_logits,
        )
        row: dict[str, object] = {
            "component": component,
            "M": args.M,
            "N": args.N,
            "K": args.K,
            "device_id": args.device,
            "device_name": torch.cuda.get_device_name(args.device),
            "input_scale": "1/sqrt(K)" if args.scale_logits else "none",
            "block_M": block_m,
            "block_N": block_n or "",
            "block_K": block_k or "",
            "threads": threads,
            "num_stages": stages or "",
            "latency_ms": "",
            "max_abs_error": "",
            "status": "failed",
            "error": "",
            "validation_latencies_ms": "",
            "validated_latency_ms": "",
            "stable": "no",
            "validation_error": "",
        }
        if result.get("status") == "ok":
            row.update(
                latency_ms=f"{float(result['latency_ms']):.9f}",
                max_abs_error=f"{float(result['max_abs_error']):.9g}",
                status="ok",
            )
            print(f"{label}: {float(result['latency_ms']):.6f} ms")
        else:
            row["error"] = str(result.get("error", "unknown worker failure"))[:500]
            print(f"{label}: failed")
        rows.append(row)

    for component in ("matmul", "softmax"):
        valid = [row for row in rows if row["component"] == component and row["status"] == "ok"]
        if not valid:
            raise RuntimeError(f"no valid {component} configuration")
        finalists = sorted(valid, key=lambda row: float(row["latency_ms"]))[: args.finalists]
        for index, row in enumerate(finalists, start=1):
            latencies: list[float] = []
            for _ in range(args.finalist_repeats):
                result = _run_worker(
                    component,
                    args.M,
                    args.N,
                    args.K,
                    args.device,
                    args.seed,
                    args.warmup,
                    args.iters,
                    int(row["block_M"]),
                    int(row["block_N"] or 0),
                    int(row["block_K"] or 0),
                    int(row["threads"]),
                    int(row["num_stages"] or 0),
                    args.scale_logits,
                )
                if result.get("status") != "ok":
                    row["validation_error"] = str(result.get("error", "unknown failure"))[:500]
                    break
                latencies.append(float(result["latency_ms"]))
            row["validation_latencies_ms"] = json.dumps(latencies)
            if len(latencies) == args.finalist_repeats:
                row["validated_latency_ms"] = f"{statistics.median(latencies):.9f}"
                row["stable"] = "yes"
            print(
                f"{component} finalist {index}/{len(finalists)} block_M={row['block_M']} "
                f"block_N={row['block_N'] or '-'} block_K={row['block_K'] or '-'} "
                f"threads={row['threads']} stages={row['num_stages'] or '-'}: "
                f"{row['validated_latency_ms'] or 'unstable'}"
            )
        stable = [row for row in finalists if row["stable"] == "yes"]
        if not stable:
            raise RuntimeError(f"no {component} finalist passed all independent validation runs")
        best = min(stable, key=lambda row: float(row["validated_latency_ms"]))
        print(
            f"Validated best {component}: block_M={best['block_M']} block_N={best['block_N'] or '-'} "
            f"block_K={best['block_K'] or '-'} threads={best['threads']} "
            f"stages={best['num_stages'] or '-'} -> {best['validated_latency_ms']} ms"
        )

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Unfused tuning log written to {output_path}")


if __name__ == "__main__":
    main()
