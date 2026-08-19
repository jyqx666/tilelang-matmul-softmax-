"""Compile and benchmark exactly one tuning configuration in a fresh process."""

from __future__ import annotations

import argparse
import json

import tilelang
import torch

from tune_gemm_softmax import RESULT_PREFIX, build_and_bench


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--K", type=int, required=True)
    parser.add_argument("--block-m", type=int, required=True)
    parser.add_argument("--block-k", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--num-stages", type=int, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--scale-logits", action="store_true")
    args = parser.parse_args()

    tilelang.disable_cache()
    try:
        with torch.cuda.device(args.device):
            latency, max_abs_error = build_and_bench(
                args.M,
                args.N,
                args.K,
                args.block_m,
                args.block_k,
                args.threads,
                args.num_stages,
                seed=args.seed,
                warmup=args.warmup,
                iters=args.iters,
                scale_logits=args.scale_logits,
            )
            properties = torch.cuda.get_device_properties(args.device)
        result = {
            "status": "ok",
            "latency_ms": latency,
            "max_abs_error": max_abs_error,
            "device_uuid": str(properties.uuid),
        }
    except Exception as error:
        message = f"{type(error).__name__}: {error}".replace("\n", " ")
        result = {"status": "failed", "error": message[:500]}
    print(RESULT_PREFIX + json.dumps(result))


if __name__ == "__main__":
    main()
