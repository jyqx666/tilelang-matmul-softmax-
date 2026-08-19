"""Compile and measure one unfused GEMM or Softmax configuration."""

from __future__ import annotations

import argparse
import json

import tilelang
import torch

from bench_harness import benchmark_cuda, make_inputs, validate_output
from tune_unfused import RESULT_PREFIX
from unfused_kernels import make_matmul, make_softmax


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("matmul", "softmax"), required=True)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--K", type=int, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--block-m", type=int, required=True)
    parser.add_argument("--block-n", type=int, required=True)
    parser.add_argument("--block-k", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--num-stages", type=int, required=True)
    parser.add_argument("--scale-logits", action="store_true")
    args = parser.parse_args()

    tilelang.disable_cache()
    try:
        with torch.cuda.device(args.device):
            a, b = make_inputs(args.M, args.N, args.K, args.seed, args.scale_logits)
            if args.component == "matmul":
                kernel = make_matmul(
                    args.M,
                    args.N,
                    args.K,
                    block_M=args.block_m,
                    block_N=args.block_n,
                    block_K=args.block_k,
                    threads=args.threads,
                    num_stages=args.num_stages,
                )
                reference = (a.float() @ b.float()).half()
                run = lambda: kernel(a, b)
                output = run()
                torch.testing.assert_close(output, reference, rtol=2e-2, atol=2e-2)
                max_abs_error = float((output.float() - reference.float()).abs().max().item())
            else:
                x = a @ b
                kernel = make_softmax(
                    args.M,
                    args.N,
                    block_M=args.block_m,
                    threads=args.threads,
                )
                reference = torch.softmax(x.float(), dim=-1).half()
                run = lambda: kernel(x)
                max_abs_error = validate_output(run(), reference)
            latency = benchmark_cuda(run, warmup=args.warmup, iters=args.iters)
        result = {
            "status": "ok",
            "latency_ms": latency,
            "max_abs_error": max_abs_error,
        }
    except Exception as error:
        result = {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}".replace("\n", " ")[:500],
        }
    print(RESULT_PREFIX + json.dumps(result))


if __name__ == "__main__":
    main()
