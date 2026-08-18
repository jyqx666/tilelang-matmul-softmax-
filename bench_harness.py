"""
GEMM + Softmax 融合算子 benchmark harness

用法:
    python bench_harness.py --M 4096 --N 4096 --K 4096

依赖:
    pip install torch tilelang

结构:
    - baseline_torch:   PyTorch eager GEMM + Softmax
    - unfused_tilelang:  TileLang 分别实现 GEMM kernel 和 Softmax kernel
    - fused_tilelang:    TileLang 融合 GEMM+Softmax 为单个 kernel

三者跑同一组 shape，输出延迟(ms)对比，并保存为 results.csv 方便画图。
"""

import argparse
import csv
import time
import torch

# TODO: 环境装好后取消注释
# import tilelang
# import tilelang.language as T


def baseline_torch(M, N, K, warmup=10, iters=100, device="cuda"):
    a = torch.randn(M, K, device=device, dtype=torch.float16)
    b = torch.randn(K, N, device=device, dtype=torch.float16)

    def run():
        c = a @ b
        return torch.softmax(c, dim=-1)

    for _ in range(warmup):
        run()
    torch.cuda.synchronize()

    start = time.time()
    for _ in range(iters):
        run()
    torch.cuda.synchronize()
    elapsed_ms = (time.time() - start) / iters * 1000
    return elapsed_ms


def unfused_tilelang(M, N, K, warmup=10, iters=100):
    """
    TODO: 分别实现:
      1. tilelang GEMM kernel (A @ B -> C, 写回 global memory)
      2. tilelang Softmax kernel (读 C, 算 softmax, 写回 global memory)
    两次 kernel launch，中间有一次显存往返。
    先参考官方 example: https://github.com/tile-ai/tilelang/tree/main/examples
    """
    raise NotImplementedError("接入 TileLang GEMM example 后实现")


def fused_tilelang(M, N, K, warmup=10, iters=100):
    """
    TODO: 融合版本 —— GEMM 的结果直接在 shared memory / register 里接 Softmax，
    不写回 global memory 再读出来，减少一次显存读写。

    关键对比点:
      - kernel launch 次数: 2 -> 1
      - global memory 读写次数
      - 是否需要额外的 shared memory 存 GEMM 中间结果做 row-wise softmax reduce
    """
    raise NotImplementedError("实现融合 kernel 后填充")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=4096)
    parser.add_argument("--N", type=int, default=4096)
    parser.add_argument("--K", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out", type=str, default="results.csv")
    args = parser.parse_args()

    results = []

    print(f"Running baseline (PyTorch) M={args.M} N={args.N} K={args.K} ...")
    t_baseline = baseline_torch(args.M, args.N, args.K, args.warmup, args.iters)
    results.append(("baseline_torch", args.M, args.N, args.K, t_baseline))
    print(f"  baseline_torch: {t_baseline:.4f} ms")

    # 环境接入 TileLang 后取消注释
    # print("Running unfused TileLang ...")
    # t_unfused = unfused_tilelang(args.M, args.N, args.K, args.warmup, args.iters)
    # results.append(("unfused_tilelang", args.M, args.N, args.K, t_unfused))
    # print(f"  unfused_tilelang: {t_unfused:.4f} ms")
    #
    # print("Running fused TileLang ...")
    # t_fused = fused_tilelang(args.M, args.N, args.K, args.warmup, args.iters)
    # results.append(("fused_tilelang", args.M, args.N, args.K, t_fused))
    # print(f"  fused_tilelang: {t_fused:.4f} ms")

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "M", "N", "K", "latency_ms"])
        writer.writerows(results)

    print(f"\n结果已保存到 {args.out}")


if __name__ == "__main__":
    main()