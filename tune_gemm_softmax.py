"""
Tile size / thread block 配置网格搜索

用法:
    python tune_gemm_softmax.py --M 4096 --N 4096 --K 4096

思路:
    对 fused GEMM+Softmax kernel 的 block_M, block_N, block_K, thread 数
    做网格搜索，记录每组配置的延迟，找出当前硬件上的最优配置。

    搜索结果存成 tuning_log.csv，用于:
      1. 报告里画"调优前 -> 调优后"对比曲线
      2. 分析为什么某些配置更快（寄存器占用 / shared memory bank conflict / occupancy）
"""

import argparse
import csv
import itertools
import time

# TODO: 环境装好后取消注释
import tilelang
import tilelang.language as T


# 候选配置空间，先给一组常见起点，后续根据实际硬件（SM 数、shared memory 大小、
# 寄存器文件大小）调整范围，避免无意义的组合把网格搜索时间浪费掉
BLOCK_M_CANDIDATES = [32, 64, 128]
BLOCK_N_CANDIDATES = [32, 64, 128]
BLOCK_K_CANDIDATES = [16, 32, 64]
THREADS_CANDIDATES = [128, 256]


def build_and_bench(M, N, K, block_m, block_n, block_k, threads, iters=50):
    """
    TODO:
      1. 用当前配置构建 fused kernel (tilelang.compile / JIT)
      2. 正确性校验（和 torch 结果对比，允许一定数值误差）
      3. 跑 iters 次取平均延迟
      4. 捕获编译失败 / shared memory 超限等异常，返回 None 表示该配置不可行
    """
    raise NotImplementedError("接入 TileLang kernel 构建逻辑后实现")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=4096)
    parser.add_argument("--N", type=int, default=4096)
    parser.add_argument("--K", type=int, default=4096)
    parser.add_argument("--out", type=str, default="tuning_log.csv")
    args = parser.parse_args()

    configs = list(itertools.product(
        BLOCK_M_CANDIDATES, BLOCK_N_CANDIDATES, BLOCK_K_CANDIDATES, THREADS_CANDIDATES
    ))
    print(f"共 {len(configs)} 组候选配置")

    results = []
    best = None

    for i, (bm, bn, bk, th) in enumerate(configs):
        print(f"[{i+1}/{len(configs)}] block_M={bm} block_N={bn} block_K={bk} threads={th} ...", end=" ")
        try:
            latency = build_and_bench(args.M, args.N, args.K, bm, bn, bk, th)
        except NotImplementedError:
            print("跳过 (kernel 构建逻辑未实现)")
            continue
        except Exception as e:
            # 常见失败原因: shared memory 超限、寄存器溢出导致 occupancy 过低而被判定不可行等
            print(f"失败: {e}")
            latency = None

        results.append((bm, bn, bk, th, latency))
        if latency is not None:
            print(f"{latency:.4f} ms")
            if best is None or latency < best[-1]:
                best = (bm, bn, bk, th, latency)
        else:
            print("不可行")

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["block_M", "block_N", "block_K", "threads", "latency_ms"])
        writer.writerows(results)

    print(f"\n结果已保存到 {args.out}")
    if best:
        print(f"最优配置: block_M={best[0]} block_N={best[1]} block_K={best[2]} "
              f"threads={best[3]} -> {best[4]:.4f} ms")


if __name__ == "__main__":
    main()