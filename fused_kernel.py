"""
Fused 版本: GEMM 和 Softmax 融合进同一个 kernel

关键设计约束(务必写进报告里):
  Softmax 要做行归一化, 必须先看到整行的值才能算 max 和 sum。
  所以这里 block_N 被迫等于 N (每个 thread block 一次性拥有完整的一行),
  不能像 unfused 版本里的 matmul 那样自由分块 N 维度。

  这意味着:
    - N 较小/中等时: 融合明显划算, 省掉 C 写回+读回 global memory 的一次
      完整往返, shared memory/寄存器压力也可控。
    - N 很大时: block_N = N 可能导致 shared memory 或寄存器溢出
      (block_M * N * dtype_size 超过单个 SM 的 shared memory 容量,
      在 4090D/Ada 架构上单个 block 可用 shared memory 上限明显低于
      数据中心卡, 这个上限决定了你能把 block_M 开多大)。
      这种情况下需要 online softmax(类似 FlashAttention 的流式做法)
      才能在分块的同时保持融合, 这是一个合理的后续优化方向, 但不在
      这版实现范围内。

  这个 trade-off 正是你在报告里论证"融合是否划算"时最有分量的一段。
"""

import torch
import tilelang
import tilelang.language as T


def make_fused_gemm_softmax(M, N, K, block_M=32, block_K=32,
                             dtype="float16", accum_dtype="float32",
                             threads=128, num_stages=3):
    """
    单个 kernel:
      1. 沿 K 维度做 Pipelined 归约, 累加出整行 (block_M, N) 的 GEMM 结果,
         全程留在 shared memory / fragment 里, 不写回 global memory
      2. 直接在同一个 kernel 内完成 row-wise softmax (reduce_max -> exp ->
         reduce_sum -> normalize)
      3. 只在最后写一次最终结果 O, 相比 unfused 版本少了一次 C 的
         写回+读回

    注意 block_N 没有作为参数暴露出来, 因为这里固定等于 N —— 这就是
    上面文档字符串里说的"融合被迫牺牲的 tiling 自由度"。
    """

    @tilelang.jit(out_idx=[-1])
    def kernel():
        @T.prim_func
        def main(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((K, N), dtype),
            O: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(T.ceildiv(M, block_M), threads=threads) as by:
                A_s = T.alloc_shared((block_M, block_K), dtype)
                B_s = T.alloc_shared((block_K, N), dtype)
                acc = T.alloc_fragment((block_M, N), accum_dtype)

                row_max = T.alloc_fragment((block_M,), accum_dtype)
                row_sum = T.alloc_fragment((block_M,), accum_dtype)
                O_cast = T.alloc_fragment((block_M, N), dtype)

                # --- 阶段一: GEMM, 沿 K 归约, 结果留在 acc (fragment), 不落地 global memory ---
                T.clear(acc)
                for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                    T.copy(A[by * block_M, ko * block_K], A_s)
                    T.copy(B[ko * block_K, 0], B_s)
                    T.gemm(A_s, B_s, acc)

                # --- 阶段二: 直接在 acc 上做 softmax, 全程寄存器/shared memory 内完成 ---
                T.reduce_max(acc, row_max, dim=1, clear=True)
                for i, j in T.Parallel(block_M, N):
                    acc[i, j] = T.exp(acc[i, j] - row_max[i])
                T.reduce_sum(acc, row_sum, dim=1, clear=True)
                for i, j in T.Parallel(block_M, N):
                    acc[i, j] = acc[i, j] / row_sum[i]

                # --- 只在这里写一次 global memory ---
                T.copy(acc, O_cast)
                T.copy(O_cast, O[by * block_M, 0])

        return main

    return kernel()


def fused_gemm_softmax(M, N, K, block_M=32, block_K=32,
                        dtype="float16", accum_dtype="float32",
                        threads=128, num_stages=3):
    """
    给 bench_harness.py 里 fused_tilelang() 用的接口: callable(A, B) -> O,
    内部只有一次 kernel launch。
    """
    kernel = make_fused_gemm_softmax(
        M,
        N,
        K,
        block_M=block_M,
        block_K=block_K,
        dtype=dtype,
        accum_dtype=accum_dtype,
        threads=threads,
        num_stages=num_stages,
    )

    def run(A, B):
        return kernel(A, B)

    return run


if __name__ == "__main__":
    # 使用能在 RTX 4090 D 上稳定直接运行的自检规模。
    # N=1024、block_M=32 会让当前实现的单个 block 超过动态共享内存上限。
    M, N, K = 128, 128, 128
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)

    fn = fused_gemm_softmax(M, N, K, block_M=16, block_K=32)
    O = fn(A, B)

    ref = torch.softmax((A.float() @ B.float()), dim=-1).half()
    torch.testing.assert_close(O, ref, rtol=2e-2, atol=2e-2)
    print("fused GEMM+Softmax 正确性校验通过")

    # 提示: 如果这里报 shared memory 或寄存器相关的编译/运行错误,
    # 大概率是 block_M * N 超过了单卡可用容量, 调小 block_M 或换更小的 N
    # 复现, 这个报错本身就是报告里"融合的 tiling 限制"这段的实证材料。
