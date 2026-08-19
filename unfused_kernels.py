"""
Unfused 版本: GEMM 和 Softmax 是两个独立 kernel

流程: A @ B -> C (写回 global memory) -> 读 C 做 row-wise softmax -> O

kernel launch 次数: 2
C 这个中间结果要完整写一次、再完整读一次 global memory,这是相比 fused 版本
多出来的显存带宽开销,也是我们要在 benchmark 里量化的东西。

注意: TileLang API 迭代较快,以下代码基于 v0.1.13 文档写法。如果你环境里的
版本 API 有出入(尤其是 T.gemm / T.reduce_max 的参数),优先以
`python -c "import tilelang; print(tilelang.__version__)"` 的实际版本
和本地 examples/ 目录下的代码为准,让 Claude Code 在你的环境里现场核对修正。
"""

import torch
import tilelang
import tilelang.language as T


def make_matmul(M, N, K, block_M=128, block_N=128, block_K=32,
                 dtype="float16", accum_dtype="float32", threads=128, num_stages=3):
    """
    标准 tiled GEMM: A (M,K) @ B (K,N) -> C (M,N)
    N 维度自由分块 (block_N 可以远小于 N),这是 unfused 版本相比 fused 版本
    在 tiling 空间上更自由的地方。
    """

    @tilelang.jit(out_idx=[-1])
    def kernel():
        @T.prim_func
        def main(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((K, N), dtype),
            C: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
                A_s = T.alloc_shared((block_M, block_K), dtype)
                B_s = T.alloc_shared((block_K, block_N), dtype)
                C_f = T.alloc_fragment((block_M, block_N), accum_dtype)
                C_cast = T.alloc_fragment((block_M, block_N), dtype)

                T.clear(C_f)
                for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                    T.copy(A[by * block_M, ko * block_K], A_s)
                    T.copy(B[ko * block_K, bx * block_N], B_s)
                    T.gemm(A_s, B_s, C_f)

                T.copy(C_f, C_cast)
                T.copy(C_cast, C[by * block_M, bx * block_N])

        return main

    return kernel()


def make_softmax(M, N, block_M=32, dtype="float16", accum_dtype="float32", threads=128):
    """
    row-wise softmax: 每个 block 处理 block_M 行, 每行整行 N 读进来做两遍归约
    (先 reduce_max 数值稳定, 再 reduce_sum), 是标准的两遍 softmax 写法。
    """

    @tilelang.jit(out_idx=[-1])
    def kernel():
        @T.prim_func
        def main(
            X: T.Tensor((M, N), dtype),
            O: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(T.ceildiv(M, block_M), threads=threads) as bx:
                X_s = T.alloc_shared((block_M, N), dtype)
                X_f = T.alloc_fragment((block_M, N), accum_dtype)
                row_max = T.alloc_fragment((block_M,), accum_dtype)
                row_sum = T.alloc_fragment((block_M,), accum_dtype)
                O_cast = T.alloc_fragment((block_M, N), dtype)

                T.copy(X[bx * block_M, 0], X_s)
                T.copy(X_s, X_f)

                T.reduce_max(X_f, row_max, dim=1, clear=True)
                for i, j in T.Parallel(block_M, N):
                    X_f[i, j] = T.exp(X_f[i, j] - row_max[i])
                T.reduce_sum(X_f, row_sum, dim=1, clear=True)
                for i, j in T.Parallel(block_M, N):
                    X_f[i, j] = X_f[i, j] / row_sum[i]

                T.copy(X_f, O_cast)
                T.copy(O_cast, O[bx * block_M, 0])

        return main

    return kernel()


def unfused_gemm_softmax(M, N, K, block_M=128, block_N=128, block_K=32,
                          softmax_block_M=32, dtype="float16", accum_dtype="float32",
                          threads=128, num_stages=3, softmax_threads=None):
    """
    组合成 bench_harness.py 里 unfused_tilelang() 需要的接口:
    返回一个 callable(A, B) -> O, 内部两次 kernel launch。
    """
    matmul = make_matmul(
        M,
        N,
        K,
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        dtype=dtype,
        accum_dtype=accum_dtype,
        threads=threads,
        num_stages=num_stages,
    )
    softmax = make_softmax(
        M,
        N,
        block_M=softmax_block_M,
        dtype=dtype,
        accum_dtype=accum_dtype,
        threads=softmax_threads or threads,
    )

    def run(A, B):
        C = matmul(A, B)      # kernel launch 1, C 写回 global memory
        O = softmax(C)        # kernel launch 2, 重新从 global memory 读 C
        return O

    return run


if __name__ == "__main__":
    # 正确性自检
    M, N, K = 1024, 1024, 1024
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)

    fn = unfused_gemm_softmax(M, N, K)
    O = fn(A, B)

    ref = torch.softmax((A.float() @ B.float()), dim=-1).half()
    torch.testing.assert_close(O, ref, rtol=2e-2, atol=2e-2)
    print("unfused GEMM+Softmax 正确性校验通过")
