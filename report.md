# GEMM + Softmax TileLang 实验报告

## 1. 问题与实现

目标计算为 `softmax(A @ B)`。输入是 FP16，GEMM 用 FP32 累加，最后输出 FP16。

- Unfused：第一个 kernel 计算 GEMM 并把 `C` 写入 global memory；第二个 kernel 读取 `C` 并做 Softmax。
- Fused：在同一 kernel 中完成 GEMM、max reduction、exp、sum reduction 和 normalize，只写回最终结果。

当前 fused 实现要求一个 block 持有整行，因此 `block_N=N`。这不是普适的大 `N` 实现，而是用来观察融合、中间数据落地与配置搜索的最小完整系统。

## 2. 实验方法

- Shape: `M=1024, N=256, K=1024`
- GPU: NVIDIA GeForce RTX 4090 D, SM 8.9
- TileLang: 0.1.13
- PyTorch: 2.12.1+cu130
- 计时：20 次预热，200 次 CUDA Event 计时，取中位数
- 正确性：与 `softmax(A.float() @ B.float())` 对比，`rtol=2e-2, atol=2e-2`

搜索空间是 `block_M=[16,32,64]`、`block_K=[16,32,64]`、`threads=[128,256]`、`num_stages=[1,2,3]`，共 54 组。
`block_N` 因算法约束固定为 256，不是虚假调优参数。

每个配置都在独立 Python 进程中编译，并设置 `TILELANG_DISABLE_CACHE=1`。这一点很重要：它防止某个配置意外复用旧二进制，
也暴露了真实的 reduction layout lowering 失败。

## 3. 结果

| 版本 | 延迟 (ms) | 相对 PyTorch | max abs error |
|---|---:|---:|---:|
| PyTorch eager | 0.017408 | 1.000x | 0.0144043 |
| TileLang unfused | 0.046080 | 0.378x | 0.0144043 |
| TileLang fused default | 0.039936 | 0.436x | 0.0004883 |
| TileLang fused tuned | 0.031744 | 0.548x | 0.0004883 |

最佳配置：

```text
block_M=32
block_N=256
block_K=64
threads=256
num_stages=2
```

它已在额外两个新进程中重复冷编译、执行和校验，两次均为 `0.031744 ms`。

## 4. 解读

1. Tuned fused 相比 unfused 延迟降低 31.1%。这与减少一次 kernel launch、不再把 GEMM 中间矩阵写回后重读的设计一致。
2. Tuned fused 相比 default fused 延迟降低 20.5%。配置搜索不只是形式上的网格，tile、线程数和 pipeline stage 确实改变了实际延迟。
3. Fused 误差更小，因为 GEMM 结果保留为 FP32 fragment 后直接进入 Softmax；unfused 在两个 kernel 之间把中间结果截断为 FP16。
4. Tuned fused 仍比 PyTorch 慢 82.4%。PyTorch 调用的是成熟 CUDA 库与经过广泛调优的 kernel；当前 TileLang 实现的意义是证明端到端方法，不是声称已取代库实现。

## 5. 产物

`dumps/manifest.json` 记录了 shape、版本、最佳配置和所有产物大小。每个 kernel 都导出：

- `*.tir`：TileLang 解析后的 PrimFunc/TIR。
- `*_device.cu`：TileLang CUDA CodeGen 生成的 device 代码。
- `*_host.cc`：负责参数封装和 kernel launch 的 host wrapper。
- `*.so`：nvcc 和 host toolchain 生成的可加载执行模块。

本 CUDA 路径未通过 TileLang Python API 稳定暴露 LLVM IR，因此报告只列出实际生成并验证过的产物。

## 6. 限制与下一步

- 54 组中有 34 组被 TileLang reduction layout lowering 拒绝，说明搜索空间应进一步加入静态 layout 可行性剪枝。
- Full-row Softmax 使 `block_N=N`，不能扩展到很大 `N`。下一版应改为 online Softmax，分块更新 running max 和 running sum。
- 需要补充更多 shape、冷/热 cache、频率锁定和 Nsight Compute 计数器，才能对 bank conflict、occupancy 和寄存器压力做定量归因。

## 7. 复现

```bash
source .venv/bin/activate
python run_pipeline.py
```

详细原始数据位于 `results/benchmark.csv` 和 `results/tuning_log.csv`。
