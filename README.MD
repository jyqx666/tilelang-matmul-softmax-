# GEMM + Softmax 融合算子性能分析与调优（TileLang）

## 项目目标

本项目用 TileLang 实现 GEMM + row-wise Softmax，对比四种路径：

1. PyTorch eager baseline。
2. TileLang unfused：GEMM 和 Softmax 分为两个 kernel。
3. TileLang fused default：单 kernel，使用固定初始配置。
4. TileLang fused tuned：对可编译配置搜索后的最佳单 kernel。

除性能数据外，项目会导出 TileLang TIR、device CUDA、host wrapper 和可加载 `.so`，
用于对照 DSL 到 GPU 可执行产物的编译链路。

## 已验证环境

- GPU: NVIDIA GeForce RTX 4090 D（24 GB，Compute Capability 8.9）
- Driver: 580.142
- Python: 3.12.3
- PyTorch: 2.12.1+cu130
- TileLang: 0.1.13
- CUDA Runtime: 13.0.96
- nvcc: 13.0.88

## 完整运行

完成环境安装后，只需要运行 `run_pipeline.py`，无需手动执行其他 Python 文件：

```bash
cd "/root/test/tilelang matmul+softmax自动调优"
source .venv/bin/activate
python run_pipeline.py
```

`run_pipeline.py` 是项目的完整流程入口，会自动依次完成：

1. 检查 unfused kernel 的正确性。
2. 检查 fused kernel 的正确性。
3. 编译并测试 54 组 fused kernel 配置，选出当前设备和输入 shape 下的最快有效配置。
4. 对 PyTorch、TileLang unfused、fused default 和 fused tuned 四种实现进行正式 benchmark。
5. 将调优记录和性能结果写入 `results/`，将 TIR、CUDA、host wrapper、`.so` 等编译产物写入 `dumps/`。

调优器会为每组配置启动独立 Python 进程，并关闭 TileLang kernel cache，防止旧二进制污染结果。流程中的任意步骤失败时，`run_pipeline.py` 会立即停止并显示对应错误，不会继续使用无效或过期的结果。

## 实测结果

正式 shape 为 `M=1024, N=256, K=1024`，FP16 输入、FP32 累加，20 次预热、200 次 CUDA Event 计时取中位数。

| 版本 | 延迟 (ms) | 相对 PyTorch | 最大绝对误差 |
|---|---:|---:|---:|
| PyTorch eager | 0.017408 | 1.000x | 0.0144043 |
| TileLang unfused | 0.046080 | 0.378x | 0.0144043 |
| TileLang fused default | 0.039936 | 0.436x | 0.0004883 |
| TileLang fused tuned | 0.031744 | 0.548x | 0.0004883 |

最佳配置为 `block_M=32, block_N=256, block_K=64, threads=256, num_stages=2`。调优后相比：

- unfused 延迟降低 31.1%，即 1.45x 加速。
- fused default 延迟降低 20.5%，即 1.26x 加速。
- 仍比 PyTorch eager 慢 82.4%，因此本项目证明了融合与配置搜索有效，但没有证明实现已超过成熟库。

原始数据见 `results/benchmark.csv` 和 `results/tuning_log.csv`。搜索的 54 组中，20 组完成独立编译与校验，
34 组因 TileLang reduction layout lowering 约束失败，失败原因也已写入 CSV。

## 编译链路观察

- DSL：unfused 有 GEMM/Softmax 两个 `T.prim_func`；fused 在一个 `T.prim_func` 中连续执行。
- TIR：unfused 的 GEMM 结果写回 global memory，Softmax 再读回；fused 的中间结果保留在 fragment。
- CodeGen：TileLang CUDA 后端生成 device CUDA 和 host wrapper，nvcc 将其构建为可加载 `.so`。
- GPU：fused 将两次 kernel launch 减为一次，并省去 GEMM 中间矩阵的一次写回和读回。

当前 CUDA 执行路径没有向 Python API 稳定暴露 LLVM IR，因此本项目不伪造 `.ll` 产物，而是保存实际可获得的 TIR/CUDA/host/`.so`。

## 项目结构

```text
.
├── fused_kernel.py
├── unfused_kernels.py
├── bench_harness.py
├── tune_gemm_softmax.py
├── tune_worker.py
├── dump_artifacts.py
├── run_pipeline.py
├── requirements.txt
├── results/
├── dumps/
└── report.md
```

## 当前边界

- fused 为了做 row-wise Softmax，强制 `block_N=N`；`N` 增大会快速增加 shared memory 和寄存器压力。
- 当前 kernel 要求 `M/N/K` 为 16 的倍数，且没有为边界 tile 加 predicate。
- 这是单 shape、单 GPU 的实验，不能将结果外推到其他 shape 或硬件。
- 如要支持更大 `N`，下一步应实现 online Softmax，而不是继续扩大 full-row fragment。
