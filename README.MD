# GEMM + Softmax 融合算子性能分析与调优（基于 TileLang）

## 项目背景

在自研 AI 芯片公司实习期间，围绕 TileLang 算子开发与编译流程展开，梳理了从 DSL、TIR、
MLIR 到 LLVM IR、目标文件及运行时执行的完整链路。本项目基于开源 TileLang 框架，
独立复现并深入分析 GEMM+Softmax 融合算子的实现与优化过程，作为该链路知识的落地实践。

## 目标

1. 实现并对比 baseline（PyTorch eager）/ unfused（TileLang 分离 kernel）/
   fused（TileLang 融合 kernel）三种版本的性能
2. 通过 TIR / LLVM IR 中间产物分析，解释融合前后的差异根因
3. 对 tile size / thread block 配置做网格搜索调优，给出量化的调优前后对比

## 环境

- GPU: 2 x NVIDIA GeForce RTX 4090 D（单卡 24 GB，Compute Capability 8.9）
- NVIDIA Driver: 580.142
- CUDA: 13.0（驱动支持版本及 PyTorch CUDA Runtime；当前 PATH 中没有独立的 `nvcc`）
- Python: 3.12.3
- TileLang: 0.1.11（`/root/test/tilelang`，commit `cd5e8f2c`）
- PyTorch: 2.12.1+cu130（系统 Python 环境）

> 说明：`/root/test/tilelang` 当前只有源码，尚未生成 `build/lib` 和 `build/tvm`
> 构建产物，因此暂时不能直接导入。现有可正常导入的 CAISA 虚拟环境位于
> `/root/test/tilelang-caisa/tilelang-caisa/.venv-caisa`，其中 TileLang 版本为
> `0.1.11+cuda.gite131b0dc`，PyTorch 版本为 `2.9.1+cu130`。

## 项目结构

```
.
├── bench_harness.py        # baseline / unfused / fused 三版本延迟对比
├── tune_gemm_softmax.py    # tile size 网格搜索调优
├── dumps/                  # TIR / LLVM IR / CUDA C 中间产物
├── results/                # benchmark 与调优结果 csv + 图表
└── report.md                # 完整技术报告
```

## 结果概览

| 版本 | 延迟 (ms) | 相对 baseline 提速 |
|---|---|---|
| baseline_torch | TODO | 1.0x |
| unfused_tilelang | TODO | TODO |
| fused_tilelang（调优前） | TODO | TODO |
| fused_tilelang（调优后） | TODO | TODO |

## 编译链路走读

从 DSL 到硬件执行分层说明本项目的融合优化分别作用在哪一层：

- **DSL 层**：TODO（描述融合写法相比分离写法的代码结构差异）
- **TIR 层**：TODO（描述 dump 出的 TIR 中显存分配、循环结构的变化）
- **CodeGen 层**：TODO（描述生成的 CUDA C / LLVM IR 中 kernel launch 次数、
  shared memory 使用的变化）
- **硬件执行层**：TODO（结合 register / shared memory 配置，解释性能差异的
  物理根因，如 bank conflict、occupancy、访存合并）

## 后续可做方向

- 扩展到更多 shape / dtype 组合的调优
- 尝试其他后端（如 NPU / RISC-V）下的对比
- 引入量化（dequant GEMM）场景
