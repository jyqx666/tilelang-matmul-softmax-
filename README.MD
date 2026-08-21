# GEMM + Softmax 融合算子性能分析与调优（TileLang）

## 项目目标

本项目用 TileLang 实现 `softmax(A @ B)`，通过可复现实验回答两个问题：

1. fused 与 unfused 都经过调优后，融合是否仍然更快？
2. 小 shape 上的结论是否可能被 kernel launch 等固定开销主导？

实验比较五种路径：PyTorch eager、TileLang unfused default/tuned、TileLang fused default/tuned。项目同时可导出 TIR、device CUDA、host wrapper 和可加载 `.so`，用于观察 DSL 到 GPU 可执行产物的编译链路。

## 已验证环境

- GPU: NVIDIA GeForce RTX 4090 D（24 GB，Compute Capability 8.9）
- Driver: 580.142
- Python: 3.12.3
- PyTorch: 2.12.1+cu130
- TileLang: 0.1.13
- CUDA Runtime: 13.0.96
- nvcc: 13.0.88

## 完整运行

```bash
cd "/path/to/tilelang-matmul-softmax-autotuning"
source .venv/bin/activate
python run_pipeline.py
```

`run_pipeline.py` 会自动完成：

1. 检查 unfused 和 fused kernel 正确性。
2. 对 fused 搜索 54 组配置。
3. 对 unfused 的 GEMM 搜索 108 组配置，对 Softmax 搜索 6 组配置。
4. 将每类前 5 名候选分别放入 3 个新进程重复编译和测量，只从稳定通过的配置中选中位数最优者。
5. 在小、大两个 shape 上执行五路正式 benchmark。
6. 将原始数据写入 `results/`，将编译产物写入 `dumps/`。

每个候选配置都在独立 Python 进程中编译，并禁用 TileLang kernel cache。完整调优需要数分钟；快速重跑已有配置的 benchmark 可用：

```bash
python run_pipeline.py --skip-tuning --skip-artifacts
```

## 公平性修正

旧实验将“调优后的 fused”与“默认配置的 unfused”比较，因此不能把 31.1% 差距归因于融合。现在主结论只使用 `fused tuned` 与 `unfused tuned` 的对照。

Unfused 的 GEMM 和 Softmax 是两个独立 kernel，总延迟是两者之和，所以分别搜索两个组件即可最小化它们的总延迟，无需搜索 `108 x 6` 个笛卡尔积组合。

两个 shape 都对 `A` 乘以 `1/sqrt(K)`，使 logits 量级在不同 `K` 下可比，避免大 `K` 的随机输入让 Softmax 过度饱和。

## 实测结果

输入为 FP16，GEMM 用 FP32 累加；正式 benchmark 使用 20 次预热、200 次 CUDA Event 计时并取中位数。`effective TFLOP/s` 只按 GEMM 的 `2MNK` 计算，用于比较 shape，不是芯片峰值算力。

### 小 shape：1024 x 256 x 1024

| 版本 | 延迟 (ms) | 有效 TFLOP/s | 相对 tuned unfused | 最大绝对误差 |
|---|---:|---:|---:|---:|
| PyTorch eager | 0.014336 | 37.449 | 1.071x | 0.000244141 |
| TileLang unfused default | 0.036864 | 14.564 | 0.417x | 0.000244141 |
| TileLang unfused tuned | 0.015360 | 34.953 | 1.000x | 0.000244141 |
| TileLang fused default | 0.023552 | 22.795 | 0.652x | 0.000030518 |
| TileLang fused tuned | 0.022528 | 23.831 | 0.682x | 0.000030518 |

### 大 shape：8192 x 256 x 4096

| 版本 | 延迟 (ms) | 有效 TFLOP/s | 相对 tuned unfused | 最大绝对误差 |
|---|---:|---:|---:|---:|
| PyTorch eager | 0.140288 | 122.461 | 1.007x | 0.000366211 |
| TileLang unfused default | 0.235520 | 72.944 | 0.600x | 0.000366211 |
| TileLang unfused tuned | 0.141312 | 121.574 | 1.000x | 0.000366211 |
| TileLang fused default | 0.208896 | 82.241 | 0.676x | 0.000122070 |
| TileLang fused tuned | 0.180224 | 95.325 | 0.784x | 0.000122070 |

当前数据支持的结论：

- 公平调优后，fused 在小 shape 上比 unfused 慢 46.7%，在大 shape 上慢 27.5%。因此“减少一次 launch 和中间写回必然更快”在当前实现上不成立。
- 大 shape 的 GEMM 计算量是小 shape 的 32 倍，tuned unfused 的有效吞吐提高约 3.48 倍。这表明小 shape 更受固定开销和 GPU 利用率不足影响，不适合单独用来证明 tile 的计算效率。
- 调优仍然有效：大 shape 上，unfused 相比默认配置提速 1.67x，fused 提速 1.16x。但调优有效不等于融合有效。

原始数据位于 `results/benchmark.csv`、`results/unfused_tuning_log.csv`、`results/tuning_log.csv` 及对应的 `results/large/` 目录。

## 为什么当前 fused 不如 unfused

Fused 的理论收益是真实存在的：它把两次 kernel launch 减为一次，并避免中间矩阵 `C` 的一次 global-memory 写回和再次读取。但融合不是无条件加速；本实现为保留完整一行并执行 row-wise Softmax，付出了更大的资源和并行度代价。

| 对比项 | Fused tuned | Unfused tuned | 影响 |
|---|---|---|---|
| N 维分块 | `block_N=N=256`，不能单独调节 | GEMM 可使用 `block_N=64` | Unfused 能选择更适合 Tensor Core 和当前 GPU 的二维 tile |
| 小 shape 的 GEMM 并行块数 | `1024/32=32` 个 block | `1024/32 x 256/64=128` 个 block | Fused 可并行调度的独立 block 更少 |
| 动态 shared memory | 当前产物每个 block 请求 74,240 bytes | GEMM 为 12,288 bytes；Softmax 为 4,096 bytes，分两次 launch 使用 | Fused 单个 block 的驻留成本明显更高，可能限制 occupancy |
| 中间结果生命周期 | `(block_M, N)` 的 GEMM 累加结果必须一直保留到 max、exp、sum 和 normalize 完成 | GEMM 结束后写回，Softmax 在独立 kernel 中重新组织数据 | Fused 的 fragment/寄存器生命周期更长，降低了布局和调度自由度 |
| 节省项 | 少一次 launch，少一次 `C` 写回和读回 | 多一次 launch 和中间显存往返 | 在当前 `N=256` 下，节省不足以抵消上述代价 |

前两项可以直接从 kernel 源码、调优配置和生成的 host wrapper 验证；74,240/12,288/4,096 bytes 也来自本次 `dumps/` 中的实际 launch 参数。性能结果进一步表明：即使将 GEMM 工作量放大 32 倍、降低固定 launch 开销的相对占比，fused 仍然慢 27.5%，因此问题不只是“小算子 launch 开销”。

但目前不能把差距精确归因到某一个硬件指标。寄存器溢出量、实际 occupancy、memory stall 和 Tensor Core 利用率仍需 Nsight Compute/System 计数器验证。当前可靠结论是：**full-row 融合实现牺牲的 tiling、并行度和单 block 资源，超过了它节省的 launch 与中间显存访问成本。**

## Kernel 编译链路

本项目当前实际走的是 TileLang 的 CUDA 编译路径，不经过 MLIR，也没有显式生成 `.ll` 或独立 `.o`：

```text
fused_kernel.py / unfused_kernels.py
        │
        │ TileLang DSL + @T.prim_func
        ▼
TileLang PrimFunc / TIR
        │
        │ @tilelang.jit；make_*() 中的 return kernel() 触发 JIT
        ▼
TileLang CUDA Pass Pipeline
  - 软件流水和 layout 推导
  - Tile/GEMM/Reduction lowering
  - Buffer、线程、向量化和同步处理
        │
        ▼
SplitHostDevice
        │
        ├── Device TIR → CUDA CodeGen → *_device.cu → nvcc → CUBIN
        │
        └── Host TIR   → Host CodeGen → *_host.cc
                              │
                              ▼
          TVM Runtime 将 Host 模块与 Device CUBIN 组合并导出
                              │
                              ▼
                    x86-64 ELF 共享库 *.so
                              │
                              ▼
PyTorch Tensor → TVM FFI → Host wrapper → CUDA kernel launch → GPU
```

需要特别区分两件事：NVCC 负责把生成的 Device CUDA 编译成 CUBIN；Host wrapper 由 Host CodeGen 和主机工具链处理。TVM Runtime 再让 Host 模块导入 Device 模块，并导出最终可加载的 `.so`。因此 `.so` 不是单独的 GPU kernel，也不是普通 CUDA `.o`，而是包含 Host 调用入口和已导入 CUDA 设备二进制的运行模块。

运行 `kernel(A, B)` 时，TVM FFI 接收 PyTorch Tensor，按照 `out_idx=[-1]` 创建输出 Tensor，再进入 `.so` 的 Host wrapper。Host wrapper 检查参数、选择 CUDA 设备、取得显存指针并调用 `main_kernel`；GPU 完成计算后，输出 Tensor 返回 Python。

Fused 和 unfused 共用同一套编译器链路，但编译单元不同：

- Fused：一个 `T.prim_func`，生成一个 Device kernel、一个 `.so`，运行时 launch 一次。
- Unfused：GEMM 和 Softmax 是两个 `T.prim_func`，分别生成两个 Device kernel 和两个 `.so`，运行时依次 launch 两次。

| 导出产物 | 含义 |
|---|---|
| `*.tir` | `PrimFunc` 的 TileLang/TIR 表示，用于查看调度、Buffer 和计算语义 |
| `*_device.cu` | CUDA CodeGen 生成的 GPU Device 源码，包含真正的 `__global__ main_kernel` |
| `*_host.cc` | Host wrapper，负责 Tensor 参数检查、设备选择和 kernel launch |
| `*.so` | 可加载的 x86-64 ELF 共享库，包含 Host 运行入口和导入的 CUDA 设备二进制 |
| `manifest.json` | 记录 shape、版本、调优配置、GPU 信息和各产物路径/大小 |

`run_pipeline.py` 是流程编排入口；真正的 Kernel 编译发生在 `make_fused_gemm_softmax()`、`make_matmul()` 或 `make_softmax()` 调用 `return kernel()` 时。`dump_artifacts.py` 负责把已编译 Kernel 的 TIR、CUDA、Host 源码和缓存中的 `.so` 整理到 `dumps/`，它本身不是新的编译后端。

## 项目复盘

### 做了什么

本项目从两个可运行的 TileLang kernel 开始，逐步补齐了正确性验证、公平调优、跨 shape 对照、编译产物导出和双 GPU 实验，最终形成了一套可以重复执行、保存原始证据并允许推翻初始假设的实验流程。

| 阶段 | 完成内容 | 得到的认识 |
|---|---|---|
| Kernel 实现 | 分别实现 unfused GEMM+Softmax 和 full-row fused GEMM+Softmax | 融合减少了一次 launch 和中间结果读写，但同时改变了 tiling 与资源约束 |
| 正确性与计时 | 使用 FP32 PyTorch reference、Softmax 行和检查及 CUDA Event 中位数计时 | 性能结果必须建立在数值正确和明确计时边界之上 |
| 公平自动调优 | Fused 搜索 54 组；unfused 分别搜索 108 组 GEMM 和 6 组 Softmax；候选在独立进程中编译并复验 | “tuned fused 对 default unfused”不能用于证明融合收益，双方必须接受可比的调优 |
| 跨 shape 对照 | 增加计算量为小 shape 32 倍的大 shape | 小任务的固定开销和利用率不足会掩盖 tile 配置的真实影响 |
| 编译链观察 | 导出 TIR、device CUDA、host wrapper、`.so` 和 manifest | 能够将 Python DSL、编译器 lowering、主机调用和 GPU 执行对应起来 |
| 双 GPU 扩展 | 沿 `M` 维切分，每卡复用同一套 kernel，并分别记录理想 kernel、常驻输入执行和输出汇总时间 | 多卡计算量减少不等于端到端加速；调度、同步和 PCIe 汇总可能超过计算收益 |

### 初始判断如何被修正

项目最初倾向于认为，fused 省去一次 kernel launch 和中间矩阵的显存往返，因此应该比 unfused 更快。第一次实验又使用了“tuned fused 对 default unfused”的不公平对照，进一步放大了这个判断。

补齐 unfused 调优并加入大 shape 后，数据推翻了这一结论：当前 fused 在小 shape 上比 tuned unfused 慢 46.7%，在大 shape 上慢 27.5%。原因不是融合没有价值，而是当前 full-row 实现要求 `block_N=N`，导致 N 维无法独立切分、并行 block 数下降、单 block shared memory 增大，并延长 GEMM fragment 的生命周期。在当前 workload 上，这些成本超过了融合节省的 launch 和 global-memory 访问。

双 GPU 实验也得到相同类型的修正：双卡 fused tuned 的理想 kernel 关键路径有 1.240x 加速，但加入真实下发和同步后只剩 1.021x，输出汇总到主卡后反而只有单卡的 0.345x。这个结果说明，多 GPU 优化必须明确数据是否已经常驻、输出是否需要汇总以及设备间是否支持 P2P，不能只比较每卡 kernel 时间。

### 调优失败同样是实验结果

Fused 搜索空间并非所有组合都能合法编译：

| 实验 | 54组中成功 | Reduce layout lowering 失败 | Shared memory 失败 |
|---|---:|---:|---:|
| 小 shape | 20 | 30 | 4 |
| 大 shape | 22 | 29 | 3 |
| 双卡分片，GPU 0 | 23 | 28 | 3 |
| 双卡分片，GPU 1 | 23 | 28 | 3 |

主要错误发生在 TileLang JIT 的 `LayoutInference -> LowerTileOp -> ReduceLowerer` 路径。GEMM 为 `acc` fragment 推导出的元素/线程映射，在部分参数组合下不能安全转换为 Softmax 所需的“线程内局部归约 + 线程间 AllReduce”，编译器因此拒绝生成代码。`block_M=16` 的失败比例很高，但并非全部失败；`block_M=32/64` 也出现同类错误，所以根因是完整参数组合形成的 fragment layout，而不是某一个参数单独非法。

这些失败记录说明，自动调优器不能假设搜索空间中的每个点都可编译。编译失败、运行失败、数值错误和稳定通过应当作为不同状态保存；后续还可以根据 layout 与 shared-memory 约束，在真正 JIT 前剪除确定非法的候选。

### 工程上的收获

1. 优化结论必须来自公平对照。融合、调优力度和 workload 大小不能同时变化后再归因给其中一个因素。
2. 自动调优是在给定算法结构和硬件上的搜索，不会修复算法本身的并行度或资源问题。
3. 融合的收益与代价必须同时计算：少一次 launch/访存，不代表能抵消 occupancy、tiling 自由度和寄存器生命周期的损失。
4. 小算子和多卡场景必须拆分计时口径，否则 kernel、主机调度、同步和数据传输会被混成一个不可解释的数字。
5. 编译器项目不仅要保存最终最快结果，还要保存失败原因、候选配置、设备身份、原始采样和生成产物，才能复现和审查结论。

### 当前完成度与下一步

当前版本已经完成“实现、正确性、调优、对照、产物导出、单卡与双卡验证”的研究型闭环，可以用于展示 TileLang kernel 开发和 GPU 性能分析方法；但它还不是通用融合算子库或生产级自动调优器。

下一步优先级如下：

1. 将 full-row Softmax 改成 online Softmax，使 GEMM 可以沿 N 维分块并逐块更新 running max/sum。
2. 为调优加入 layout、线程数和 shared-memory 静态可行性剪枝，减少无意义的 JIT 失败。
3. 使用 Nsight Compute/System 验证 occupancy、寄存器压力、memory stall、Tensor Core 利用率和 launch 开销，替代目前的现象级归因。
4. 增加更大且更多样的 shape，并在双卡实验中分别评估 P2P、输入分发和是否汇总输出的场景。
5. 在单卡结果中补充源码提交、编译器二进制指纹和完整运行元数据，使不同版本之间的异常结果可追溯。

## 项目结构

```text
.
├── fused_kernel.py
├── unfused_kernels.py
├── bench_harness.py
├── tune_gemm_softmax.py
├── tune_unfused.py
├── tune_worker.py
├── tune_unfused_worker.py
├── dump_artifacts.py
├── run_pipeline.py
├── test_fair_methodology.py
├── results/
├── dumps/
├── multi_gpu/
│   ├── run_multi_gpu_pipeline.py
│   ├── multi_gpu_kernel.py
│   ├── multi_gpu_bench.py
│   ├── results/
│   └── README.md
└── report.md
```

## 当前边界

- 尚未使用 Nsight Compute 计数器，所以对 launch overhead、occupancy、寄存器压力的说明是基于跨 shape 现象的合理推断，不是定量归因。
- fused 为了做 row-wise Softmax 强制 `block_N=N`；`N` 增大会快速增加 shared memory 和寄存器压力。
- 当前 kernel 要求 `M/N/K` 为 16 的倍数，且没有为边界 tile 加 predicate。
- 单卡实验只覆盖 RTX 4090 D 和两个 shape；双卡实验只覆盖两张同型号 GPU 和一个小 shape，不能外推到其他硬件、互连拓扑和工作负载。
- 如要支持更大 `N`，下一步应实现 online Softmax，而不是继续扩大 full-row fragment。
