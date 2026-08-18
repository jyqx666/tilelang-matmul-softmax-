# 双 GPU GEMM + Softmax

本目录实现双 GPU 版本，与仓库根目录的单 GPU 流程分开维护。当前在两张 NVIDIA GeForce RTX 4090 D 上完成了正确性、调优、性能对比和编译产物导出。

## 一条命令运行

完成根目录环境安装后，在项目根目录运行：

```bash
python -m multi_gpu.run_multi_gpu_pipeline
```

该入口会自动完成：

1. 检查两张 CUDA 设备和输入 shape。
2. 为完整的单卡 shape 搜索 54 组 fused 配置。
3. 为每张卡实际处理的分片 shape 再搜索 54 组配置。
4. 对比单卡/双卡的 PyTorch、TileLang unfused、fused default、fused tuned，共 8 个版本。
5. 保存 `multi_gpu/results/benchmark.csv` 和两份调优日志。
6. 将每卡使用的 TileLang TIR、CUDA、host wrapper 和 `.so` 导出到 `multi_gpu/dumps/`。

已有调优结果时可以跳过搜索：

```bash
python -m multi_gpu.run_multi_gpu_pipeline --skip-tuning
```

## 并行方法

GEMM + row-wise Softmax 的不同行彼此独立，因此沿 `M` 维切分：

```text
A[1024, 1024]
   ├─ rows [0:512]    + B副本 ─> GPU 0 ─> O0[512, 256]
   └─ rows [512:1024] + B副本 ─> GPU 1 ─> O1[512, 256]

O = concat(O0, O1, dim=0)
```

每张卡内部继续复用根目录中的 TileLang fused/unfused kernel。双卡层只负责数据分片、设备上下文、异步下发、同步和输出汇总，不复制计算kernel源码。

## 文件职责

- `multi_gpu_kernel.py`：行分片、输入分布、输出汇总和通用多卡执行器。
- `multi_gpu_fused.py`：在每张卡上构建并调用 fused TileLang kernel。
- `multi_gpu_unfused.py`：在每张卡上构建并调用 unfused TileLang kernels。
- `multi_gpu_bench.py`：正确性校验、计时、单卡/双卡八版本对比和CSV输出。
- `run_multi_gpu_pipeline.py`：调优、benchmark和产物导出的统一入口。
- `report.md`：实现边界、计时口径和结果分析。

## 实测结果

输入为 `M=1024, N=256, K=1024`，FP16输入、FP32累加。每张卡处理512行。

| 版本 | 计算延迟 (ms) | 稳态执行与汇总 (ms) | 相对同类单卡 |
|---|---:|---:|---:|
| 单卡 PyTorch | 0.017408 | 0.021647 | 1.000x |
| 双卡 PyTorch | 0.028672 | 0.093730 | 0.607x |
| 单卡 TileLang unfused | 0.046080 | 0.050003 | 1.000x |
| 双卡 TileLang unfused | 0.046080 | 0.128526 | 1.000x |
| 单卡 TileLang fused default | 0.039936 | 0.044118 | 1.000x |
| 双卡 TileLang fused default | 0.039936 | 0.111274 | 1.000x |
| 单卡 TileLang fused tuned | 0.031744 | 0.035513 | 1.000x |
| 双卡 TileLang fused tuned | 0.028672 | 0.102381 | 1.107x |

`计算延迟`使用每张GPU的CUDA Event，并取两卡关键路径；输入A分片和B副本已提前放在对应设备。`稳态执行与汇总`还包含Python下发、设备同步和将输出汇总到主卡，但不包含首次输入分发和kernel编译。

## 结论与边界

- 双卡 fused tuned 的纯计算关键路径相对单卡提高约 `1.11x`，没有接近理论 `2x`。
- 两张卡不支持 CUDA P2P，因此输出不能通过直接peer路径高效汇总；加入同步和汇总后反而明显慢于单卡。
- 当前 shape 对4090 D很小，单卡kernel只有几十微秒，双卡调度开销难以摊薄。
- 双卡最佳分片配置是 `block_M=16, block_K=16, threads=128, num_stages=3`，与完整单卡shape的最佳配置不同，因此必须按分片shape重新调优。
- 本实验验证了多卡执行链路，但也证明“小算子直接拆到两张卡”并不自动带来加速。下一步应测试更大的M，或让后续算子继续消费分片输出，避免每个算子后立即汇总。
