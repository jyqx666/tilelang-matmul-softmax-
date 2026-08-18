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

### 计时审计

初版双卡计时先在两张卡上记录start Event，再统一下发任务，最后记录end Event：

```text
start GPU0 -> start GPU1 -> 下发GPU0 -> 下发GPU1 -> end GPU0 -> end GPU1
```

这个区间错误包含了Python调度、CUDA设备上下文切换和另一张卡的任务下发时间。因此初版CSV中的双卡 `compute_latency_ms` 不是纯kernel时间，不能用于计算双卡纯计算加速比。PyTorch和TileLang fused tuned都得到 `0.028672 ms`，是约29微秒的主机调度窗口支配结果，并不表示二者调用了相同kernel。

重新将CUDA Event紧贴每张卡自己的kernel后，关键结果如下：

| 指标 | PyTorch | TileLang fused tuned |
|---|---:|---:|
| 单卡完整shape纯计算 | 0.017408 ms | 0.031744 ms |
| 每卡512行的独立kernel时间 | 0.015360 ms | 0.025600 ms |
| 两卡理想计算关键路径加速 | 1.133x | 1.240x |
| 双卡实际下发与同步，不汇总输出 | 0.027922 ms | 0.034866 ms |
| 双卡稳态执行、同步并汇总输出 | 0.093730 ms | 0.102381 ms |

`每卡512行的独立kernel时间`使用各设备自己的CUDA Event；两卡理想关键路径取两张卡中较慢的时间。`双卡实际下发与同步`使用主机时钟测量两张卡同时执行完成的时间。`双卡稳态执行、同步并汇总输出`还将两份输出拼接回主卡，但不包含首次输入分发和kernel编译。

重新测量还证明两种实现没有复用同一个kernel：PyTorch每卡kernel约为 `0.015360 ms`，TileLang fused tuned约为 `0.025600 ms`；两者最大误差也分别为 `0.0161133` 和 `0.000488281`。

初版八版本测试中的稳态执行与汇总时间仍然有效：

| 版本 | 稳态执行与汇总 (ms) |
|---|---:|
| 单卡 PyTorch | 0.021647 |
| 双卡 PyTorch | 0.093730 |
| 单卡 TileLang unfused | 0.050003 |
| 双卡 TileLang unfused | 0.128526 |
| 单卡 TileLang fused default | 0.044118 |
| 双卡 TileLang fused default | 0.111274 |
| 单卡 TileLang fused tuned | 0.035513 |
| 双卡 TileLang fused tuned | 0.102381 |

## 结论与边界

- 从每卡实际kernel时间看，双卡PyTorch的理论计算关键路径提高约 `1.13x`，TileLang fused tuned提高约 `1.24x`，都没有接近理论 `2x`。
- PyTorch每卡工作量减半后，kernel时间只从 `0.017408 ms` 降到 `0.015360 ms`；固定启动成本和小矩阵GPU利用率限制了缩放效率。
- 加入两张卡的任务下发和同步后，PyTorch耗时约 `0.027922 ms`，已经慢于单卡纯计算；多卡调度成本大于本次小shape节省的计算时间。
- 两张卡不支持CUDA P2P，因此输出不能通过直接peer路径高效汇总；加入输出汇总后，PyTorch和TileLang都明显慢于单卡。
- 双卡最佳分片配置是 `block_M=16, block_K=16, threads=128, num_stages=3`，与完整单卡shape的最佳配置不同，因此必须按分片shape重新调优。
- 当前 `results/benchmark.csv` 的双卡 `compute_latency_ms` 字段需要在修正Event范围后重新生成；其中 `end_to_end_latency_ms` 仍可作为当前稳态执行与汇总结果。
- 本实验验证了多卡执行链路，但也证明“小算子直接拆到两张卡”并不自动带来加速。下一步应测试更大的M，或让后续算子继续消费分片输出，避免每个算子后立即汇总。
