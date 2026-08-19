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
5. 保存 `multi_gpu/results/benchmark.csv`、原始采样、运行元数据和三份调优日志。
6. 将双卡联合最优分片配置对应的 TileLang TIR、CUDA、host wrapper 和 `.so` 导出到 `multi_gpu/dumps/`。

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

<!-- BENCHMARK_RESULTS:START -->
## 实测结果

输入为 `M=1024, N=256, K=1024`，FP16输入、FP32累加；预热20次，正式测量200次并取中位数。

| 版本 | 每卡kernel (ms) | 理想关键路径 (ms) | 常驻输入执行 (ms) | 汇总到主卡 (ms) | 理想/常驻/汇总相对同类单卡 | 最大误差 |
|---|---|---:|---:|---:|---|---:|
| 单卡 PyTorch | 0.017408 | 0.017408 | 0.021718 | 0.021714 | 1.000x/1.000x/1.000x | 0.0144043 |
| 单卡 TileLang unfused | 0.046080 | 0.046080 | 0.050406 | 0.050359 | 1.000x/1.000x/1.000x | 0.0144043 |
| 单卡 TileLang fused default | 0.039936 | 0.039936 | 0.044064 | 0.043932 | 1.000x/1.000x/1.000x | 0.0004883 |
| 单卡 TileLang fused tuned | 0.031744 | 0.031744 | 0.035619 | 0.035542 | 1.000x/1.000x/1.000x | 0.0004883 |
| 双卡 PyTorch | 0.016528/0.016544 | 0.016544 | 0.027630 | 0.094041 | 1.052x/0.786x/0.231x | 0.0161133 |
| 双卡 TileLang unfused | 0.046080/0.046080 | 0.046080 | 0.058950 | 0.127174 | 1.000x/0.855x/0.396x | 0.0144043 |
| 双卡 TileLang fused default | 0.039936/0.038928 | 0.039936 | 0.048444 | 0.111585 | 1.000x/0.910x/0.394x | 0.0004883 |
| 双卡 TileLang fused tuned | 0.025600/0.025600 | 0.025600 | 0.034894 | 0.103046 | 1.240x/1.021x/0.345x | 0.0004883 |

### 指标口径

- `每卡kernel`：在各设备上下文中用CUDA Event紧贴该卡kernel调用测量。
- `理想关键路径`：每卡kernel中较慢的一项；它是理想服务时间下界，不是双卡实际经过时间。
- `常驻输入执行`：A分片和B副本已在对应GPU上，从主机下发到两卡全部完成，输出保持分片。
- `汇总到主卡`：在常驻输入执行基础上，将两卡输出复制并拼接到主卡；不包含首次输入分发和编译。

### 关键结论

- 双卡PyTorch的理想kernel关键路径为 `0.016544 ms`，相对单卡仅 `1.052x`；工作量减半并未使小矩阵kernel时间减半。
- 双卡TileLang fused tuned的理想关键路径从单卡 `0.031744 ms` 降到 `0.025600 ms`，理想加速 `1.240x`。
- 加入真实两卡下发与同步后，TileLang tuned为 `0.034894 ms`，相对单卡常驻执行仅 `1.021x`。
- 两卡P2P为 `{'0->1': False, '1->0': False}`，输出汇总后TileLang tuned为 `0.103046 ms`，只剩单卡的 `0.345x`。
- 当前shape只有几十微秒计算量，多设备上下文切换、下发、同步和跨PCIe汇总无法被摊薄；本实验验证了双卡链路，但不支持‘小算子拆成两卡必然加速’这一结论。

权威原始数据：`results/benchmark.csv`、`results/benchmark_samples.json`、`results/run_metadata.json`。
<!-- BENCHMARK_RESULTS:END -->
