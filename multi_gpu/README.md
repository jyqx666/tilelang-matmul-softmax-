# Multi-GPU GEMM + Softmax

本目录用于开发双 GPU 版本，与仓库根目录中的单 GPU 实现分开维护。

## 初始并行方案

GEMM + row-wise Softmax 的不同行彼此独立，因此第一版按 `M` 维切分：

```text
A[M, K] ──按行切分──> GPU 0: A[0:M/2, K]   ──> O0
                  └─> GPU 1: A[M/2:M, K] ──> O1

B[K, N] ──每张卡各保留一份副本

O = concat(O0, O1, dim=0)
```

这种方式不需要在 Softmax 的 `N` 归约维度上进行跨卡通信。第一版只测量两张卡同时计算的收益，暂不实现模型并行或跨卡 Softmax。

## 文件

- `multi_gpu_kernel.py`：设备与行分片定义，后续接入每张卡上的 TileLang kernel。
- `multi_gpu_bench.py`：双卡正确性检查和 benchmark 入口。
- `run_multi_gpu_pipeline.py`：双卡完整流程入口。

## 当前状态

当前已建立独立目录、命令入口和 `M` 维均衡分片逻辑。入口会检查设备编号并打印分片计划；TileLang kernel 并发执行、结果合并和正式 benchmark 将在下一阶段接入。

```bash
python -m multi_gpu.run_multi_gpu_pipeline --devices 0,1 --M 1024 --N 256 --K 1024
```

完成标准：

1. 两张 GPU 并发执行各自的 TileLang fused kernel。
2. 合并结果与单卡 PyTorch reference 一致。
3. 分别报告端到端延迟、纯计算延迟和相对单卡加速比。
4. 将配置与结果写入独立的 `multi_gpu/results/` 目录。
