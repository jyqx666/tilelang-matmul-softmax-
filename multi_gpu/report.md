# 双 GPU GEMM + Softmax 实验报告

## 目标

在不修改单卡TileLang计算kernel的前提下，将 `M=1024, N=256, K=1024` 的GEMM + row-wise Softmax沿M维分配到两张RTX 4090 D，并与单卡实现使用相同方法完成正确性和性能对比。

## 为什么沿M维切分

输出矩阵的每一行只依赖A的对应行和完整的B。Softmax也只在每一行的N维内部归约。因此沿M切分后，两张卡计算期间不需要交换max、sum或部分GEMM结果：

```text
O[0:512]    = softmax(A[0:512]    @ B)
O[512:1024] = softmax(A[512:1024] @ B)
```

若沿N维切分，Softmax需要跨卡合并行最大值和指数和，通信与同步会复杂得多。

## 实现路径

1. 在主卡生成完整A、B和FP32参考结果。
2. 将A按行切成两个512行分片，每张卡常驻一份B。
3. 分别在两个CUDA设备上下文中构建shape为 `512x256x1024` 的TileLang kernel。
4. 主线程依次异步下发两张卡的工作；CUDA设备彼此独立执行。
5. 使用每张卡自己的CUDA Event计时，取较慢设备作为并行关键路径。
6. 正确性检查和稳态端到端计时会将两个输出复制到主卡并按M维拼接。

## 自动调优

完整单卡shape和每卡分片shape分别搜索54组：

```text
block_M   = [16, 32, 64]
block_K   = [16, 32, 64]
threads   = [128, 256]
num_stages = [1, 2, 3]
```

结果表明shape变化会改变最优配置：

| 目标 | 最佳配置 | 延迟 |
|---|---|---:|
| 单卡M=1024 | `block_M=32, block_K=64, threads=256, stages=2` | 0.031744 ms |
| 每卡M=512 | `block_M=16, block_K=16, threads=128, stages=3` | 0.024912 ms |

调优值是当前候选空间、当前设备和当前shape下的实测最优，不代表全局最优。

## 正式结果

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

所有版本均通过与FP32 PyTorch reference的误差检查。原始数据位于 `results/benchmark.csv`。

## 为什么没有2倍加速

每卡工作量减半，但总时间不只包含乘加数量：

- 原shape本身很小，单卡只需几十微秒，第二张卡无法摊薄主机下发和同步开销。
- 每卡处理512行后，单卡内部的block数量也减半，单张4090 D的利用率进一步下降。
- 两张卡之间 `torch.cuda.can_device_access_peer` 为False，输出汇总缺少直接P2P路径。
- 每张卡都需要保留B副本，并分别启动自己的kernel。
- fused/unfused现有算法没有针对多卡重新设计，只是在算子外层进行数据并行。

因此，本次结果的价值不是宣称双卡更快，而是建立了可复现的多卡实验框架，并量化了工作量、并行度和通信开销之间的边界。

## 后续优化方向

1. 将M扩大到单卡能够充分占用GPU后再测试强缩放效率。
2. 让后续算子直接消费本卡的输出，减少算子之间反复汇总和重新分发。
3. 在支持NVLink或CUDA P2P的平台复测输出汇总成本。
4. 对每卡kernel单独分析SM利用率、寄存器、shared memory和Tensor Core吞吐。
5. 增加多shape结果，避免用单一小shape外推多卡收益。
