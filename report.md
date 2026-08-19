# GEMM + Softmax TileLang 实验报告

## 1. 问题与实现

目标计算为 `softmax(A @ B)`。输入是 FP16，GEMM 用 FP32 累加，最终输出 FP16。

- Unfused：第一个 kernel 计算 GEMM 并把 `C` 写入 global memory；第二个 kernel 读取 `C` 并做 Softmax。
- Fused：在同一 kernel 中完成 GEMM、max reduction、exp、sum reduction 和 normalize，只写回最终结果。

当前 fused 实现要求一个 block 持有整行，因此 `block_N=N`。这是用来验证编译、融合和调优方法的最小系统，不是通用的大 `N` Softmax 实现。

## 2. 为什么重做实验

旧报告将 tuned fused 与 default unfused 比较，然后把 31.1% 差距解释为融合收益。这个对照不公平：差距同时包含“调优力度不同”和“是否融合”两个变量，无法归因。

同时，旧实验只有 `1024 x 256 x 1024`。该尺寸在 RTX 4090 D 上仅需十几微秒，kernel launch、调度和 GPU 利用率不足都可能对结果产生较大影响。因此旧实验不足以说明 tile 参数对计算效率的影响。

## 3. 修正后的实验方法

- 小 shape: `M=1024, N=256, K=1024`
- 大 shape: `M=8192, N=256, K=4096`，GEMM FLOPs 是小 shape 的 32 倍
- GPU: NVIDIA GeForce RTX 4090 D, SM 8.9
- TileLang: 0.1.13
- PyTorch: 2.12.1+cu130
- 输入：FP16 随机数，`A *= 1/sqrt(K)`
- 正式计时：20 次预热，200 次 CUDA Event 计时，取中位数
- 正确性：与 `softmax(A.float() @ B.float())` 比较，`rtol=2e-2, atol=2e-2`

Fused 搜索空间：

```text
block_M=[16,32,64]
block_K=[16,32,64]
threads=[128,256]
num_stages=[1,2,3]
```

共 54 组；`block_N` 因 full-row 算法约束固定为 256。

Unfused 搜索空间：

```text
GEMM: block_M=[32,64,128], block_N=[64,128], block_K=[16,32,64],
      threads=[128,256], num_stages=[1,2,3]  -> 108 组
Softmax: block_M=[8,16,32], threads=[128,256] -> 6 组
```

两个 unfused kernel 彼此独立，总延迟是两者之和，因此分别最小化各自延迟即可最小化总延迟。

每个候选都在禁用 TileLang cache 的独立进程中编译、校验和计时。初选后，每类前 5 名在 3 个新进程里复验，只有三次都成功的配置才能被选中，排名使用三次延迟的中位数。

## 4. 结果

### 4.1 小 shape

| 版本 | 延迟 (ms) | 有效 TFLOP/s | 相对 tuned unfused | max abs error |
|---|---:|---:|---:|---:|
| PyTorch eager | 0.014336 | 37.449 | 1.071x | 0.000244141 |
| TileLang unfused default | 0.036864 | 14.564 | 0.417x | 0.000244141 |
| TileLang unfused tuned | 0.015360 | 34.953 | 1.000x | 0.000244141 |
| TileLang fused default | 0.023552 | 22.795 | 0.652x | 0.000030518 |
| TileLang fused tuned | 0.022528 | 23.831 | 0.682x | 0.000030518 |

最优配置：

```text
unfused GEMM:    block_M=32, block_N=64, block_K=32, threads=128, num_stages=2
unfused Softmax: block_M=8, threads=128
fused:           block_M=32, block_N=256, block_K=64, threads=128, num_stages=2
```

### 4.2 大 shape

| 版本 | 延迟 (ms) | 有效 TFLOP/s | 相对 tuned unfused | max abs error |
|---|---:|---:|---:|---:|
| PyTorch eager | 0.140288 | 122.461 | 1.007x | 0.000366211 |
| TileLang unfused default | 0.235520 | 72.944 | 0.600x | 0.000366211 |
| TileLang unfused tuned | 0.141312 | 121.574 | 1.000x | 0.000366211 |
| TileLang fused default | 0.208896 | 82.241 | 0.676x | 0.000122070 |
| TileLang fused tuned | 0.180224 | 95.325 | 0.784x | 0.000122070 |

最优配置：

```text
unfused GEMM:    block_M=64, block_N=64, block_K=64, threads=128, num_stages=2
unfused Softmax: block_M=16, threads=256
fused:           block_M=32, block_N=256, block_K=16, threads=128, num_stages=2
```

## 5. 结论与归因边界

1. **旧的融合收益结论被推翻。** 小 shape 上 tuned fused 比 tuned unfused 慢 46.7%，大 shape 上慢 27.5%。旧报告的 31.1% 并非纯粹的 fusion 收益，而是不等调优带来的偏差。
2. **小 shape 不适合单独用来评价计算效率。** 大 shape 将工作量放大 32 倍后，tuned unfused 延迟只增加约 9.2 倍，有效吞吐从 34.953 提高到 121.574 TFLOP/s。这是小 shape 受固定开销和低利用率影响更大的证据。
3. **融合的理论收益不会自动转化为实际加速。** 当前 fused 减少了一次 launch 和中间矩阵的 global-memory 写回/读回，但 `block_N=N` 限制了分块选择，full-row fragment 也可能增加寄存器、shared-memory 和 layout lowering 压力。
4. **调优本身有效，但不能代替算法设计。** 在大 shape 上，unfused 相比 default 提速 1.67x，fused 提速 1.16x；但当前 fused 的最优配置仍慢于 unfused。

第 2、3 点中的微观原因仍是推断。如要将延迟定量分解为 launch、计算、访存、occupancy 和寄存器溢出，还需要 Nsight Systems/Compute 证据。

## 6. 产物

`dumps/manifest.json` 和 `dumps/large/manifest.json` 记录 shape、版本、配置和产物大小。可导出：

- `*.tir`：TileLang 解析后的 PrimFunc/TIR。
- `*_device.cu`：TileLang CUDA CodeGen 生成的 device 代码。
- `*_host.cc`：负责参数封装和 kernel launch 的 host wrapper。
- `*.so`：nvcc 和 host toolchain 生成的可加载执行模块。

本 CUDA 路径未通过 TileLang Python API 稳定暴露 LLVM IR，因此报告只列出实际生成并验证过的产物。

## 7. 限制与下一步

- 小 shape 的 54 组 fused 配置中 34 组 lowering 失败，大 shape 中 32 组失败；搜索空间应加入静态 layout 可行性剪枝。
- Full-row Softmax 限制了 `N`。下一版应实现 online Softmax，分块更新 running max 和 running sum。
- 需要增加多 shape 扫描、GPU 频率锁定、多轮正式 benchmark 与 profiler 计数器，才能对波动和微观瓶颈做定量归因。

## 8. 复现

```bash
source .venv/bin/activate
python run_pipeline.py
```

快速仅重跑已有配置的 benchmark：

```bash
python run_pipeline.py --skip-tuning --skip-artifacts
```

详细原始数据位于 `results/` 和 `results/large/`。
