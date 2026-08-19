"""Render the authoritative benchmark CSV into README and report marker sections."""

from __future__ import annotations

import csv
import json
from pathlib import Path


START = "<!-- BENCHMARK_RESULTS:START -->"
END = "<!-- BENCHMARK_RESULTS:END -->"
ROOT = Path(__file__).resolve().parent


def _number(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _label(name: str) -> str:
    return {
        "single_gpu_torch": "单卡 PyTorch",
        "two_gpu_torch": "双卡 PyTorch",
        "single_gpu_unfused": "单卡 TileLang unfused",
        "two_gpu_unfused": "双卡 TileLang unfused",
        "single_gpu_fused_default": "单卡 TileLang fused default",
        "two_gpu_fused_default": "双卡 TileLang fused default",
        "single_gpu_fused_tuned": "单卡 TileLang fused tuned",
        "two_gpu_fused_tuned": "双卡 TileLang fused tuned",
    }[name]


def render() -> str:
    with (ROOT / "results" / "benchmark.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    metadata = json.loads((ROOT / "results" / "run_metadata.json").read_text())
    by_name = {row["variant"]: row for row in rows}
    shape = metadata["shape"]
    p2p = metadata["peer_access"]

    lines = [
        "## 实测结果",
        "",
        f"输入为 `M={shape['M']}, N={shape['N']}, K={shape['K']}`，FP16输入、FP32累加；"
        f"预热{metadata['warmup']}次，正式测量{metadata['iterations']}次并取中位数。",
        "",
        "| 版本 | 每卡kernel (ms) | 理想关键路径 (ms) | 常驻输入执行 (ms) | 汇总到主卡 (ms) | 理想/常驻/汇总相对同类单卡 | 最大误差 |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        per_device = "/".join(f"{value:.6f}" for value in json.loads(row["per_device_kernel_ms"]))
        speedups = "/".join(
            f"{_number(row, key):.3f}x"
            for key in (
                "ideal_speedup_vs_matching_single",
                "resident_speedup_vs_matching_single",
                "materialized_speedup_vs_matching_single",
            )
        )
        lines.append(
            f"| {_label(row['variant'])} | {per_device} | "
            f"{_number(row, 'ideal_kernel_critical_path_ms'):.6f} | "
            f"{_number(row, 'resident_dispatch_ms'):.6f} | "
            f"{_number(row, 'materialized_output_ms'):.6f} | {speedups} | "
            f"{_number(row, 'max_abs_error'):.7f} |"
        )

    single = by_name["single_gpu_fused_tuned"]
    multi = by_name["two_gpu_fused_tuned"]
    torch_multi = by_name["two_gpu_torch"]
    lines.extend(
        [
            "",
            "### 指标口径",
            "",
            "- `每卡kernel`：在各设备上下文中用CUDA Event紧贴该卡kernel调用测量。",
            "- `理想关键路径`：每卡kernel中较慢的一项；它是理想服务时间下界，不是双卡实际经过时间。",
            "- `常驻输入执行`：A分片和B副本已在对应GPU上，从主机下发到两卡全部完成，输出保持分片。",
            "- `汇总到主卡`：在常驻输入执行基础上，将两卡输出复制并拼接到主卡；不包含首次输入分发和编译。",
            "",
            "### 关键结论",
            "",
            f"- 双卡PyTorch的理想kernel关键路径为 `{_number(torch_multi, 'ideal_kernel_critical_path_ms'):.6f} ms`，"
            f"相对单卡仅 `{_number(torch_multi, 'ideal_speedup_vs_matching_single'):.3f}x`；"
            "工作量减半并未使小矩阵kernel时间减半。",
            f"- 双卡TileLang fused tuned的理想关键路径从单卡 `{_number(single, 'ideal_kernel_critical_path_ms'):.6f} ms` "
            f"降到 `{_number(multi, 'ideal_kernel_critical_path_ms'):.6f} ms`，理想加速 `{_number(multi, 'ideal_speedup_vs_matching_single'):.3f}x`。",
            f"- 加入真实两卡下发与同步后，TileLang tuned为 `{_number(multi, 'resident_dispatch_ms'):.6f} ms`，"
            f"相对单卡常驻执行仅 `{_number(multi, 'resident_speedup_vs_matching_single'):.3f}x`。",
            f"- 两卡P2P为 `{p2p}`，输出汇总后TileLang tuned为 `{_number(multi, 'materialized_output_ms'):.6f} ms`，"
            f"只剩单卡的 `{_number(multi, 'materialized_speedup_vs_matching_single'):.3f}x`。",
            "- 当前shape只有几十微秒计算量，多设备上下文切换、下发、同步和跨PCIe汇总无法被摊薄；"
            "本实验验证了双卡链路，但不支持‘小算子拆成两卡必然加速’这一结论。",
            "",
            "权威原始数据：`results/benchmark.csv`、`results/benchmark_samples.json`、`results/run_metadata.json`。",
        ]
    )
    return "\n".join(lines)


def update(path: Path, content: str) -> None:
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise RuntimeError(f"missing benchmark markers in {path}")
    before, remainder = text.split(START, 1)
    _, after = remainder.split(END, 1)
    path.write_text(f"{before}{START}\n{content}\n{END}{after}", encoding="utf-8")


def main() -> None:
    content = render()
    update(ROOT / "README.md", content)
    update(ROOT / "report.md", content)
    print("Rendered benchmark.csv into README.md and report.md")


if __name__ == "__main__":
    main()
