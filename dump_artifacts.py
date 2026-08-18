"""Export the TileLang/TIR and generated host/device artifacts for this project."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import tilelang

from bench_harness import load_best_config
from fused_kernel import make_fused_gemm_softmax
from unfused_kernels import make_matmul, make_softmax


def export_kernel(name: str, kernel, output_dir: Path) -> dict[str, object]:
    tir_path = output_dir / f"{name}.tir"
    device_path = output_dir / f"{name}_device.cu"
    host_path = output_dir / f"{name}_host.cc"
    library_path = output_dir / f"{name}.so"

    tir_path.write_text(kernel.prim_func.script(), encoding="utf-8")
    kernel.export_sources(kernel_path=str(device_path), host_path=str(host_path))
    source_library = Path(kernel.adapter.libpath)
    shutil.copy2(source_library, library_path)

    return {
        "tir": str(tir_path),
        "device_cuda": str(device_path),
        "host_wrapper": str(host_path),
        "executable": str(library_path),
        "sizes_bytes": {
            "tir": tir_path.stat().st_size,
            "device_cuda": device_path.stat().st_size,
            "host_wrapper": host_path.stat().st_size,
            "executable": library_path.stat().st_size,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=1024)
    parser.add_argument("--out-dir", default="dumps")
    parser.add_argument("--tuning-log", default="results/tuning_log.csv")
    args = parser.parse_args()

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best = load_best_config(args.tuning_log, args.M, args.N, args.K) or {
        "block_m": 32,
        "block_k": 32,
        "threads": 128,
        "num_stages": 3,
    }

    kernels = {
        "unfused_matmul": make_matmul(args.M, args.N, args.K),
        "unfused_softmax": make_softmax(args.M, args.N, block_M=16),
        "fused_tuned": make_fused_gemm_softmax(
            args.M,
            args.N,
            args.K,
            block_M=best["block_m"],
            block_K=best["block_k"],
            threads=best["threads"],
            num_stages=best["num_stages"],
        ),
    }

    manifest = {
        "shape": {"M": args.M, "N": args.N, "K": args.K},
        "versions": {
            "torch": torch.__version__,
            "tilelang": tilelang.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "fused_config": best,
        "artifacts": {
            name: export_kernel(name, kernel, output_dir) for name, kernel in kernels.items()
        },
        "note": (
            "The CUDA backend exposes TileLang TIR, generated CUDA device code, the host wrapper, "
            "and a loadable shared object. It does not expose a stable LLVM IR artifact in this flow."
        ),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exported {len(kernels)} compiled kernels to {output_dir}")
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
