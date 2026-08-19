"""Export the TileLang/TIR and generated host/device artifacts for this project."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import torch
import tilelang

from bench_harness import load_best_config, load_best_unfused_configs
from fused_kernel import make_fused_gemm_softmax
from unfused_kernels import make_matmul, make_softmax


CONFIG_COLUMNS = ("block_M", "block_K", "threads", "num_stages")


def _config_key(config: dict[str, int]) -> tuple[int, int, int, int]:
    return tuple(config[name] for name in ("block_m", "block_k", "threads", "num_stages"))


def _successful_configs(
    path: Path,
    M: int,
    N: int,
    K: int,
) -> tuple[dict[tuple[int, int, int, int], float], dict[str, str]]:
    rows: dict[tuple[int, int, int, int], float] = {}
    identity: dict[str, str] | None = None
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if row.get("status") != "ok" or not row.get("latency_ms"):
                continue
            if any(int(row[name]) != value for name, value in (("M", M), ("N", N), ("K", K))):
                continue
            key = tuple(int(row[name]) for name in CONFIG_COLUMNS)
            rows[key] = float(row["latency_ms"])
            row_identity = {
                "device_id": row.get("device_id", ""),
                "device_uuid": row.get("device_uuid", ""),
                "device_name": row.get("device_name", ""),
            }
            if identity is not None and row_identity != identity:
                raise RuntimeError(f"{path} mixes multiple device identities")
            identity = row_identity
    if not rows or identity is None:
        raise RuntimeError(f"{path} has no successful config for M={M}, N={N}, K={K}")
    return rows, identity


def validate_joint_minimax(
    paths: list[Path],
    config: dict[str, int],
    M: int,
    N: int,
    K: int,
) -> list[dict[str, object]]:
    if len(paths) < 2:
        raise ValueError("joint minimax provenance requires at least two tuning logs")
    parsed = [_successful_configs(path, M, N, K) for path in paths]
    identities = [identity for _, identity in parsed]
    uuids = [identity["device_uuid"] for identity in identities]
    if any(not uuid for uuid in uuids) or len(set(uuids)) != len(uuids):
        raise RuntimeError("joint tuning logs must identify distinct device UUIDs")
    common = set(parsed[0][0]).intersection(*(set(rows) for rows, _ in parsed[1:]))
    if not common:
        raise RuntimeError("joint tuning logs have no commonly successful configuration")
    best_key = min(common, key=lambda key: (max(rows[key] for rows, _ in parsed), key))
    if _config_key(config) != best_key:
        raise RuntimeError("explicit configuration is not the joint minimax winner")
    provenance = []
    for path, (rows, identity) in zip(paths, parsed):
        provenance.append(
            {
                "log": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                **identity,
                "selected_latency_ms": rows[best_key],
            }
        )
    return provenance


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
        "tir": tir_path.name,
        "device_cuda": device_path.name,
        "host_wrapper": host_path.name,
        "executable": library_path.name,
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
    parser.add_argument("--unfused-tuning-log", default="results/unfused_tuning_log.csv")
    parser.add_argument("--joint-tuning-logs", nargs="+", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--require-tuned-config", action="store_true")
    parser.add_argument("--block-m", type=int)
    parser.add_argument("--block-k", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--num-stages", type=int)
    args = parser.parse_args()
    if args.device < 0 or args.device >= torch.cuda.device_count():
        raise ValueError(
            f"CUDA device {args.device} is unavailable; detected {torch.cuda.device_count()} devices"
        )

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    explicit_values = (args.block_m, args.block_k, args.threads, args.num_stages)
    if any(value is not None for value in explicit_values) and not all(
        value is not None for value in explicit_values
    ):
        raise ValueError("block-m, block-k, threads, and num-stages must be provided together")
    best = None
    config_source = "tuned"
    config_provenance: list[dict[str, object]] = []
    if all(value is not None for value in explicit_values):
        best = {
            "block_m": args.block_m,
            "block_k": args.block_k,
            "threads": args.threads,
            "num_stages": args.num_stages,
        }
        config_source = "explicit"
        if args.joint_tuning_logs:
            config_provenance = validate_joint_minimax(
                args.joint_tuning_logs, best, args.M, args.N, args.K
            )
            config_source = "joint_minimax"
        elif args.require_tuned_config:
            raise RuntimeError(
                "explicit config with --require-tuned-config requires --joint-tuning-logs"
            )
    else:
        best = load_best_config(args.tuning_log, args.M, args.N, args.K)
    if best is None and args.require_tuned_config:
        raise RuntimeError(
            f"no valid tuned config for M={args.M}, N={args.N}, K={args.K} "
            f"in {args.tuning_log}"
        )
    fused_name = "fused_tuned"
    if best is None:
        best = {"block_m": 32, "block_k": 32, "threads": 128, "num_stages": 3}
        config_source = "default"
        fused_name = "fused_default"

    unfused_best = load_best_unfused_configs(
        args.unfused_tuning_log, args.M, args.N, args.K
    )
    if unfused_best is None:
        if args.require_tuned_config:
            raise RuntimeError(
                f"no valid tuned unfused configs for M={args.M}, N={args.N}, K={args.K} "
                f"in {args.unfused_tuning_log}"
            )
        unfused_best = {
            "matmul": {
                "block_m": min(128, args.M),
                "block_n": min(128, args.N),
                "block_k": 32,
                "threads": 128,
                "num_stages": 3,
            },
            "softmax": {"block_m": min(16, args.M), "threads": 128},
        }

    with torch.cuda.device(args.device):
        kernels = {
            "unfused_matmul": make_matmul(
                args.M,
                args.N,
                args.K,
                block_M=unfused_best["matmul"]["block_m"],
                block_N=unfused_best["matmul"]["block_n"],
                block_K=unfused_best["matmul"]["block_k"],
                threads=unfused_best["matmul"]["threads"],
                num_stages=unfused_best["matmul"]["num_stages"],
            ),
            "unfused_softmax": make_softmax(
                args.M,
                args.N,
                block_M=unfused_best["softmax"]["block_m"],
                threads=unfused_best["softmax"]["threads"],
            ),
            fused_name: make_fused_gemm_softmax(
                args.M,
                args.N,
                args.K,
                block_M=best["block_m"],
                block_K=best["block_k"],
                threads=best["threads"],
                num_stages=best["num_stages"],
            ),
        }
        properties = torch.cuda.get_device_properties(args.device)
        artifacts = {
            name: export_kernel(name, kernel, output_dir) for name, kernel in kernels.items()
        }

    manifest = {
        "shape": {"M": args.M, "N": args.N, "K": args.K},
        "versions": {
            "torch": torch.__version__,
            "tilelang": tilelang.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": properties.name,
            "device_id": args.device,
            "device_uuid": str(properties.uuid),
        },
        "fused_config": best,
        "unfused_config": unfused_best,
        "config_source": config_source,
        "config_provenance": config_provenance,
        "artifacts": artifacts,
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
