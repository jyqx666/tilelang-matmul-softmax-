"""Validate and display the planned two-GPU row partition."""

from __future__ import annotations

import argparse

from .multi_gpu_bench import validate_cuda_devices
from .multi_gpu_kernel import make_row_shards


def parse_device_ids(value: str) -> list[int]:
    device_ids = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not device_ids:
        raise argparse.ArgumentTypeError("provide at least two device IDs, for example: 0,1")
    return device_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=parse_device_ids, default=parse_device_ids("0,1"))
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=1024)
    args = parser.parse_args()

    validate_cuda_devices(args.devices)
    shards = make_row_shards(args.M, args.devices)

    print(f"Planned GEMM + Softmax shape: M={args.M}, N={args.N}, K={args.K}")
    for shard in shards:
        print(
            f"cuda:{shard.device_id} <- rows [{shard.row_start}, {shard.row_end}) "
            f"({shard.rows} rows)"
        )
    print("Scaffold ready; TileLang execution will be connected in the next implementation step.")


if __name__ == "__main__":
    main()
