"""Regression tests for multi-GPU measurement and numerical validity contracts."""

from __future__ import annotations

import csv
import time

import pytest
import torch

from bench_harness import validate_output
from dump_artifacts import validate_joint_minimax
from multi_gpu.multi_gpu_bench import (
    benchmark_host_path,
    benchmark_kernel_service,
    load_joint_best_config,
)
from multi_gpu.multi_gpu_kernel import synchronize_devices


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_per_device_events_exclude_host_delay() -> None:
    devices = (0, 1)

    def launch(profile: bool):
        outputs = []
        event_pairs = []
        for index, device_id in enumerate(devices):
            with torch.cuda.device(device_id):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                outputs.append(torch.ones(1024, device=f"cuda:{device_id}") + 1)
                end.record()
            event_pairs.append((start, end))
            if index == 0:
                time.sleep(0.01)
        if profile:
            return tuple(outputs), tuple(event_pairs)
        return tuple(outputs)

    kernel_samples = benchmark_kernel_service(
        lambda: launch(True), devices, warmup=1, iters=3
    )
    resident_samples = benchmark_host_path(
        lambda: launch(False), None, devices, warmup=1, iters=3
    )
    synchronize_devices(devices)

    assert max(max(samples) for samples in kernel_samples) < 1.0
    assert min(resident_samples) >= 9.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_validation_rejects_zero_softmax() -> None:
    reference = torch.full((2, 256), 1 / 256, device="cuda", dtype=torch.float16)
    with pytest.raises(AssertionError, match="sum to one"):
        validate_output(torch.zeros_like(reference), reference)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_joint_tuning_requires_matching_device_identity(tmp_path) -> None:
    paths = [tmp_path / "device0.csv", tmp_path / "device1.csv"]
    fieldnames = [
        "M", "N", "K", "device_id", "device_uuid", "block_M", "block_K",
        "threads", "num_stages", "latency_ms", "status",
    ]
    for device_id, path in enumerate(paths):
        properties = torch.cuda.get_device_properties(device_id)
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(
                {
                    "M": 512, "N": 256, "K": 1024, "device_id": device_id,
                    "device_uuid": str(properties.uuid), "block_M": 16, "block_K": 16,
                    "threads": 128, "num_stages": 3, "latency_ms": 0.025,
                    "status": "ok",
                }
            )

    assert load_joint_best_config(paths, 512, 256, 1024, [0, 1]) == {
        "block_m": 16,
        "block_k": 16,
        "threads": 128,
        "num_stages": 3,
    }

    text = paths[1].read_text()
    paths[1].write_text(text.replace(str(torch.cuda.get_device_properties(1).uuid), "wrong"))
    assert load_joint_best_config(paths, 512, 256, 1024, [0, 1]) is None


def test_artifact_provenance_requires_joint_minimax_winner(tmp_path) -> None:
    paths = [tmp_path / "device0.csv", tmp_path / "device1.csv"]
    fieldnames = [
        "M", "N", "K", "device_id", "device_uuid", "device_name", "block_M",
        "block_K", "threads", "num_stages", "latency_ms", "status",
    ]
    configs = [
        (16, 16, 128, 3, (0.0256, 0.0248)),
        (32, 32, 128, 3, (0.0300, 0.0290)),
    ]
    for device_id, path in enumerate(paths):
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for block_m, block_k, threads, stages, latencies in configs:
                writer.writerow(
                    {
                        "M": 512, "N": 256, "K": 1024, "device_id": device_id,
                        "device_uuid": f"gpu-{device_id}", "device_name": "test-gpu",
                        "block_M": block_m, "block_K": block_k, "threads": threads,
                        "num_stages": stages, "latency_ms": latencies[device_id],
                        "status": "ok",
                    }
                )

    winner = {"block_m": 16, "block_k": 16, "threads": 128, "num_stages": 3}
    provenance = validate_joint_minimax(paths, winner, 512, 256, 1024)
    assert [item["selected_latency_ms"] for item in provenance] == [0.0256, 0.0248]

    with pytest.raises(RuntimeError, match="not the joint minimax winner"):
        validate_joint_minimax(
            paths,
            {"block_m": 32, "block_k": 32, "threads": 128, "num_stages": 3},
            512,
            256,
            1024,
        )
