"""Tests for the fair fused-versus-unfused experiment contract."""

from __future__ import annotations

import csv

from bench_harness import load_best_unfused_configs
from tune_unfused import _candidate_rows


def test_unfused_search_covers_both_components() -> None:
    candidates = _candidate_rows()
    assert sum(component == "matmul" for component, *_ in candidates) == 108
    assert sum(component == "softmax" for component, *_ in candidates) == 6


def test_unfused_selector_requires_and_selects_both_components(tmp_path) -> None:
    path = tmp_path / "unfused.csv"
    fieldnames = [
        "component", "M", "N", "K", "block_M", "block_N", "block_K",
        "threads", "num_stages", "latency_ms", "status",
    ]
    rows = [
        {
            "component": "matmul", "M": 1024, "N": 256, "K": 1024,
            "block_M": 64, "block_N": 128, "block_K": 32, "threads": 128,
            "num_stages": 3, "latency_ms": 0.04, "status": "ok",
        },
        {
            "component": "matmul", "M": 1024, "N": 256, "K": 1024,
            "block_M": 128, "block_N": 128, "block_K": 64, "threads": 256,
            "num_stages": 2, "latency_ms": 0.03, "status": "ok",
        },
        {
            "component": "softmax", "M": 1024, "N": 256, "K": 1024,
            "block_M": 16, "block_N": "", "block_K": "", "threads": 128,
            "num_stages": "", "latency_ms": 0.02, "status": "ok",
        },
        {
            "component": "softmax", "M": 1024, "N": 256, "K": 1024,
            "block_M": 32, "block_N": "", "block_K": "", "threads": 256,
            "num_stages": "", "latency_ms": 0.01, "status": "ok",
        },
    ]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    assert load_best_unfused_configs(path, 1024, 256, 1024) == {
        "matmul": {
            "block_m": 128,
            "block_n": 128,
            "block_k": 64,
            "threads": 256,
            "num_stages": 2,
        },
        "softmax": {"block_m": 32, "threads": 256},
    }

    rows = [row for row in rows if row["component"] == "matmul"]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    assert load_best_unfused_configs(path, 1024, 256, 1024) is None


def test_unfused_selector_ignores_unstable_finalists(tmp_path) -> None:
    path = tmp_path / "validated.csv"
    fieldnames = [
        "component", "M", "N", "K", "block_M", "block_N", "block_K",
        "threads", "num_stages", "latency_ms", "validated_latency_ms", "stable", "status",
    ]
    rows = [
        {
            "component": "matmul", "M": 1024, "N": 256, "K": 1024,
            "block_M": 32, "block_N": 64, "block_K": 16, "threads": 128,
            "num_stages": 3, "latency_ms": 0.01, "validated_latency_ms": "",
            "stable": "no", "status": "ok",
        },
        {
            "component": "matmul", "M": 1024, "N": 256, "K": 1024,
            "block_M": 64, "block_N": 64, "block_K": 32, "threads": 128,
            "num_stages": 2, "latency_ms": 0.02, "validated_latency_ms": 0.021,
            "stable": "yes", "status": "ok",
        },
        {
            "component": "softmax", "M": 1024, "N": 256, "K": 1024,
            "block_M": 8, "block_N": "", "block_K": "", "threads": 256,
            "num_stages": "", "latency_ms": 0.01, "validated_latency_ms": 0.011,
            "stable": "yes", "status": "ok",
        },
    ]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    selected = load_best_unfused_configs(path, 1024, 256, 1024)
    assert selected is not None
    assert selected["matmul"]["block_m"] == 64
