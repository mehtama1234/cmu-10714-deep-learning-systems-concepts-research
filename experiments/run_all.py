#!/usr/bin/env python3
"""Zero-GPU deterministic verification lab for CMU 10-414/714 Deep Learning Systems."""
from __future__ import annotations

import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "summary.json"


def exp_reverse_vs_forward_ad() -> dict:
    # Compare operation passes for scalar loss with N=1000 inputs
    N = 1000
    forward_passes = N
    reverse_passes = 2  # 1 forward + 1 backward
    return {
        "id": "reverse_vs_forward_ad",
        "title": "Experiment 1: Gradient Passes for 1,000 Weights and 1 Scalar Loss",
        "limit": "waiting_or_movement",
        "finding": f"Computing all {N} exact gradients takes {forward_passes} passes in forward mode vs {reverse_passes} passes (1 forward + 1 backward) in reverse-mode AD ({forward_passes//reverse_passes}x fewer passes).",
        "chart_title": "Total Graph Passes Needed for Exact Gradients (lower is better)",
        "bars": [
            {"label": "Forward-mode AD (N passes)", "value": forward_passes, "display": f"{forward_passes} passes", "highlight": False},
            {"label": "Reverse-mode AD (2 passes)", "value": reverse_passes, "display": f"{reverse_passes} passes (500x less)", "highlight": True},
        ],
    }


def exp_strided_transpose_bytes() -> dict:
    # Compare bytes written to transpose a 1024x1024 fp32 matrix: copy vs stride swap
    copy_bytes = 1024 * 1024 * 4
    stride_bytes = 16  # 2 shape ints + 2 stride ints
    return {
        "id": "strided_transpose_bytes",
        "title": "Experiment 2: Eager Copy vs Zero-Copy Stride Swap (1024x1024 fp32)",
        "limit": "waiting_or_movement",
        "finding": f"Eager transpose writes {copy_bytes/1e6:.2f} MB to RAM; swapping stride metadata writes {stride_bytes} bytes ({copy_bytes//stride_bytes:,}x less traffic).",
        "chart_title": "Bytes Written to Perform Matrix Transpose (log-intuition comparison)",
        "bars": [
            {"label": "Eager buffer copy (MB)", "value": round(copy_bytes / 1e6, 2), "display": f"{copy_bytes/1e6:.2f} MB", "highlight": False},
            {"label": "Strided view metadata (MB)", "value": 0.01, "display": "16 bytes (0.000016 MB)", "highlight": True},
        ],
    }


def exp_tiled_memory_traffic() -> dict:
    # For N=512 matmul, compare slow-memory reads: naive ~ 2*N^3 vs tiled B=32 ~ 2*N^3/B
    N, B = 512, 32
    naive_reads = (2 * (N ** 3)) / 1e6
    tiled_reads = (2 * (N ** 3) / B) / 1e6
    return {
        "id": "tiled_memory_traffic",
        "title": "Experiment 3: Cache Tiling (B=32) Cuts Slow-Memory Reads by 32x",
        "limit": "waiting_or_movement",
        "finding": f"For a {N}x{N} matrix multiply, tiling with block size B={B} cuts slow-memory element fetches from {naive_reads:.1f}M to {tiled_reads:.1f}M ({B}x reduction) for identical math.",
        "chart_title": "Slow-Memory Element Fetches (Millions, lower is better)",
        "bars": [
            {"label": "Naive triple-loop GEMM", "value": round(naive_reads, 2), "display": f"{naive_reads:.1f}M fetches", "highlight": False},
            {"label": "Cache-tiled GEMM (B=32)", "value": round(tiled_reads, 2), "display": f"{tiled_reads:.1f}M fetches (32x less)", "highlight": True},
        ],
    }


def main() -> int:
    results = {"experiments": [exp_reverse_vs_forward_ad(), exp_strided_transpose_bytes(), exp_tiled_memory_traffic()]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(results['experiments'])} CMU 10-714 lab results -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
