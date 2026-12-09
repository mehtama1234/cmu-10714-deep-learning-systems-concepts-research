"""Zero-GPU lab: Activation checkpointing memory vs recompute tradeoff."""
from __future__ import annotations

import math


def simulate() -> dict:
    """Compare O(L) activation memory vs O(sqrt(L)) checkpointing for L=100 layers."""
    layers = 100
    segment = int(math.isqrt(layers))  # 10
    n_checkpoints = layers // segment  # 10

    standard_peak_tensors = layers
    checkpoint_peak_tensors = n_checkpoints + (segment - 1)  # checkpoints + active segment
    memory_reduction = standard_peak_tensors / checkpoint_peak_tensors

    standard_forward_evals = layers
    checkpoint_forward_evals = layers + (layers - n_checkpoints)  # initial + recomputed non-checkpoints
    extra_forward_ratio = (checkpoint_forward_evals - standard_forward_evals) / standard_forward_evals

    assert checkpoint_peak_tensors < standard_peak_tensors
    return {
        "lab": "lab04_activation_checkpointing_tradeoff",
        "topic": "activation-checkpointing-tradeoff",
        "status": "passed",
        "metrics": {
            "layers": layers,
            "segment_length": segment,
            "standard_peak_tensors": standard_peak_tensors,
            "checkpoint_peak_tensors": checkpoint_peak_tensors,
            "memory_reduction_factor": round(memory_reduction, 2),
            "extra_forward_compute_fraction": round(extra_forward_ratio, 2),
        },
        "verified_claim": (
            f"For L={layers} layers, sqrt(L)={segment} checkpointing cuts peak activation tensors "
            f"from {standard_peak_tensors} to {checkpoint_peak_tensors} ({memory_reduction:.2f}x less memory) "
            f"for {extra_forward_ratio:.2f}x extra forward compute."
        ),
    }


if __name__ == "__main__":
    print(simulate())
