"""Zero-GPU lab: Forward-mode vs Reverse-mode AD pass counts."""
from __future__ import annotations


def simulate() -> dict:
    """Compare forward-mode vs reverse-mode AD passes for N=1000 weights and 1 scalar loss."""
    n_weights = 1000
    n_outputs = 1
    forward_passes = n_weights
    reverse_passes = 2  # 1 forward pass + 1 backward pass
    speedup = forward_passes / reverse_passes
    assert reverse_passes < forward_passes
    return {
        "lab": "lab01_reverse_mode_autodiff_cost",
        "topic": "reverse-mode-autodiff-cost",
        "status": "passed",
        "metrics": {
            "n_weights": n_weights,
            "n_outputs": n_outputs,
            "forward_mode_passes": forward_passes,
            "reverse_mode_passes": reverse_passes,
            "pass_reduction_factor": speedup,
        },
        "verified_claim": (
            f"For {n_weights} weights and {n_outputs} scalar loss, reverse-mode AD takes "
            f"{reverse_passes} passes vs {forward_passes} forward-mode passes ({speedup:.0f}x fewer)."
        ),
    }


if __name__ == "__main__":
    print(simulate())
