"""Zero-GPU lab: Operator fusion memory-traffic savings and register-spill crossover."""
from __future__ import annotations


def _model_step_time_ms(
    n_elements: int,
    k_ops: int,
    fused: bool,
    hbm_bw_gb_s: float = 900.0,
    launch_overhead_ms: float = 0.015,
    register_cap_ops: int = 8,
    spill_penalty_per_extra_op: float = 2.0,
) -> tuple[float, int]:
    bytes_per_elem = 4.0
    if not fused:
        hbm_trips = 2 * k_ops
        launches = k_ops
    else:
        spill_trips = max(0, k_ops - register_cap_ops) * spill_penalty_per_extra_op
        hbm_trips = 2 + spill_trips
        launches = 1
    gb_moved = (n_elements * bytes_per_elem * hbm_trips) / 1e9
    time_ms = (gb_moved / hbm_bw_gb_s) * 1e3 + launches * launch_overhead_ms
    return time_ms, hbm_trips


def simulate() -> dict:
    """Compare unfused vs fused elementwise chains and sweep K to find register-spill crossover."""
    n_elements = 16_000_000
    t_unfused_4, trips_unfused_4 = _model_step_time_ms(n_elements, k_ops=4, fused=False)
    t_fused_4, trips_fused_4 = _model_step_time_ms(n_elements, k_ops=4, fused=True)
    speedup_k4 = t_unfused_4 / t_fused_4
    assert speedup_k4 > 3.0
    assert trips_fused_4 == 2 and trips_unfused_4 == 8

    # Parameter sweep: fusion depth K vs register capacity (8 ops) -> spill crossover
    sweep = []
    spill_onset_k = None
    for k_ops in [2, 4, 8, 12, 16, 24]:
        tu, _ = _model_step_time_ms(n_elements, k_ops=k_ops, fused=False)
        tf, trips_f = _model_step_time_ms(n_elements, k_ops=k_ops, fused=True)
        spilled = trips_f > 2
        if spilled and spill_onset_k is None:
            spill_onset_k = k_ops
        sweep.append({"k_ops": k_ops, "fused_hbm_trips": trips_f, "speedup": round(tu / tf, 2), "spilled": spilled})

    assert spill_onset_k == 12
    assert sweep[-1]["speedup"] < sweep[2]["speedup"]  # speedup degrades once registers spill
    return {
        "lab": "lab06_operator_fusion_and_kernel_launch",
        "topic": "operator-fusion-and-kernel-launch",
        "status": "passed",
        "metrics": {
            "k4_unfused_trips": trips_unfused_4,
            "k4_fused_trips": trips_fused_4,
            "k4_speedup_x": round(speedup_k4, 2),
            "register_spill_onset_k": spill_onset_k,
            "sweep": sweep,
        },
        "verified_claim": (
            f"Fusing K=4 ops cuts HBM trips from {trips_unfused_4} to {trips_fused_4} ({speedup_k4:.2f}x speedup); "
            f"sweeping K shows register spilling begins at K={spill_onset_k}, degrading fusion speedup."
        ),
    }


if __name__ == "__main__":
    print(simulate())
