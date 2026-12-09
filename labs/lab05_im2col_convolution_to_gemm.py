"""Zero-GPU lab: im2col convolution lowering and memory-amplification boundary."""
from __future__ import annotations


def _naive_conv2d(image: list[list[float]], kernel: list[list[float]]) -> list[list[float]]:
    h, w = len(image), len(image[0])
    k = len(kernel)
    out_h, out_w = h - k + 1, w - k + 1
    out = [[0.0] * out_w for _ in range(out_h)]
    for i in range(out_h):
        for j in range(out_w):
            acc = 0.0
            for ki in range(k):
                for kj in range(k):
                    acc += image[i + ki][j + kj] * kernel[ki][kj]
            out[i][j] = acc
    return out


def _im2col_gemm_conv2d(
    image: list[list[float]], kernel: list[list[float]]
) -> tuple[list[list[float]], int]:
    h, w = len(image), len(image[0])
    k = len(kernel)
    out_h, out_w = h - k + 1, w - k + 1
    rows = []
    for i in range(out_h):
        for j in range(out_w):
            row = [image[i + ki][j + kj] for ki in range(k) for kj in range(k)]
            rows.append(row)
    flat_k = [kernel[ki][kj] for ki in range(k) for kj in range(k)]
    out = [[0.0] * out_w for _ in range(out_h)]
    for idx, row in enumerate(rows):
        out[idx // out_w][idx % out_w] = sum(a * b for a, b in zip(row, flat_k))
    unfolded_elements = len(rows) * len(flat_k)
    return out, unfolded_elements


def simulate() -> dict:
    """Verify exact numerical equivalence and sweep kernel size K to find RAM overflow crossover."""
    h, w = 32, 32
    image = [[float((i * 7 + j * 3) % 11) for j in range(w)] for i in range(h)]
    kernel = [[0.25, -0.5, 0.25], [0.5, 1.0, 0.5], [-0.25, 0.5, -0.25]]

    ref = _naive_conv2d(image, kernel)
    got, unfolded_elems = _im2col_gemm_conv2d(image, kernel)
    max_diff = max(abs(ref[i][j] - got[i][j]) for i in range(len(ref)) for j in range(len(ref[0])))
    assert max_diff < 1e-12

    # Parameter sweep: kernel size K vs explicit im2col memory amplification against a 16x RAM budget
    budget_multiplier = 16.0
    input_elems = h * w
    sweep = []
    crossover_k = None
    for k in [1, 3, 5, 7, 9]:
        out_h, out_w = h - k + 1, w - k + 1
        amplification = (out_h * out_w * k * k) / input_elems
        fits_explicit = amplification <= budget_multiplier
        if not fits_explicit and crossover_k is None:
            crossover_k = k
        sweep.append({"k": k, "amplification_x": round(amplification, 2), "fits_explicit": fits_explicit})

    assert crossover_k == 5
    return {
        "lab": "lab05_im2col_convolution_to_gemm",
        "topic": "im2col-convolution-to-gemm",
        "status": "passed",
        "metrics": {
            "max_numerical_diff": max_diff,
            "k3_unfolded_elements": unfolded_elems,
            "k3_amplification_x": round(unfolded_elems / input_elems, 2),
            "budget_multiplier_cap": budget_multiplier,
            "explicit_im2col_overflow_k": crossover_k,
            "sweep": sweep,
        },
        "verified_claim": (
            f"im2col+GEMM matches naive conv2d to {max_diff:.1e}; sweeping K shows explicit "
            f"im2col exceeds {budget_multiplier:.0f}x input RAM at K={crossover_k} (requiring implicit GEMM)."
        ),
    }


if __name__ == "__main__":
    print(simulate())
