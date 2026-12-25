# Unfolding Sliding Windows Into One Matrix Multiply Saturates Vector Hardware at Bounded Space Cost

- **Domain:** `cmu-10714-deep-learning-systems-concepts-research`
- **Primary Source:** `raw-material/sources/dlsys-lectures.html` (SHA-256: `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`, `selected_sections_read`)
- **Supporting Prior Pass:** `analysis/why-ladder/im2col-convolution-to-gemm.json`
- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`

**Why do nested sliding-window loops leave matrix-multiply hardware mostly idle, and when does unfolding patches into a single dense matrix multiply overflow memory unless computed on the fly?**

## 1. Source-Pinned Problem Statement
CMU 10-414/714 (Lecture 11, *Convolutional Networks*, in `raw-material/sources/dlsys-lectures.html`) addresses why naive 6- or 7-deep nested sliding-window loops fail to saturate modern vector and matrix hardware: irregular spatial indexing stalls cache prefetching and leaves matrix-multiply units idle.

## 2. Mechanism & Memory-Compute Tradeoff
- **Lowering via `im2col`:** Each $K \times K \times C_{\text{in}}$ receptive-field patch across $H_{\text{out}} \times W_{\text{out}}$ output positions is unfolded into a column (or row) of a 2D matrix of shape $(H_{\text{out}} W_{\text{out}}) \times (K^2 C_{\text{in}})$.
- **Single dense GEMM:** Multiplying this unfolded matrix by the reshaped filter matrix $(K^2 C_{\text{in}}) \times C_{\text{out}}$ computes the exact same mathematical convolution in one cache-tiled, vectorized matrix-multiply call.
- **Memory amplification:** Because adjacent receptive fields overlap, materializing the unfolded matrix explicitly duplicates input elements by a factor of $K^2$ (for stride 1).
- **Implicit GEMM:** Production GPU routines avoid materializing the $K^2$-expanded buffer in global memory by computing patch coordinates on the fly inside registers and shared memory.

## 3. Fundamental Limit & Evidence Boundaries
- **Fundamental Limit:** `waiting_or_movement` — trades bounded temporary space (or on-the-fly address arithmetic) to pack scattered receptive fields into contiguous, cache-tiled GEMM operands.
- **Reversal Condition:** For large 3D filter windows or large $K \times K$ windows with stride 1, explicit `im2col` materialization can exceed available device RAM unless replaced by implicit GEMM.
- **Scope Boundary:** Covers dense 2D spatial convolution lowering; depthwise separable convolutions have lower arithmetic intensity ($C_{\text{in}}=1$ per group) and benefit less from GEMM lowering.
