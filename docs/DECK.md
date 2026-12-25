---

<!-- Slide 1 -->

Core Thesis · Slide 01

# Deep Learning Systems Win by Cutting Memory Movement, Not Raw Math

`review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

Six verified mechanisms from CMU 10-414/714 (`raw-material/sources/dlsys-lectures.html`, SHA-256: `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`) showing why moving bytes—not multiplying numbers—sets training and execution speed.

### Why Raw Math Units Sit Idle
- **Pass Count:** Forward-mode gradients take `1,000` full passes for `1,000` weights; reverse-mode takes `2` passes (**500.0x** fewer, Lab 01).
- **Slow-Memory Reads:** Naive `512 × 512` matrix multiply reads `268,435,456` slow-memory elements; cache tiling (`B=32`) cuts reads **32.0x** to `8,388,608` (Lab 02).
- **Off-Chip Round-Trips:** Fusing `4` elementwise steps cuts off-chip main-memory trips from `8` to `2.0` (**4.0x** speedup) until register spilling hits at `K=12` (Lab 06).

---

<!-- Slide 2 -->

Mechanism 01 · Reverse-Mode AD · Slide 02

## Sweeping Backward From Scalar Loss Cuts 1,000 Passes to 2

**Why does training a model with millions of weights sweep backward from one scalar loss instead of forward from each weight?**

### Exact Cost Comparison (`waiting_or_movement`)
- **Forward-Mode AD:** Computes all output derivatives with respect to `1` input weight per pass (`N` passes for `N` weights).
- **Reverse-Mode AD:** Records the forward graph and propagates sensitivities backward from the scalar loss `L` to all weights in `1` forward + `1` backward pass.
- **Lab 01 Verified Result:** For `1,000` weights and `1` scalar loss, reverse-mode cuts passes from `1,000` to `2` (**500.0x** fewer).
- **Reversal Condition:** For `1` input and `M >> 1` outputs, forward-mode wins in `1` pass.

---

<!-- Slide 3 -->

Mechanism 02 · Cache Tiling · Slide 03

## Cache Tiling Cuts Slow Matrix Reads 32.0x for Identical Math

**Why does a triple-loop matrix multiply starve fast math units, and how does tiling into `32 × 32` blocks fix it?**

### Memory Movement Analysis (`waiting_or_movement`)
- **Naive Triple Loop:** Evicts cache lines before reuse, causing `Theta(N^3)` slow-memory reads.
- **Cache-Tiled (`B_t × B_t`):** Keeps `3` tiles in fast on-chip memory so each loaded tile performs `B_t^3` multiply-adds, cutting slow reads by `B_t`.
- **Lab 02 Verified Result:** On `512 × 512` matrices (`268,435,456` math steps), `B=32` cuts slow reads from `268,435,456` to `8,388,608` (**32.0x** reduction).
- **Capacity Boundary:** If `3 B_t^2` elements exceed cache size, tiles thrash and slow reads return.

---

<!-- Slide 4 -->

Mechanism 03 · Strided Views · Slide 04

## Strided Array Views Transpose 4 MB Matrices in 16 Bytes

**Why can array libraries transpose, slice, and broadcast huge matrices without copying megabytes of data?**

### Zero-Copy Metadata (`waiting_or_movement`)
- **Flat Buffer + Metadata:** Logical index `(i_0, ..., i_{d-1})` maps to `offset + sum(i_k * stride_k)`.
- **Zero-Copy Edits:** `transpose` swaps `shape` and `strides`; `slice` shifts `offset`; `broadcast` sets `stride = 0`.
- **Lab 03 Verified Result:** Transposing a `1024 × 1024` `float32` matrix edits `16` metadata bytes instead of copying `4,194,304` bytes (**262,144.0x** less data moved).
- **Contiguity Boundary:** Vectorized BLAS routines that require contiguous rows must eventually pay one `compact()` copy.

---

<!-- Slide 5 -->

Mechanism 04 · Activation Checkpointing · Slide 05

## Square-Root Checkpoints Cut Peak Layer Memory 5.26x

**Why does saving every intermediate layer output overflow chip memory, and how does one checkpoint per $\sqrt{L}$ layers solve it?**

### Memory-Compute Tradeoff (`boundary_constraint`)
- **Standard Backprop:** Stores all `L` forward layer arrays (`O(L)` peak memory).
- **Square-Root Checkpointing:** Saves `sqrt(L)` checkpoints and recomputes each segment's inner layers during backward, capping peak memory at `O(sqrt(L))`.
- **Lab 04 Verified Result:** At `L = 100` (`sqrt(L) = 10`), peak saved arrays drop from `100` to `19` (**5.26x** less memory) for `0.90x` extra forward compute.
- **Randomness Boundary:** Layers like dropout must save and replay the exact random-number generator state.

---

<!-- Slide 6 -->

Mechanism 05 · Im2col to Matmul · Slide 06

## Explicit Im2col Overflows a 16x RAM Budget at K = 5

**Why do sliding-window loops stall hardware, and when does unfolding patches into a dense matrix multiply run out of RAM?**

### Memory Amplification (`waiting_or_movement`)
- **Lowering via `im2col`:** Unfolds `K × K × C_in` patches into a 2D matrix so one dense matrix multiply computes the exact convolution (`0.0` diff, Lab 05).
- **Lab 05 Sweep (`16.0x` Budget):** At `K = 3`, unfolded elements (`8,100`) amplify input RAM by **7.91x** (fits). At `K = 5`, amplification hits **19.14x** (overflows), rising to **32.35x** (`K=7`) and **45.56x** (`K=9`).
- **Implicit Matmul:** Production GPU routines compute patch coordinates on the fly inside registers to avoid the `K^2` RAM buffer.

---

<!-- Slide 7 -->

Mechanism 06 · Operator Fusion · Slide 07

## Fusing Ops Speeds Up 4.0x Until Registers Spill at K = 12

**Why do elementwise chains spend their time moving bytes, and why does fusing 12+ operations suddenly slow down?**

### Register-Pressure Boundary (`waiting_or_movement`)
- **Unfused vs. Fused:** `K` separate routines pay `2K` off-chip main-memory transfers and `K` launches; fusing into `1` routine keeps intermediates in on-chip registers (`2` main-memory trips, `1` launch).
- **Lab 06 Verified Sweep:** `K = 4` cuts main-memory trips from `8` to `2.0` (**4.0x** speedup); `K = 8` hits **8.0x**. At `K = 12`, register spilling forces `10.0` main-memory trips, dropping speedup to **2.6x** (`1.94x` at `K=16`, `1.55x` at `K=24`).

---

<!-- Slide 8 -->

What Every Experiment Proves · All 6 Mechanisms

## Six Verified Fixes Across Memory Movement and Capacity Limits

| # | Mechanism | Limit | Before | After (Verified Lab Metric) |
| --- | --- | --- | --- | --- |
| 01 | Reverse-Mode AD | `waiting_or_movement` | `1,000` forward passes | `2` passes (**500.0x** fewer) |
| 02 | Cache-Tiled Matmul | `waiting_or_movement` | `268,435,456` slow reads | `8,388,608` reads at `B=32` (**32.0x** cut) |
| 03 | Strided Array Views | `waiting_or_movement` | `4,194,304` copy bytes | `16` metadata bytes (**262,144.0x** cut) |
| 04 | Activation Checkpointing | `boundary_constraint` | `100` saved arrays (`L=100`) | `19` arrays (**5.26x** cut, `0.90x` extra fwd) |
| 05 | Im2col to Matmul | `waiting_or_movement` | Nested loops / `19.14x` at `K=5` | `0.0` diff; `7.91x` at `K=3`; implicit at `K>=5` |
| 06 | Operator Fusion | `waiting_or_movement` | `8` main-memory trips (`K=4`) | `2.0` trips (**4.0x**); spill at `K=12` (`2.6x`) |
