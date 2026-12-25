# Six Memory and Math Mechanisms Inside Deep Learning Systems

`review_status: draft_awaiting_meaning_review` · `claims_allowed: false`

A plain-language guide to why neural network training and execution stall on memory movement rather than raw arithmetic—and how six core mechanisms from CMU 10-414/714 (`raw-material/sources/dlsys-lectures.html`, SHA-256: `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`) fix those stalls.

## Why Deep Learning Systems Spend Most of Their Time Moving Bytes Instead of Multiplying Numbers

**Why does a modern graphics chip with fast math units still sit idle during matrix multiplies, convolutions, and elementwise chains unless software reorganizes memory layout and execution order?**

Training a neural network means passing numbers forward through layers to measure prediction error, then sweeping backward to compute how much each weight should change. Across all six mechanisms in CMU 10-714: Deep Learning Systems, raw arithmetic is rarely the bottleneck. Instead, every bottleneck traces back to two physical limits: **waiting on data movement** (`waiting_or_movement`) across slow off-chip memory wires, and **hard memory or register capacity limits** (`boundary_constraint`) on the chip.

## 1. Reversing the Graph Sweep Cuts Gradient Passes From 1,000 to 2 (`waiting_or_movement`)

**Why does computing gradients for millions of weights require sweeping backward from the single scalar loss instead of sweeping forward from each weight?**

A model's training error is a single scalar loss $L \in \mathbb{R}$ that depends on $N$ trainable weights $\theta \in \mathbb{R}^N$. Forward-mode automatic differentiation pushes directional derivatives from inputs to outputs, so one pass gives derivatives for all outputs with respect to one input weight—requiring $N$ separate passes. Reverse-mode automatic differentiation records the forward operation graph and sweeps sensitivities backward from $L$ to every weight in one forward pass plus one backward pass.

In `lab01_reverse_mode_autodiff_cost`, for `1,000` weights and `1` scalar loss, forward-mode takes `1,000` passes while reverse-mode takes `2` passes—a **500.0x** pass reduction. The tradeoff is memory: intermediate forward outputs must stay saved (or be recomputed) until the backward pass reaches them. If a function instead maps `1` input to $M \gg 1$ outputs, forward-mode wins in `1` pass.

## 2. Cache Tiling Cuts Slow Matrix Reads 32.0x Without Changing Math (`waiting_or_movement`)

**Why does a triple-loop matrix multiply leave math units starved, and how does splitting matrices into cache-sized tiles cut slow-memory reads by 32.0x?**

Multiplying two $N \times N$ matrices ($C = A B$) requires $2N^3$ arithmetic steps. In a naive triple loop, streaming rows of $A$ and columns of $B$ evicts cache lines before values can be reused, forcing $\Theta(N^3)$ slow main-memory reads. Splitting $A$, $B$, and $C$ into $B_t \times B_t$ tiles sized so three tiles fit simultaneously in fast on-chip memory lets each loaded pair of tiles perform $B_t^3$ multiply-adds while occupying $2B_t^2$ fast-memory slots.

In `lab02_cache_tiled_matrix_multiplication`, for a `512 × 512` matrix multiply (`268,435,456` total arithmetic steps), tiling with `B = 32` cuts slow-memory element reads from `268,435,456` down to `8,388,608`—a **32.0x** data-movement reduction for the exact same math. If $3B_t^2$ elements exceed on-chip cache or register capacity, tiles evict each other mid-block and slow-memory reads jump back up.

## 3. Strided Array Views Transpose 4 MB Matrices in 16 Bytes (`waiting_or_movement`)

**Why can array libraries transpose, slice, and broadcast huge matrices by editing 16 bytes of metadata instead of copying megabytes of data?**

Array libraries store a multi-dimensional array as one flat 1D buffer paired with metadata (`shape`, `strides`, `offset`). Logical index $(i_0, i_1, \dots, i_{d-1})$ maps directly to flat address $\text{offset} + \sum_{k=0}^{d-1} i_k \cdot \text{stride}_k$. A transpose swaps `shape` and `strides` entries in $O(1)$ writes; a slice shifts `offset` and `shape`; a broadcast sets `stride = 0` along the repeated axis.

In `lab03_strided_array_views_zero_copy`, transposing a `1024 × 1024` `float32` matrix (`4,194,304` bytes) updates only `16` bytes of stride metadata—a **262,144.0x** reduction in bytes moved. The boundary is contiguity and aliasing: vectorized linear-algebra routines that require contiguous memory must eventually pay a single `compact()` copy, and in-place edits to one view change all views sharing that buffer.

## 4. Square-Root Checkpointing Cuts Peak Layer Memory 5.26x (`boundary_constraint`)

**Why does saving every intermediate layer output overflow chip memory during training, and how does keeping one checkpoint every $\sqrt{L}$ layers fix it?**

Standard reverse-mode differentiation saves all $L$ forward layer outputs in device memory, so peak memory grows linearly as $O(L)$. Dividing the $L$ layers into segments of length $\sqrt{L}$, saving only $\sqrt{L}$ segment checkpoints during the forward pass, and recomputing each segment's inner layers on the fly during the backward pass caps peak saved arrays at $\sqrt{L}$ checkpoints plus $\sqrt{L}$ local segment arrays—$O(\sqrt{L})$ memory.

In `lab04_activation_checkpointing_tradeoff`, for $L = 100$ layers with segment length $\sqrt{L} = 10$, checkpointing cuts peak saved layer arrays from `100` down to `19`—a **5.26x** memory reduction at the cost of `0.90x` extra forward compute. Layers with random draws (such as dropout) must save and replay the exact random-number generator state so recomputed backward values match the forward pass.

## 5. Unfolding Convolutions Into Matrix Multiplies Hits a 16x Memory Wall at K = 5 (`waiting_or_movement`)

**Why do nested sliding-window loops stall vector hardware, and when does unfolding patches into a dense matrix multiply overflow RAM?**

Nested 6- or 7-deep sliding-window loops index memory irregularly and leave matrix-multiply units idle. Lowering via `im2col` unfolds every $K \times K \times C_{\text{in}}$ patch across $H_{\text{out}} \times W_{\text{out}}$ output positions into a 2D matrix of shape $(H_{\text{out}} W_{\text{out}}) \times (K^2 C_{\text{in}})$, turning the entire convolution into one dense, cache-tiled matrix multiply.

In `lab05_im2col_convolution_to_gemm`, `im2col` plus matrix multiply matches naive 2D convolution to `0.0` numerical difference. However, overlapping patches duplicate input elements by $K^2$ (for stride 1): at $K = 3$, unfolded elements reach `8,100` (`7.91x` amplification, fitting inside a `16.0x` RAM budget), while at $K = 5$ amplification jumps to `19.14x` (and `32.35x` at $K = 7$, `45.56x` at $K = 9$), overflowing the explicit buffer budget and requiring implicit matrix multiplication that computes patch coordinates on the fly inside registers.

## 6. Fusing Elementwise Chains Cuts Off-Chip Trips 4.0x Until Registers Spill at K = 12 (`waiting_or_movement`)

**Why do chains of simple elementwise steps spend almost all their time moving bytes, and why does fusing 12 or more steps at once reverse the speedup?**

Running $k$ elementwise operations as separate device routines forces $k$ full reads and $k$ full writes to off-chip memory ($2k$ main-memory transfers per element) plus $k$ launch overheads. Fusing the chain into one compiled routine keeps intermediate values in on-chip per-thread registers, cutting off-chip memory trips from $2k$ down to `2` (one read, one write) with `1` launch.

In `lab06_operator_fusion_and_kernel_launch`, fusing $K = 4$ operations cuts main-memory trips from `8` to `2.0` for a **4.00x** speedup (and `8.00x` at $K = 8$). Sweeping further reveals the register-pressure boundary: at $K = 12$, per-thread registers overflow into slow local memory, jumping main-memory trips back to `10.0` and dropping speedup to `2.60x` (and `1.94x` at $K = 16$, `1.55x` at $K = 24$).

## How Every Systems Experiment Measures Memory, Speed, and Reuse

| # | Mechanism | Limit | Verified Lab Result |
| --- | --- | --- | --- |
| 01 | **Reverse-Mode Autodiff** | `waiting_or_movement` | `2` passes vs `1,000` forward passes (**500.0x** fewer) |
| 02 | **Cache-Tiled Matmul** | `waiting_or_movement` | `8,388,608` vs `268,435,456` slow reads at `B=32` (**32.0x** cut) |
| 03 | **Strided Array Views** | `waiting_or_movement` | `16` metadata bytes vs `4,194,304` copy bytes (**262,144.0x** cut) |
| 04 | **Activation Checkpointing** | `boundary_constraint` | `19` vs `100` peak arrays at `L=100` (**5.26x** less RAM, `0.90x` extra forward) |
| 05 | **Im2col to Matmul** | `waiting_or_movement` | `0.0` numerical diff; `7.91x` RAM at `K=3`, overflows `16x` budget at `K=5` (`19.14x`) |
| 06 | **Operator Fusion** | `waiting_or_movement` | `8` → `2.0` main-memory trips at `K=4` (**4.0x** speedup); register spill at `K=12` (`2.6x`) |
