# cmu-10714-deep-learning-systems-concepts-research — Why Tiling Matrix Multiply Reuses Every Loaded Number Across Cache Lines

# Deep Survey: Cache-Tiled Matrix Multiplication

- **Domain:** `cmu-10714-deep-learning-systems-concepts-research`
- **Primary Source:** `raw-material/sources/dlsys-lectures.html` (SHA-256: `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`, `selected_sections_read`)
- **Supporting Prior Pass:** `analysis/why-ladder/cache-tiled-matrix-multiplication.json`

## 1. Source-Pinned Problem Statement
CMU 10-414/714 (Lecture 10: Hardware Acceleration for Linear Algebra; Lectures 12–13: Hardware Acceleration + GPUs and Implementation) covers why naive triple-loop matrix multiplication $C = A B$ for $N \times N$ matrices leaves arithmetic units starved, and how cache tiling restores arithmetic intensity without changing the arithmetic operation count ($2N^3$ FLOPs).

## 2. Mechanism & Memory Traffic Analysis
- **Naive triple-loop GEMM:** Streaming through $B$ column-by-column or $A$ row-by-row for each output element causes cache lines to be evicted before reuse. Slow main-memory (DRAM/HBM) element fetches scale as $\Theta(N^3)$.
- **Cache-tiled (blocked) GEMM:** Partitions $A$, $B$, and $C$ into $B_t \times B_t$ tiles sized so that three tiles fit simultaneously in fast on-chip memory (registers / L1 / shared memory).
- **Reuse factor:** Each loaded tile of $A$ and $B$ participates in $B_t^3$ multiply-adds while occupying $2 B_t^2$ elements in fast memory, increasing arithmetic intensity by a factor of $B_t$ and cutting slow-memory traffic from $\sim 2N^3$ element reads to $\sim 2N^3 / B_t$.

## 3. Fundamental Limit & Evidence Boundaries
- **Fundamental Limit:** `waiting_or_movement` — reduces data movement across the memory hierarchy by maximizing on-chip reuse per slow-memory fetch.
- **Capacity Boundary:** If $3 B_t^2$ elements exceed the target cache or register file capacity, tiles thrash (evict each other mid-block) and slow-memory traffic reverts toward the untiled regime.
- **Scope Boundary:** Applies to dense regular GEMM; sparse or irregular gather/scatter kernels do not achieve uniform $B_t$-fold reuse.

---

# Why Tiling Matrix Multiply Reuses Every Loaded Number Across Cache Lines

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** tile, reuse, fast, desk, trip

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can changing the loop order of the exact same additions and multiplications make code run twenty times faster?

Doing the same math in row-by-column order drags fresh numbers from slow storage on every step and throws them away after one use. Grouping the grid into small tiles that fit on your fast desk lets you reuse each fetched number many times per trip. Fewer trips let the math units run at full speed. If you pick a tile too big to fit on the fast desk, numbers spill back to slow storage and the speedup disappears.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Blocked matrix multiplication splits A, B, and C into cache-sized B-by-B tiles and accumulates all B-cubed multiply-adds inside fast registers or L1 cache before moving to the next tile.
2. **Why it helps:** Each loaded element is reused B times instead of once, cutting slow main-memory traffic by a factor of B while executing the exact same arithmetic.
3. **Why that matters:** Naive triple-loop matrix multiply evicts cache lines on every inner pass and stalls waiting on DRAM bandwidth.
4. **Simple picture:** Carrying a small tray of 16 ingredients to your cutting board and finishing all combinations on that tray before walking back to the pantry.
5. **What would disprove it:** If the chosen tile size exceeds L1 or L2 cache capacity, tiles evict each other mid-block and slow-memory traffic jumps back up.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Washing all the dishes in one rack together before putting them away instead of walking to the cabinet after rinsing each fork.
- **Where the analogy breaks:** CPU and GPU memory has multiple nested cache levels (registers, L1, L2, HBM), so real kernels tile across several hierarchy levels simultaneously.
- **Boundary / counterexample:** Applies to dense regular matrix multiplication; if tiles exceed cache capacity or access patterns are sparse and irregular, reuse collapses.
- **Transfer puzzle:** A database join scans two 10 GB tables on a server with 64 MB of fast cache. *Why does a block-nested join cut disk reads drastically compared to a row-by-row nested scan, and what happens if the block size is set to 128 MB?*
  - *Strong answer:* Explains that sizing blocks to fit fast cache multiplies data reuse per slow transfer by block size, and warns that a 128 MB block overflows the 64 MB cache.
  - *Common misconception:* Thinks tiling reduces the total number of arithmetic multiplications.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Cache-tiled GEMM** (splitting matrix multiply into small tiles that fit on the fast desk to reuse every loaded number), **Register blocking** (holding an output sub-tile directly in processor registers across inner-loop steps)
- **Source:** `raw-material/sources/dlsys-lectures.html` (SHA-256: `c81bee5b1a06ba10…`)
- **What proof does not establish:** Covers dense matrix-multiply tiling from CMU 10-714 Lectures 10 and 12-13; sparse workloads have irregular reuse patterns.
