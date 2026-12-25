# Cache Tiling Multiplies On-Chip Reuse to Cut Slow Memory Reads by Tile Width

- **Domain:** `cmu-10714-deep-learning-systems-concepts-research`
- **Primary Source:** `raw-material/sources/dlsys-lectures.html` (SHA-256: `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`, `selected_sections_read`)
- **Supporting Prior Pass:** `analysis/why-ladder/cache-tiled-matrix-multiplication.json`
- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`

**Why does a simple triple-loop matrix multiply leave fast math units waiting on slow memory, and how does splitting matrices into cache-sized tiles cut slow-memory reads by a factor of $B_t$ without changing the math?**

## 1. Source-Pinned Problem Statement
CMU 10-414/714 (Lecture 10: Hardware Acceleration for Linear Algebra; Lectures 12–13: Hardware Acceleration + GPUs and Implementation) covers why naive triple-loop matrix multiplication $C = A B$ for $N \times N$ matrices leaves arithmetic units starved, and how cache tiling restores arithmetic intensity without changing the arithmetic operation count ($2N^3$ FLOPs).

## 2. Mechanism & Memory Movement Analysis
- **Naive triple-loop GEMM:** Streaming through $B$ column-by-column or $A$ row-by-row for each output element causes cache lines to be evicted before reuse. Slow main-memory (DRAM/HBM) element fetches scale as $\Theta(N^3)$.
- **Cache-tiled (blocked) GEMM:** Partitions $A$, $B$, and $C$ into $B_t \times B_t$ tiles sized so that three tiles fit simultaneously in fast on-chip memory (registers / L1 / shared memory).
- **Reuse factor:** Each loaded tile of $A$ and $B$ participates in $B_t^3$ multiply-adds while occupying $2 B_t^2$ elements in fast memory, increasing arithmetic intensity by a factor of $B_t$ and cutting slow-memory data movement from $\sim 2N^3$ element reads to $\sim 2N^3 / B_t$.

## 3. Fundamental Limit & Evidence Boundaries
- **Fundamental Limit:** `waiting_or_movement` — reduces data movement across the memory hierarchy by maximizing on-chip reuse per slow-memory fetch.
- **Capacity Boundary:** If $3 B_t^2$ elements exceed the target cache or register file capacity, tiles thrash (evict each other mid-block) and slow-memory data movement reverts toward the untiled regime.
- **Scope Boundary:** Applies to dense regular GEMM; sparse or irregular gather/scatter routines do not achieve uniform $B_t$-fold reuse.
