# Why Tiling Matrix Multiply Reuses Every Loaded Number Across Cache Lines

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cmu10714-tiled-matmul`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/dlsys-lectures.html`
- **SHA-256:** `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Blocked matrix multiplication splits A, B, and C into cache-sized B-by-B tiles and accumulates all B-cubed multiply-adds inside fast registers/L1 cache before moving to the next tile.
2. **Why it helps:** Each loaded element is reused B times instead of once, cutting slow main-memory traffic by a factor of B while executing the exact same arithmetic.
3. **Why that matters (`waiting_or_movement` limit):** Naive triple-loop matrix multiply evicts cache lines on every inner pass and stalls waiting on DRAM bandwidth.
4. **Simple picture:** Carrying a small tray of 16 ingredients to your cutting board and finishing all combinations on that tray before walking back to the pantry.
5. **Disproof test:** If the chosen tile size exceeds L1/L2 cache capacity, tiles evict each other mid-block and memory traffic jumps back up.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `tile`, `reuse`, `fast`, `desk`, `trip`
- **Question & purpose:** How can changing the loop order of the exact same additions and multiplications make code run twenty times faster?
- **Plain answer:** Doing the same math in naive row-by-column order drags fresh numbers from slow storage on every step and throws them away after one use. Grouping the grid into small tiles that fit on your fast desk lets you reuse each fetched number many times per trip. Fewer trips let the math units run at full speed.
- **Answer-changing condition:** If you pick a tile too big to fit on the fast desk, numbers spill back to slow storage and the speedup disappears.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Washing all the dishes in one rack together before putting them away instead of walking to the cabinet after rinsing each fork.
- **What the analogy does NOT preserve:** CPU and GPU memory has multiple nested cache levels (registers, L1, L2, HBM), so real kernels tile across several hierarchy levels simultaneously.
- **Unfamiliar transfer puzzle:** A database join scans two 10 GB tables on a server with 64 MB of fast cache. Why does a block-nested join cut disk reads drastically compared to a row-by-row nested scan?
- **Same mechanism:** Loading cache-sized blocks reuses every fetched record across the entire opposite block before evicting it.

### Transfer Rubric

- **Strong:** Explains that block sizing to fit fast memory multiplies data reuse per slow transfer, reducing total IO by roughly the block dimension.
- **Partial:** Says blocking uses cache better without quantifying reuse per load or the overflow failure mode.
- **Misconception:** Thinks tiling reduces the total number of arithmetic multiplications.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **Cache-tiled GEMM** | Partitioning matrix multiply into cache-sized blocks to maximize arithmetic reuse per memory fetch. |
| **Register blocking** | Keeping a small output sub-tile in CPU/GPU registers across inner-loop accumulations. |

### Evidence Boundaries

- **Boundaries:** Covers dense matrix-multiply tiling from CMU 10-714; sparse workloads have irregular reuse patterns.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/dlsys-lectures.html: Hardware acceleration and tiled matrix multiplication
