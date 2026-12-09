# Why Tiling Matrix Multiply Reuses Every Loaded Number Across Cache Lines — Clean Companion Writeup

> **Domain:** `cmu-10714-deep-learning-systems-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** How can changing the loop order of the exact same additions and multiplications make code run twenty times faster?

Doing the same math in row-by-column order drags fresh numbers from slow storage on every step and throws them away after one use. Grouping the grid into small tiles that fit on your fast desk lets you reuse each fetched number many times per trip. Fewer trips let the math units run at full speed. If you pick a tile too big to fit on the fast desk, numbers spill back to slow storage and the speedup disappears.

## 2. 5-Rung Why-Ladder
1. **What changed:** Blocked matrix multiplication splits A, B, and C into cache-sized B-by-B tiles and accumulates all B-cubed multiply-adds inside fast registers or L1 cache before moving to the next tile.
2. **Why it helps:** Each loaded element is reused B times instead of once, cutting slow main-memory traffic by a factor of B while executing the exact same arithmetic.
3. **Why that matters:** Naive triple-loop matrix multiply evicts cache lines on every inner pass and stalls waiting on DRAM bandwidth.
4. **Simple picture:** Carrying a small tray of 16 ingredients to your cutting board and finishing all combinations on that tray before walking back to the pantry.
5. **What would disprove it:** If the chosen tile size exceeds L1 or L2 cache capacity, tiles evict each other mid-block and slow-memory traffic jumps back up.

## 3. Analogy & Where It Breaks
- **Familiar example:** Washing all the dishes in one rack together before putting them away instead of walking to the cabinet after rinsing each fork.
- **Where it breaks:** CPU and GPU memory has multiple nested cache levels (registers, L1, L2, HBM), so real kernels tile across several hierarchy levels simultaneously.

## 4. Active-Recall Transfer Check
- **Scenario:** A database join scans two 10 GB tables on a server with 64 MB of fast cache.
- **Question:** *Why does a block-nested join cut disk reads drastically compared to a row-by-row nested scan, and what happens if the block size is set to 128 MB?*
- **Strong answer:** Explains that sizing blocks to fit fast cache multiplies data reuse per slow transfer by block size, and warns that a 128 MB block overflows the 64 MB cache.
- **Common misconception:** Thinks tiling reduces the total number of arithmetic multiplications.
