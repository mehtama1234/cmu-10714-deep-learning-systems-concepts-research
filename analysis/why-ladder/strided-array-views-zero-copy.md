# Why Changing Array Strides Transposes and Slices Data Without Copying Bytes

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cmu10714-strided-views`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/dlsys-lectures.html`
- **SHA-256:** `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** N-dimensional arrays store a flat 1D memory buffer alongside a tiny shape, offset, and stride tuple that maps logical indices to flat addresses.
2. **Why it helps:** Operations like transpose, slice, and broadcast only rewrite a few stride integers in O(1) time instead of allocating and copying gigabytes of numbers.
3. **Why that matters (`waiting_or_movement` limit):** Unnecessary memory copies saturate memory bandwidth and double peak RAM usage inside deep learning frameworks.
4. **Simple picture:** Reading a printed calendar down the columns instead of across the rows by jumping 7 days at a time, without reprinting the entire wall calendar.
5. **Disproof test:** If a downstream hardware kernel requires contiguous rows in memory, a non-contiguous strided view must eventually be compacted into a contiguous copy.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `row`, `jump`, `flat`, `copy`, `rule`
- **Question & purpose:** How can you flip a giant table sideways or grab a sub-window in nanoseconds without copying a single number?
- **Plain answer:** Computers store every table as one flat strip of numbers. A tiny rule records how many steps to jump to reach the next row or next column. Swapping those two jump sizes flips the whole table sideways instantly with zero copy work.
- **Answer-changing condition:** If a fast math kernel demands numbers sit side by side in order, you eventually have to make one clean contiguous copy.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Switching from reading a seating chart row-by-row to aisle-by-aisle without moving a single chair in the room.
- **What the analogy does NOT preserve:** Physical chairs stay where they are regardless of cache lines, whereas jumping by large strides in RAM can trigger slow cache misses during later math.
- **Unfamiliar transfer puzzle:** An image pipeline crops and flips 4K video frames before running a filter. Why does updating offset and stride metadata run 10,000x faster than copying pixel buffers?
- **Same mechanism:** Index arithmetic changes the view of the same underlying flat buffer in constant time.

### Transfer Rubric

- **Strong:** Explains flat buffer + offset/stride metadata gives O(1) zero-copy views, while noting cache locality or compaction when a contiguous buffer is later needed.
- **Partial:** Says it avoids copying pixels without explaining how flat indexing + strides work.
- **Misconception:** Thinks a transposed view is always completely free even during subsequent memory-strided reads.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **Strided NDArray view** | A logical shape, offset, and step-size rule pointing into a shared flat 1D memory buffer. |
| **Contiguous compaction** | Copying a strided view into sequential memory order so vector hardware loads stay aligned. |

### Evidence Boundaries

- **Boundaries:** Covers NDArray memory layout from CMU 10-714; mutating a shared view mutates the underlying buffer.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/dlsys-lectures.html: Implementation of NDArray and strided views
