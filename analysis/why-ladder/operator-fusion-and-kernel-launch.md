# Why Fusing Elementwise Ops Eliminates Round-Trips to Main Memory

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cmu10714-operator-fusion`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/dlsys-lectures.html`
- **SHA-256:** `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** ML compilers fuse chains of elementwise operations (bias add, activation, dropout, residual add) into a single GPU kernel instead of launching one kernel per operation.
2. **Why it helps:** Intermediate values stay in on-chip registers between consecutive operations, cutting global memory reads/writes from 2K down to 2 and removing repeated kernel launch overhead.
3. **Why that matters (`waiting_or_movement` limit):** Elementwise ops do almost no math per byte, so running them as separate kernels spends almost 100% of wall-clock time shuffling data in and out of HBM.
4. **Simple picture:** Washing, peeling, and slicing a potato in one stop at the sink instead of putting it back in the fridge and fetching it again after every single step.
5. **Disproof test:** If fusing too many complex ops overflows per-thread register limits, the compiler spills registers back to slow local memory and loses the speedup.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `step`, `shelf`, `hand`, `trip`, `combine`
- **Question & purpose:** Why can combining three tiny math steps into one function cut runtime by more than half?
- **Plain answer:** Running three tiny steps separately forces the chip to pull every number off the main shelf, change it once, and put it back on the shelf three separate times. Combining those steps keeps each number right in hand until all three changes are done. That cuts shelf trips by three times.
- **Answer-changing condition:** If you combine too many heavy steps at once and run out of hand space, values spill back to the slow shelf.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Stamping, sealing, and sorting an envelope in one pass at your desk instead of filing it away between each step.
- **What the analogy does NOT preserve:** Fused GPU kernels also eliminate per-kernel software launch latency on the host CPU, which matters heavily for small batch sizes.
- **Unfamiliar transfer puzzle:** A log-processing script pipes a 50 GB file through three separate disk-writing stages (filter, lowercase, strip punctuation) and takes 90 seconds. Rewriting it as one streaming loop takes 28 seconds. Why?
- **Same mechanism:** Fusing elementwise stages keeps each record in fast memory and eliminates intermediate round-trips to slow storage.

### Transfer Rubric

- **Strong:** Explains that separate stages multiply slow storage reads/writes for low-compute transforms, while fusing them reduces IO to a single read and single write.
- **Partial:** Says one loop is cleaner without connecting runtime to eliminated intermediate IO trips.
- **Misconception:** Thinks fusing reduces the number of character transformations performed.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **Operator fusion** | Compiling consecutive low-compute operations into one kernel so intermediate values stay in registers. |
| **Kernel launch overhead** | Fixed CPU-to-GPU dispatch delay paid every time a separate GPU kernel starts. |

### Evidence Boundaries

- **Boundaries:** Covers elementwise fusion from CMU 10-714; register pressure caps maximum fusion depth.
- **Verification script:** `none`
- **Source spans:**
  - raw-material/sources/dlsys-lectures.html: GPU acceleration and ML compilation
