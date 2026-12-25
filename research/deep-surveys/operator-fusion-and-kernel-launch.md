# Fusing Elementwise Chains Eliminates Off-Chip Memory Round-Trips Until Registers Spill

- **Domain:** CMU 10-714: Deep Learning Systems
- **Primary Source:** `raw-material/sources/dlsys-lectures.html` (SHA-256: `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`, `selected_sections_read`)
- **Supporting Prior Pass:** `analysis/why-ladder/operator-fusion-and-kernel-launch.json`
- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`

**Why do chains of simple elementwise operations spend almost all their time moving bytes rather than doing math, and why does fusing too many operations at once suddenly reverse the speedup?**

## 1. Source-Pinned Problem Statement
CMU 10-414/714 (Lectures 12–13, *Hardware Acceleration + GPUs* and *Hardware Acceleration Implementation*, in `raw-material/sources/dlsys-lectures.html`) examines why chains of elementwise operations (bias add, activation, residual add) are memory-bandwidth bound rather than compute bound when executed as separate GPU device routines.

## 2. Mechanism & Memory-Register Tradeoff
- **Unfused execution:** Running $k$ elementwise operations as separate device routines forces $k$ full reads and $k$ full writes to off-chip global memory ($2k$ main-memory transfers per element) plus $k$ host-to-GPU launch overheads.
- **Operator fusion:** Compiling the $k$-operation chain into a single device routine keeps intermediate values in on-chip per-thread registers, reducing global memory data movement from $2k$ transfers down to $2$ (one initial read, one final write) and paying only $1$ launch overhead.
- **Register-pressure boundary:** Each thread has a finite register budget. Fusing too many complex or wide-state operations exceeds per-thread register capacity, causing register spilling to slow local memory (backed by L1/L2/main memory) and reducing active warp occupancy.

## 3. Fundamental Limit & Evidence Boundaries
- **Fundamental Limit:** `waiting_or_movement` — eliminates redundant off-chip main-memory round-trips and CPU dispatch waits by keeping intermediate values in on-chip registers.
- **Reversal Condition:** Beyond the hardware register-capacity threshold, aggressive fusion triggers register spilling and occupancy collapse, erasing or reversing the speedup.
- **Scope Boundary:** Covers elementwise and epilogue fusion; fusing arbitrary reduction or cross-thread data-dependent operators requires shared-memory synchronization and tighter tiling constraints.
