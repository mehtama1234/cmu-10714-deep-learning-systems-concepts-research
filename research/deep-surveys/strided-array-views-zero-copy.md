# Strided Array Views Reindex Multi-Dimensional Buffers Without Copying Data Bytes

- **Domain:** `cmu-10714-deep-learning-systems-concepts-research`
- **Primary Source:** `raw-material/sources/dlsys-lectures.html` (SHA-256: `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`, `selected_sections_read`)
- **Supporting Prior Pass:** `analysis/why-ladder/strided-array-views-zero-copy.json`
- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`

**Why can array libraries transpose, slice, and broadcast huge matrices by editing 16 bytes of metadata instead of copying megabytes of data, and when must that deferred copy still be paid?**

## 1. Source-Pinned Problem Statement
CMU 10-414/714 (Lectures 12–13: Hardware Acceleration + GPUs and Implementation; NDArray representation) explains how array libraries represent multi-dimensional arrays as a flat 1D storage buffer paired with metadata (`shape`, `strides`, `offset`).

## 2. Mechanism & Cost Comparison
- **Flat buffer + metadata:** An element at logical index $(i_0, i_1, \dots, i_{d-1})$ maps to flat address $\text{offset} + \sum_{k=0}^{d-1} i_k \cdot \text{stride}_k$.
- **Zero-copy view operations:**
  - `transpose`: swaps `shape` and `strides` entries in $O(1)$ metadata writes (e.g., 16 bytes for two 2D integers) instead of copying $4 N^2$ bytes for an $N \times N$ `float32` matrix.
  - `slice`: adjusts `offset` and `shape` without touching data bytes.
  - `broadcast`: sets `stride = 0` along the broadcast axis so repeated reads point to the same element.

## 3. Fundamental Limit & Evidence Boundaries
- **Fundamental Limit:** `waiting_or_movement` — eliminates redundant bulk memory allocations and copies during shape/view manipulation.
- **Contiguity Boundary:** Non-contiguous strided views trade copy time at view creation for non-unit stride access later. High-throughput vectorized or BLAS routines that require contiguous row-major buffers must eventually pay a single `compact()` copy.
- **Aliasing Boundary:** Because views share the underlying 1D buffer, in-place mutation of a view modifies all aliased views.
