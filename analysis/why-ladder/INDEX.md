# Why-Ladder & MML First-Principles Briefs

- **Total briefs:** 6
- **Review status:** `draft_awaiting_meaning_review` (6)
- **Fundamental limits:** `waiting_or_movement` (5), `boundary_constraint` (1)

> Draft briefs remain `draft_awaiting_meaning_review` (`claims_allowed: false`) until a human runs `python3 scripts/why_ladder.py review <packet.json> --decision accept`.

## Flagship (6)

| Topic | Brief | Fundamental Limit | Source | Status |
|---|---|---|---|---|
| Why Dropping and Recomputing Intermediate Layers Breaks the Memory Wall | [activation-checkpointing-tradeoff.md](activation-checkpointing-tradeoff.md) | `boundary_constraint` | `raw-material/sources/dlsys-lectures.html` | `draft_awaiting_meaning_review` |
| Why Tiling Matrix Multiply Reuses Every Loaded Number Across Cache Lines | [cache-tiled-matrix-multiplication.md](cache-tiled-matrix-multiplication.md) | `waiting_or_movement` | `raw-material/sources/dlsys-lectures.html` | `draft_awaiting_meaning_review` |
| Why Unfolding Image Patches Turns Convolution Into Peak-Speed Matrix Multiply | [im2col-convolution-to-gemm.md](im2col-convolution-to-gemm.md) | `waiting_or_movement` | `raw-material/sources/dlsys-lectures.html` | `draft_awaiting_meaning_review` |
| Why Fusing Elementwise Ops Eliminates Round-Trips to Main Memory | [operator-fusion-and-kernel-launch.md](operator-fusion-and-kernel-launch.md) | `waiting_or_movement` | `raw-material/sources/dlsys-lectures.html` | `draft_awaiting_meaning_review` |
| Why Walking the Computation Graph Backward Beats Forward Sensitivity for Scalar Loss | [reverse-mode-autodiff-cost.md](reverse-mode-autodiff-cost.md) | `waiting_or_movement` | `raw-material/sources/dlsys-lectures.html` | `draft_awaiting_meaning_review` |
| Why Changing Array Strides Transposes and Slices Data Without Copying Bytes | [strided-array-views-zero-copy.md](strided-array-views-zero-copy.md) | `waiting_or_movement` | `raw-material/sources/dlsys-lectures.html` | `draft_awaiting_meaning_review` |
