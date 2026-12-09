# Deep Survey: Activation Checkpointing Tradeoff

- **Domain:** `cmu-10714-deep-learning-systems-concepts-research`
- **Primary Source:** `raw-material/sources/dlsys-lectures.html` (SHA-256: `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`, `selected_sections_read`)
- **Supporting Prior Pass:** `analysis/why-ladder/activation-checkpointing-tradeoff.json`

## 1. Source-Pinned Problem Statement
CMU 10-414/714 (Training large models and memory management lectures in `raw-material/sources/dlsys-lectures.html`) addresses the activation memory wall in reverse-mode automatic differentiation: standard backpropagation stores all $L$ forward layer activations in device memory, causing peak activation memory to scale as $O(L)$.

## 2. Mechanism & Memory-Compute Tradeoff
- **Standard reverse-mode AD:** Saves $L$ intermediate activation tensors during the forward pass, then consumes them in reverse order. Total compute is $1$ forward pass + $1$ backward pass.
- **Checkpointing every $\sqrt{L}$ layers:** Saves only $\sqrt{L}$ checkpoint activations during the forward pass and discards intermediate activations inside each segment of length $\sqrt{L}$. During the backward pass, each segment is recomputed forward from its checkpoint just before its backward sweep.
- **Peak memory:** $\sqrt{L}$ checkpoint tensors plus at most $\sqrt{L}$ local segment tensors, reducing peak activation memory from $O(L)$ to $O(\sqrt{L})$.
- **Compute overhead:** Each layer is evaluated forward at most twice (once in the initial forward pass, once during segment rematerialization), adding at most $1$ extra forward pass (~33% step time overhead if backward $\approx 2\times$ forward).

## 3. Fundamental Limit & Evidence Boundaries
- **Fundamental Limit:** `boundary_constraint` — fits models exceeding fixed GPU HBM capacity by trading bounded recomputation for sublinear $O(\sqrt{L})$ activation memory.
- **Reversal Condition:** If activations already fit comfortably in device memory, checkpointing adds extra forward recomputation with zero memory-capacity benefit.
- **Stochasticity Boundary:** Layers with randomness (such as dropout) must save and replay the exact RNG state during recomputation so backward gradients match the forward pass.
