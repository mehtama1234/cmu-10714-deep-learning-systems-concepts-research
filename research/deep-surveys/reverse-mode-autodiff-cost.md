# Reversing the Graph Sweep Computes All Parameter Gradients in Two Passes Instead of N

- **Domain:** `cmu-10714-deep-learning-systems-concepts-research`
- **Primary Source:** `raw-material/sources/dlsys-lectures.html` (SHA-256: `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`, `selected_sections_read`)
- **Supporting Prior Pass:** `analysis/why-ladder/reverse-mode-autodiff-cost.json`
- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`

**Why does training a model with millions of weights require sweeping backward from the single scalar loss instead of sweeping forward from each weight?**

## 1. Source-Pinned Problem Statement
CMU 10-414/714 (Lectures 3–5: Manual Neural Networks / Backprop, Automatic Differentiation, and Automatic Differentiation Implementation) establishes why neural network training relies on reverse-mode automatic differentiation (AD) rather than forward-mode AD or finite differences.

When optimizing a neural network, the objective is a single scalar loss $L \in \mathbb{R}$ that depends on $N$ trainable parameters $\theta \in \mathbb{R}^N$ (where $N$ is routinely millions or billions). Computing $\nabla_\theta L$ requires all $N$ partial derivatives $\partial L / \partial \theta_i$.

## 2. Mechanism & Cost Comparison
- **Forward-mode AD:** Propagates directional derivatives (tangents) from inputs to outputs. One pass computes the derivative of *all* outputs with respect to *one* input direction. Obtaining all $N$ partial derivatives requires $N$ separate forward passes.
- **Reverse-mode AD:** Records the forward computation graph (the tape of elementary operations) and then propagates adjoints (sensitivities) backward from the single scalar loss $L$ to every intermediate node and parameter.
- **Asymptotic cost:** A single forward pass plus a single backward pass computes all $N$ exact gradients in $O(1)$ graph sweeps (roughly $2\times$ to $3\times$ the FLOPs of one forward pass), independent of $N$.

## 3. Fundamental Limit & Evidence Boundaries
- **Fundamental Limit:** `waiting_or_movement` — avoids repeating $N$ full graph traversals by reversing the sweep direction from the scalar output.
- **Memory Boundary:** Reverse-mode AD trades pass count for activation memory: intermediate forward activations must be retained (or recomputed) until their corresponding backward adjoint step executes.
- **Reversal Condition:** If a function maps $1$ input to $M \gg 1$ outputs, forward-mode AD wins in $1$ pass while reverse-mode AD would require $M$ backward passes.
