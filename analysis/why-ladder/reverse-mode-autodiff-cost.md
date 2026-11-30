# Why Walking the Computation Graph Backward Beats Forward Sensitivity for Scalar Loss

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cmu10714-reverse-mode-autodiff`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/dlsys-lectures.html`
- **SHA-256:** `c81bee5b1a06ba10762a095634163f3374e198146e20d0b291961bacd295e9d2`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Reverse-mode automatic differentiation propagates sensitivities backward from one scalar output to all million inputs in a single pass instead of perturbing each input forward one by one.
2. **Why it helps:** Evaluating all sensitivities in one backward sweep cuts work from N forward passes down to roughly 2x one forward pass regardless of how many weights exist.
3. **Why that matters (`waiting_or_movement` limit):** Training networks with millions or billions of weights would be physically impossible if computing slopes scaled linearly with the number of weights.
4. **Simple picture:** Tracing how every ingredient affects the final price of one dish by working backward from the receipt in one pass, instead of cooking a million separate test meals.
5. **Disproof test:** If you have 1 input and 1,000,000 outputs, reverse mode needs 1,000,000 backward passes while forward mode finishes in 1 pass.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `knob`, `score`, `chain`, `backward`, `pass`
- **Question & purpose:** How can a training loop find the slope of a single error score with respect to a million knobs in one quick pass?
- **Plain answer:** Twisting each of a million knobs one by one to check how the final score moves takes a million separate runs. Instead, record the chain of small math steps forward, then walk that chain backward from the single final score. One backward pass gives the exact sensitivity for every knob at once.
- **Answer-changing condition:** If you have one knob and a million separate final scores, walking forward once beats walking backward a million times.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Working backward from a single delayed arrival time along a train route to see how much each upstream station delay mattered.
- **What the analogy does NOT preserve:** A train route is a single line, whereas computation graphs branch and merge, requiring sensitivities from multiple branches to be summed at shared nodes.
- **Unfamiliar transfer puzzle:** An aircraft wing optimizer adjusts 50,000 surface points to minimize one total drag number. Why does the adjoint (backward) solver beat finite-difference nudging by 10,000x?
- **Same mechanism:** When inputs vastly outnumber outputs, backward propagation computes every input sensitivity in one pass.

### Transfer Rubric

- **Strong:** Notes 50,000 inputs vs 1 scalar output and explains that one backward pass replaces 50,000 forward nudges, at the cost of storing intermediate forward states.
- **Partial:** Says backward mode is faster for many inputs without mentioning the memory cost of saving forward intermediates.
- **Misconception:** Thinks reverse-mode differentiation is an approximation like numerical finite differences.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **Reverse-mode automatic differentiation** | Propagating exact sensitivities backward from a scalar output to all inputs in one graph sweep. |
| **Computation graph tape** | The recorded sequence of forward operations needed to replay local rules in reverse. |

### Evidence Boundaries

- **Boundaries:** Covers scalar-loss reverse-mode AD from CMU 10-714; storing forward activations creates the activation-memory tradeoff.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/dlsys-lectures.html: Automatic Differentiation lecture
