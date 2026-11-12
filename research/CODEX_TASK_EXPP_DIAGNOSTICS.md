# Codex task: EXPP-I fidelity audit and EXPP-II window-matrix experiments

Read the entire research directory before editing code.

## Step 1 — Acquire and read source papers
Download the two exact PDFs from research/references/EXPP_REFERENCES.md into research/references/. Verify with file, pdfinfo, pdftotext, and SHA-256. Read exact Part-I Algorithm 1, homotopy discussion, and Part-II PPM/SAM definitions and error-bound theorems. Create research/expp_source_audit.md with page, equation, theorem, and algorithm references. Do not rely on memory.

## Step 2 — Freeze and audit current implementation
Record current commit SHA and default configuration. Do not change default V3. Audit modulation penalty normalization and homotopy start; delay-simplex objective sign, curvature, initialization, gate, projection and step size; per-stage iteration count; PPM/SAM penalty gradient and Lipschitz bound; W projection, TV, order, and hardening semantics. Create a source-to-code mapping table.

## Step 3 — Implement isolated variants
A. Modulation EXPP-I: no penalty, zero-start continuation, current negative-start continuation, fixed penalties below/above threshold; one-step, fixed-inner-step, and tolerance-based stage solves.
B. Delay EXPP-I: current positive-start, theoretically convexifying negative-start, no gamma, fixed gamma.
C. EXPP-II W: exact PPM penalty on column-simplex relaxation; PPM plus row-support TV; PPM plus row-support TV and order penalty; hard contiguous ordered extraction followed by same LS-EXPP-I; historical MATLAB prototype as clearly labelled control.
For W, finite-difference test analytical gradients and test projection, PPM penalty at valid PPM matrices, support-run count and order violation.

## Step 4 — Run staged experiments
Follow EXPP_DIAGNOSTIC_EXPERIMENT_PLAN.md:
1. small synthetic sanity checks and gradient checks;
2. oracle-window modulation-only comparison;
3. validation parameter selection;
4. full blind synchronization;
5. W diagnostics and comparison with 1-D contiguous-window simplex.
Use matched records and seeds. Keep frozen 1200-record evaluation untouched. Store new outputs under results/expp_diagnostics_20261113/.

## Step 5 — Report
Per SNR report delay MAE/hit rate, modulation accuracy after four-way global phase alignment, conditional/common-hit accuracy, unpenalized and penalized objectives, norm ratio, QPSK distance, PPM penalty, collision rate, support runs, order violations, runtime, P50/P95, peak memory, and gradient evaluations. For pooled results use paired seed-cluster bootstrap. Include per-record JSONL and representative traces.

## Step 6 — Constraints
Do not overwrite old result JSON, checkpoints, or PDFs. Do not change production defaults. Do not select parameters on the final test set. Do not claim W-PPM equals a contiguous pulse window. Do not claim exact-penalty theory proves finite-step algorithmic convergence. Do not update paper claims until the user reviews the report.

Commit in small logical units and push to research/expp-i-ii-window-search. Keep PR #1 open and unmerged.
