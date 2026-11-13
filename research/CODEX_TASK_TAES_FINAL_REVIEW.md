# Codex task — TAES final mathematical audit and confirmation

Read research/TAES_FINAL_REVIEW_PLAN.md completely before editing.

Work only on refactor/taes-paper-and-cleanup (PR #1). Do not merge the PR, modify main, or touch research/expp-i-ii-window-search / W-EXPP-II work.

## Phase 1 — source-to-paper audit (no code changes yet)

1. Verify branch HEAD and preserve the current frozen reference.
2. Map every displayed equation and Algorithm 1 step to the actual implementation:
   - src/ris_blind_sync/solver/core.py
   - src/ris_blind_sync/solver/candidate_search.py
   - src/ris_blind_sync/simulation.py
   - src/ris_blind_sync/config.py
3. Resolve the four priority issues in the review plan:
   - exact gated correlation argmax versus iterative delay EXPP;
   - candidate recall and refined score normalization;
   - samplewise m versus blockwise q;
   - complex-gain phase coverage.
4. Create reports/taes_final_review/IMPLEMENTATION_AUDIT.md with equations, exact source locations, and a clear pass/fail/open status for each item.
5. Do not change the production/default solver in this phase.

## Phase 2 — prespecified experiments

Use new validation seeds 120000–120049 and fresh held-out test seeds 130000–130199, 200 records per SNR for SNR = -4,-2,0,2,4,6 dB. Verify there is no overlap with train/validation/test records already stored in the repository.

Before test evaluation, write and commit reports/taes_final_review/EXPERIMENT_PROTOCOL.json containing all variants, hyperparameters, update budgets, seeds, tie-breaking, and metrics. Lock the protocol and code SHA.

Required:
A. Delay update: current EXPP iteration versus exact correlation argmax inside the identical gate.
B. Candidate diagnostics: local-set recall, Top-1/4/8 recall, final selection hit, per-outer iteration.
C. Candidate ranking: unnormalized correlation versus normalized profile score versus complete profiled residual/regularized score versus hard-quantized residual with gain refit.
D. Modulation structure: current 320-variable samplewise model versus 16-state blockwise model (20 samples per state) as a separately labelled known-block-structure control. Run Oracle Window first, then full blind synchronization.
E. Complex gain phase: random uniform phase with unchanged magnitude/SNR. Evaluate the model-based solver first, then CNN. If CNN is phase-sensitive, train phase-augmented controls without using test data.
F. CNN training variability: at least three independent training initializations under the same record split and fixed training budget, if feasible.

Keep the old frozen 1200-record results untouched. Report per-SNR and pooled MAE, hit rate, modulation accuracy, conditional accuracy, common-hit-set accuracy, candidate recall, runtime, and paired/cluster confidence intervals.

## Phase 3 — decide and update

Use validation only to select a configuration. Evaluate the selected configuration once on the new held-out test set. Do not cherry-pick a score, radius, K, penalty, block structure, or CNN centre using test performance.

If the exact correlation argmax makes the delay-EXPP iteration redundant without reducing final performance, simplify Algorithm 1 and remove the unnecessary delay-EXPP complexity term. If it does not, explain the finite-step advantage and retain the tested implementation.

If the blockwise model is not better, retain samplewise relaxation and explicitly describe it as a more general per-sample relaxation with quadratic variation regularization; do not call it an exact blockwise constraint.

If normalized profile scoring improves candidate selection, update the solver and rerun the final locked test only after validation selection. If no score is clearly better, retain the current heuristic and label it accurately.

## Phase 4 — related work and final manuscript

Expand Related Work with a focused, critical discussion of:
- blind parameter estimation for data-modulated LFM (Zhang et al., IEEE TAES 2024);
- time-varying metasurface phase recovery (Xu et al., IEEE TAP 2025; Guo et al., IEEE Sensors Journal 2025);
- EXPP-I/II theory (Liu et al., IEEE TSP 2024);
- relevant classical LFM synchronization and coherent detection.

Read the full papers before writing distinctions. Add verified BibTeX entries and cite them where discussed. Do not pad the bibliography.

Then update both English and Chinese manuscripts in sync. Keep W-EXPP-II, Doppler extensions, and nonideal-RIS model extensions out of this TAES paper. Measured RIS data may later be added as an experimental subsection without changing the current mathematical model.

Reconcile:
- abstract and contributions;
- physical model and the actual modulation assumptions;
- candidate search derivation;
- Algorithm 1 and Algorithm 2;
- convergence caveats and complexity;
- all tables, figures, per-SNR values and captions;
- limitations and conclusion.

Do not claim the EXPP penalty always improves finite-iteration accuracy. Do not claim global convergence of the complete alternating search. Preserve the fact that the current 1200-record test set was previously observed; the new test set is the confirmatory evidence.

## Phase 5 — final QA

Compile the official IEEE TAES template without modifying its class/style files. Check:
- all equations and algorithm references;
- bibliography metadata and citation completeness;
- no undefined references, overfull boxes, missing glyphs, or figure overflow;
- page count near 12–13 without artificial spacing changes;
- English/Chinese mathematical and numerical consistency;
- pytest and all reproduction scripts;
- PDF text extraction and figure inventory.

Commit each logical stage separately and push to the same PR branch. Leave PR #1 open, draft, and unmerged. Report unresolved issues honestly.
