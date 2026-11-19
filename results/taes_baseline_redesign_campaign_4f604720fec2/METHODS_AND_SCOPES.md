# Locked methods, resource and cohort scopes

Lock `4f604720fec2`; file SHA256 `f5e4d3cbf3d0cfa4516c10833f29c49e2da0cc8292b8518f2bc9bdaba05aac9d`. No post-test parameter changes.

| Group | Frozen configuration and role |
|---|---|
| Proposed | Original TAES_FINAL_PRESET: alpha=6, three rounds, exact gated argmax, H=8, K=8, regularized continuous candidate score, two gain passes and 60 phase updates/pass. Production code unchanged. |
| GA | {'population': 64, 'generations': 500, 'stall_generations': 100, 'initialization': 'stci'}; elite=2, tournament=3, delay mutation=0.3 over all legal delays, per-sample mutation=1/M. Exact profiled gain; optimizer seeds 0..4. No Proposed final-solution seed. |
| Full-delay AM-DP | {'starts': 1, 'iterations': 6}; exact four-state conditional DP, exact gain refits; not a joint global solver. Stable descending observation-only STCI scan order over all 2881 delays. All five optimizer seeds retained; single-start natural runs may be identical. |
| Full-delay EXPP-I | Original ls_expp_i, alpha=6, two gain passes x60 phase steps, native homotopy and quantizer. Cross-window winner uses common HARD full-record objective, unlike Proposed's internal continuous ranking. |
| Trust-constr | Fixed common first fast-screened window, not blind timing. Sparse diamond constraints, analytic gradient and exact sparse Hessian; maxiter=50/stage, gtol=1e-6, xtol=1e-10, barrier_tol=1e-8. Shared numeric PG lambda path, same initial gain/sequence and outer gain formula. Own later gain values can differ. Reference preparation billed. |
| MF | Full-record unmodulated chirp correlation peak, then direct dechirp/fourth-power phase compensation and QPSK slicing. |
| STCI-only | Original local-coherence statistic (W=6 at M=320), then the same direct slicer. |
| STCI+LS | STCI window, original two-pass/60-step LS-EXPP-I. |
| CNN | Existing positive-only and phase-augmented families, each three initializations. Correct only bounded delay residual +/-8, then reset/re-run the same phase demodulator. No retraining, no SNR gate, no family switching. |
| Oracle | True delay ONLY, same demodulator. Separate diagnostic, not a blind baseline or strict accuracy ceiling. |

Full data: 200 record seeds x6 SNRs x2 paired gain phases =2400 observations, but only200 independent signal-seed clusters. Per-phase n=1200 is an observation count, not1200 independent noise/phase-pattern draws. Low/medium/high clocks: {'low': 0.1608705292455852, 'medium': 0.4826115877367556, 'high': 1.608705292455852} seconds.

Natural AM-DP and Full-delay EXPP-I use the same first 78 precommitted seeds per SNR/phase: 936 observations. This size was chosen from validation profiling against a planning allowance of3 CPU-hours per expensive natural-scan method. Actual measured runtime is retained and may differ from the validation projection. Budget-truncated scans still run on ALL2400 observations. Coverage and incomplete status must accompany their accuracy.

Fixed-window trust-constr uses the first 3 precommitted seeds per SNR/phase: 36 observations. Its natural label includes a30-second cooperative resource cap; it is not an assertion that all120 homotopy stages converged or even completed. Inspect stage count, feasibility and status. Matched original PG controls are separately billed.

Every one-factor variant is listed in locked_config.json (21 named configurations including aliases). Identical configurations share an identical deterministic result; they are not extra independent experiments.

Five GA/AM seeds and three CNN training initializations are never treated as extra signal records. Summary estimates average runs within each record, preserve cross-SNR seed clusters, and retain own/common-hit denominators. Missing feasible output is a zero-hit/zero-accuracy failure-inclusive endpoint; MAE and objective are feasible-only with explicit denominators.

Eight pooled co-primary tests: Proposed minus GA/AM-DP, natural completion, hit and modulation accuracy, two gain phases. Holm FWER0.05; null-centred paired cluster bootstrap p-values,10000 replicates, seed1729. Per-SNR and ablation95% intervals are descriptive. Conservative99.375% family intervals are also retained. No win is declared solely because one endpoint passes.

Validation-selection limitation: the original tuning selection used seed120000 across12 conditions (one independent signal-seed cluster). Parameter choice is conditional on this finite validation design. The post-lock robustness audit is exploratory and cannot change the frozen configuration or turn an observed test set into a new holdout.

Raw per-stage and per-record data are authoritative. Runtime is single-thread pinned CPU execution with sampling overhead and host contention; memory is sampled process RSS, not isolated allocator peak. Historical training wall time is unavailable in the old logs and is not invented. These reports do not modify the manuscript or its claims.
