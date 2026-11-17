# Isolated samplewise Exact-ML diagnostic

Read [DERIVATION_AND_MAPPING.md](DERIVATION_AND_MAPPING.md) first. The package is
alpha=0, samplewise QPSK, and never imported by the production receiver. It does
not implement window pruning, branch-and-bound, block priors, or an oracle control.

From the repository root, using the recorded Python environment:

```sh
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest research/taes_baseline_redesign/samplewise_exact_ml/tests -q
python -m research.taes_baseline_redesign.samplewise_exact_ml.check_stage_a \
  --output /tmp/YOUR_NEW_ALGEBRA_GATE --pytest-log /path/to/passed_pytest_log.txt
```

The shipped Stage A evidence is under reports/taes_exact_ml_diagnostic/stage_a/.
It includes every small input, complete-enumeration scores, selected sequences,
numerical tie information, an initial floating-assertion failure and the corrected
passing test log. Enumeration is deliberately restricted to M<=8 and is not called
by either full-size solver. A separate O(M^2) support reference validates event
updates at M160/320 on independent algebra vectors.

The finite Stage B plan is [profiling_protocol.json](profiling_protocol.json).
The recorded inputs, provenance and source lock reside under
reports/taes_exact_ml_diagnostic/stage_b/. The profile entry points are `prepare`
and `run`; they refuse to overwrite their existing directories/markers. They must
not be run against a populated delivery directory. Commit `8ef83fd` is the exact
pre-profiling entry point: in an isolated clone/worktree at that commit the Stage B
destination is absent, and `prepare` then `run` reproduce the recorded protocol.
Retain the delivered run in the original workspace. This reuses observed validation
signals and is not an untouched holdout or permission for a formal test. Descriptive
summary code was added after profiling and is separate from the inference source lock.

`summarize` reconstructs output gains/residuals, verifies repeats and full coverage,
then writes descriptive timing/memory tables. It does not choose any configuration.
Every method/record/repeat has a JSON and NPZ plus a worker log. Exact-ML stores all
window scores, gains, hard sequences, interval counts and solve times; the selected
window also has the full phase-event support trace. The alpha6 full-delay reference
stores all window objectives and incumbent trajectory. Native PG per-gradient-step
logs are not added to the unchanged production solver.

Code assumes Linux for affinity, RSS sampling and process high-water memory.
Timings include initialization/array construction/optimization, exclude interpreter
imports, input/output and disclosed independent tiny warmup. Sampled RSS is not an
isolated allocator peak. Host contention and different numerical implementations
prevent interpreting this small validation profile as a universal speed comparison.

No MATLAB, training, new formal test, checkpoint modification or manuscript update
is required or authorized. After Stage A/B, stop for author review.
