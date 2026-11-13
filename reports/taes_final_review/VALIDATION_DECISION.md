# Phase 3 decision record

The configuration was selected from validation only and locked in commit
6fcc4ee before any 130000–130199 test generation. The selected main method is
samplewise modulation, exact gated correlation argmax, and full-record profiled
residual plus quadratic variation ranking. H=8, K=8, alpha=6 and all gain/phase
budgets remain fixed. The validation accuracy gain over raw ranking was 5.06875
percentage points, paired seed-cluster 95% interval [2.63534, 7.50526].

The held-out mathematical confirmation has now completed. Positive-real gain:
frozen reference 82.50573%, direct/raw 82.50573%, selected direct/regularized
87.25781%. Uniform gain phase: 83.63307%, 83.63307%, 88.17422%, respectively.
Direct/raw and iterative/raw have identical final delay and sequence decisions
in the matched comparison. These observations confirm the earlier validation
decision; they are not a new score/radius/checkpoint selection.

Adopt the selected configuration as an explicit TAES confirmed preset and make
Algorithm 1 describe exact gated peak selection plus regularized candidate
ranking. Preserve the historical A2 preset and the legacy solve_joint defaults
so existing frozen-reference reproduction remains available. New CLI/documented
confirmation uses the explicit preset. Remove only the iterative-delay
complexity term from the confirmed main algorithm; preserve the old method as
a diagnostic comparator.

The known-block-structure control has lower Oracle and blind mean accuracy at
the matched finite budget (positive-real Oracle 91.86458% versus samplewise
94.15365%; direct/regularized blind 84.10417% versus 87.25781%). Keep samplewise
as main, explain its more general domain, and do not claim block constraints
are intrinsically inferior. No test-based block tuning is authorized by this
decision.

All three CNN initialization seeds and both training-phase families remain
reported. The random-phase family decision used independent uniform-phase
validation, not the held-out test. Training-seed dispersion must not be confused
with Bootstrap uncertainty over records. Final paper prose waits for the full
CNN summaries, paired intervals and independent numerical review.
