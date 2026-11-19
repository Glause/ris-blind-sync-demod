# Current Architecture

## 1. Scope and assumptions

The active implementation estimates the unknown integer delay, two-bit phase sequence, and one complex gain for a single RIS-modulated LFM pulse. The current synthetic model uses additive circular complex Gaussian noise and zero intra-pulse Doppler. It does not model multipath, clutter, oscillator impairments, nonideal RIS states, or measured data.

## 2. Runtime pipeline

```text
Received record y and known LFM reference x
                 |
                 v
       Sliding-window representation
                 |
                 v
       STCI coarse delay estimate
                 |
                 v
       Exact gated correlation argmax
                 |
                 v
       Local candidate set (H=8)
                 |
                 v
       Fast matched-modulation score
                 |
                 v
       Retain top-K candidates (K=8)
                 |
                 v
       Per-candidate LS-EXPP-I refinement
       - closed-form complex-gain update
       - projected modulation update
       - homotopy extreme-point penalty
                 |
                 v
       Profiled regularized candidate ranking
                 |
                 +---- optional CNN residual delay correction
                              |
                              v
                    Re-run LS-EXPP-I at corrected window
```

## 3. Mathematical roles

- `STCI`: inexpensive coarse localization after dechirping.
- `Exact delay proposal`: maximum gated correlation solves the fixed-modulation simplex subproblem globally. The iterative EXPP version remains a frozen diagnostic and legacy API default.
- `Candidate screening`: retain multiple local windows using a common-m correlation; its profile denominator is constant within a round. Refined ranking uses the exact full-record gain profile plus the same quadratic variation prior, with no candidate-specific EXPP penalty.
- `LS-EXPP-I`: estimate the complex gain in closed form and update the relaxed phase sequence by projected gradient.
- `Convex-hull constraint`: the QPSK alphabet is the set of four vertices of a diamond. The diamond is a tractable superset; `-lambda * ||m||^2` encourages large magnitudes and extreme points but does not guarantee exact discreteness.
- `CNN`: predicts only a bounded integer delay residual. It does not replace the physical demodulator.

## 4. Software boundaries

- `config.py` owns simulation parameters.
- `simulation.py` owns synthetic signal generation.
- `solver/core.py` owns numerical primitives, EXPP localization, projection, and LS-EXPP-I.
- `solver/candidate_search.py` owns the joint candidate-search algorithm and evaluation loop.
- `learning/` owns the CNN, feature extraction, training, and inference. Training and inference call the same feature-construction function.
- `evaluation/` owns statistical utilities; paired uncertainty must be computed on per-record matched differences.
- `experiments/` contains runnable evaluation workflows, not core numerical implementations.

## 5. Optimization caveats

The convex-hull relaxation enlarges the original feasible set. The negative quadratic term is a nonconvex extreme-point-promoting penalty. A homotopy schedule can improve practical optimization but is not a proof of global optimality. The complete algorithm includes local gating and discrete candidate selection, so no global convergence claim is made.

The paper configuration is exported as `TAES_FINAL_PRESET` and selected by the CLI. Historical `A2_FINAL_PRESET` and bare Python `solve_joint` defaults remain compatible. The known-block and random-gain-phase controls are isolated in the final-review reports; the main model is samplewise.
