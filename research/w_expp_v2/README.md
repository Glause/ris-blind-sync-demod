# Structured W-EXPP-II v2

This is the final structured-hull redesign study. It is isolated from the default
V3 receiver, prior results/checkpoints, and manuscript. All result writers refuse
existing output files/directories. No PPM+TV+ORDER model is optimized here.

- [Full mathematical report](THEORY.md): exact pullback, sharp error bounds,
  PPM-distance applicability proof, closed-form optimum, curvature and complexity.
- [Protocol](protocol.json) and [pre-test addendum](PRETEST_ADDENDUM.md).
- [Final experimental report](../../results/w_expp_v2/REPORT.md).
- [Pre-test lock](../../results/w_expp_v2/validation_lock.json), committed in
  `513863d` before fresh test inputs existed.
- `model.py`: O(L) variables, box-sum Gram products, common PG, no dense W/G/Y.
- `receiver.py`: common STCI, initialization, gain/phase primitive and budgeted
  candidate search; `run.py`: strict staged execution.
- `statistics.py`: paired seed-cluster bootstrap, explicit own/common hit sets.
- `benchmark.py`, `analyze.py`, `verify.py`, `plots.py`, `report.py`: complete
  resource measurement, frozen contrasts, saved-output replay and reporting.

The requested four method views are Direct Search K1, 1D-EXPP-I K1 (matched PG),
Structured W-EXPP-II K1, and Structured W+Search K8. The K8 method MUST also be
compared with Direct+Search K8 and 1D+Search K8 to isolate penalty from budget.
All six form the primary table. This study compares the exact one-dimensional
penalty with the structured penalty using a common PG implementation; it does
not claim bitwise reproduction of the production accelerated/gated 1D routine.

Every blind receiver uses three AM rounds, reset raw-sign phase initialization,
the production two-gain-pass/60-step LS-EXPP-I primitive, and the same candidate
ranking and tie rule. Direct's closed-form solve is not padded with useless
gradient steps. Final W+Search u is the last *pre-search* distribution; the
post-search physical k can differ. The raw data and figures preserve that distinction.

Reproduction from repository root (the original run uses the stated conda env):

```sh
conda activate radardiffusion
export PYTHONPATH="$PWD:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/w_expp_v2_mpl
# For a new run only: choose an empty subdirectory; never replace the archived run.
export W_EXPP_V2_OUTPUT="$PWD/results/w_expp_v2/independent_replay"
python -m research.w_expp_v2.sanity
python -m pytest -q tests research/w_expp_v2
python -u -m research.w_expp_v2.run oracle_validation
python -u -m research.w_expp_v2.run window_validation
python -u -m research.w_expp_v2.run blind_validation
python -m research.w_expp_v2.run lock
# COMMIT the new validation lock before any commands below.
python -u -m research.w_expp_v2.run oracle_test
python -u -m research.w_expp_v2.run window_test
python -u -m research.w_expp_v2.run blind_test
# Complete all throughput jobs before this serial pilot, with no competing experiments.
python -u -m research.w_expp_v2.benchmark
python -m research.w_expp_v2.analyze
python -m research.w_expp_v2.plots
python -u -m research.w_expp_v2.verify
python -m research.w_expp_v2.report
python -m research.w_expp_v2.finalize
```

Validation seeds 70000–70029 and fresh test seeds 100000–100199 are fixed;
all six SNRs are retained. Final inputs are generated only after a lock exists.
The original run's setup-only failed assertions and corrections are recorded
in `GATE_NOTES.md` and `results/w_expp_v2/setup_attempt0.json`.
The final figure checker uses the installed Poppler `pdftotext` command for PDF
text bounds and Ghostscript when available for EPS parsing; it needs no PyMuPDF.

Archives: each method's JSONL contains every record; `trajectories.jsonl.gz`
contains every stage (six per AM round); `*.iterates.npz` contains every final
u and complex modulation. W is losslessly recoverable as W[i,j]=u[i-j] on
valid indices. There is no need to store or optimize N*M redundant entries.
