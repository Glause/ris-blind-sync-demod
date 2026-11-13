# RIS-AmBC Blind Synchronization and 2-bit Demodulation

This repository studies blind delay synchronization and two-bit phase-sequence recovery for a single RIS-modulated LFM pulse. The active method is a physics-guided candidate-search solver with an optional CNN residual delay corrector.

## Research scope

- Known complex-baseband LFM reference; unknown integer pulse delay.
- Unknown two-bit phase sequence from `{1, j, -1, -j}` and one unknown complex gain.
- Single-pulse synthetic evaluation with complex Gaussian noise and zero intra-pulse Doppler.
- No claim is made here for multipath, clutter, carrier-frequency offset, phase noise, nonideal RIS states, or measured radar data.

## Method overview

`STCI -> exact gated correlation peak -> local top-K -> LS-EXPP-I -> profiled regularized ranking -> final hard QPSK`

An optional 1-D CNN predicts a bounded residual delay offset in `[-8, 8]`. Its corrected window is passed back to the same model-based demodulator; the CNN does not predict the phase sequence.

## Final TAES confirmation

The confirmed preset is `TAES_FINAL_PRESET`: exact gated delay argmax and the full-record profiled residual plus quadratic variation score, selected on independent validation before fresh tests. `A2_FINAL_PRESET` and the Python `solve_joint` defaults retain historical behavior for reproducibility; pass the confirmed preset explicitly. The CLI defaults to `--preset confirmed`; use `--preset historical` for prior A2 runs.

```python
from ris_blind_sync import solve_joint, TAES_FINAL_PRESET
result = solve_joint(y, x, **TAES_FINAL_PRESET)
```

[Final review audit](reports/taes_final_review/IMPLEMENTATION_AUDIT.md), [protocol](reports/taes_final_review/EXPERIMENT_PROTOCOL.json), and [validation decision](reports/taes_final_review/VALIDATION_DECISION.md) document the staged review. New records and all fixed contrasts are in `results/taes_final_review/`. The three initialization checkpoints per training family use one fixed original-record split; their training procedure is `reports/taes_final_review/cnn_study.py`. The older general training entry point is retained as a historical interface.

The English draft and Chinese counterpart now distinguish previously observed test seeds 9999–10198 from new confirmation seeds 130000–130199. Arbitrary constant gain phase is a separate paired synthetic condition; it is not a multipath, clutter or measured-data validation. A phase-augmented CNN is required for the tested random-phase setting.

## Repository layout

```text
src/ris_blind_sync/
  config.py                 Simulation configuration
  simulation.py             Synthetic single-pulse signal model
  solver/
    core.py                 Numerical primitives and modulation optimizer
    candidate_search.py     Coarse-to-fine joint solver
  learning/
    cnn.py                  CNN architecture
    features.py             Shared train/inference IQ feature construction
    inference.py            Checkpoint loading and residual correction
    train.py                Record-level split and CNN training
  evaluation/               Statistical utilities
  experiments/              Reproducible evaluation entry point
manuscript/
  IEEE_TAES_regular_template_latex/   TAES manuscript and figure source
  中文论文.md                          Chinese manuscript draft
tests/                      Lightweight primitive tests
ref/                         Related papers used for derivation
baselines/                    Historical MATLAB comparison sources
```

## Quick start

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run one mathematical demo:

```bash
python main.py demo --snr 0 --seed 42
```

Evaluate the mathematical solver on 200 records per SNR:

```bash
python main.py evaluate --samples 200
```

Train the residual CNN:

```bash
python main.py train-cnn --output checkpoints/cnn_delay_corrector.pth --epochs 15
```

Training defaults to deterministic CPU execution. The reproduced run uses the
original 2400-record dataset, a record-level 85/15 split, seed 0, and 15 epochs.
Its checkpoint is `checkpoints/cnn_record_split_seed0.pth`; complete features,
split identities, epoch logs, and validation predictions are retained beside it.
Use `--device cpu` explicitly when reproducing the run. The audited GPU attempt
failed before its first optimizer step because the adaptive max-pooling backward
operator has no deterministic CUDA implementation in the recorded PyTorch version.

Evaluate both methods:

```bash
python main.py evaluate --samples 200 --checkpoint checkpoints/cnn_delay_corrector.pth
```

Run primitive tests:

```bash
python -m pytest -q
```

## Important methodological notes

1. The convex diamond is a continuous superset of the four-point alphabet, not an equivalent discrete constraint. The negative quadratic norm penalty promotes extreme points; final hard quantization is still required.
2. The current penalized modulation objective becomes nonconvex as the homotopy penalty increases. The full alternating candidate-search algorithm has no global convergence guarantee.
3. CNN training views from the same original record are kept in the same train/validation partition. The inference correction centre is the final mathematical estimate.
4. The archived numerical results are historical results. Re-run training and evaluation after any algorithm or data-pipeline change before updating manuscript claims.

## Manuscript

The English manuscript uses the IEEE TAES class and is split into section files under `manuscript/IEEE_TAES_regular_template_latex/sections/`. The Chinese counterpart is `manuscript/中文论文.md`. Figure source is `manuscript/IEEE_TAES_regular_template_latex/make_figures.py`.

## Reproduced results

The 2026-11-12 run is retained under `results/reproduction_20261112/` and
`reports/reproduction_20261112/`. It uses all six prescribed SNRs and 200 matched
records per SNR, with test seeds 9999--10198. The JSON reports all four metrics,
conditional denominators, marginal intervals, and paired 95% Bootstrap intervals.
The pooled interval resamples independent seed clusters jointly over SNRs.
The signal archive preserves the actual test inputs and both symbol estimates.

Run `make_figures.py` and `update_results.py` in the manuscript directory from
the repository root to regenerate vector figures and synchronize manuscript
numbers. `update_results.py --check` detects stale generated results. The final
PDF is `manuscript/IEEE_TAES_regular_template_latex/pc_drlu_draft.pdf`.
Exact commands, dependency versions, validation records, and remaining limitations
are recorded in the reproduction report. Author affiliations and submission
metadata still require completion before submission.

## Expanded TAES experiments

The expanded manuscript starts from `6783c58`. Its six baselines, mathematical
ablations, centre-supervision controls, three fixed-record traces and serial
latency measurements are retained in `results/taes_extension_20261112/`.
The parameter grids and selection rules were frozen before the extension in
`docs/TAES_EXTENSION_PROTOCOL.json`. None of the test outcomes replaces the
original receiver preset or checkpoint.

`reports/taes_extension_20261112/EXTENSION_REPORT.txt` summarizes the findings
and limitations; `commands.txt` gives all reproduction commands. The current
`validation_report.json` checks 27600 symbol estimates, common training partitions,
paired seed-cluster intervals, unchanged default predictions and paper integrity.
Reports under `reproduction_20261112/` describe the earlier six-page snapshot;
the current expanded PDF and validation report supersede that layout snapshot.

Run the new experiment modules with `PYTHONPATH=src`, then generate the comparison
plots with `make_extension_figures.py` in the manuscript directory. The existing
`update_results.py` entry point now synchronizes both expanded manuscripts and
supports `--check`. Complete equations and the fixed reference remain explicit;
the newly measured penalty ablations include results that outperform the frozen
reference and are reported without choosing a new test-set-tuned default.
