# RIS-AmBC Blind Synchronization and 2-bit Demodulation

This repository studies blind delay synchronization and two-bit phase-sequence recovery for a single RIS-modulated LFM pulse. The active method is a physics-guided candidate-search solver with an optional CNN residual delay corrector.

## Research scope

- Known complex-baseband LFM reference; unknown integer pulse delay.
- Unknown two-bit phase sequence from `{1, j, -1, -j}` and one unknown complex gain.
- Single-pulse synthetic evaluation with complex Gaussian noise and zero intra-pulse Doppler.
- No claim is made here for multipath, clutter, carrier-frequency offset, phase noise, nonideal RIS states, or measured radar data.

## Method overview

The current manuscript uses a profiled Potts persistence penalty and a four-state Viterbi fit after short-time coherence screening. Its [replay protocol and main findings](results/potts_confirmation/README.md) cover the current tables and the per-receiver figure panels.

### Frozen EXPP-I receiver


`STCI -> exact gated correlation peak -> local top-K -> LS-EXPP-I -> profiled regularized ranking -> final hard QPSK`

An optional 1-D CNN predicts a bounded residual delay offset in `[-8, 8]`. Its corrected window is passed back to the same model-based demodulator; the CNN does not predict the phase sequence.

## Current TAES manuscript and reproduction

The confirmed preset is `TAES_FINAL_PRESET`: exact gated delay argmax and the full-record profiled residual plus quadratic variation score, selected on independent validation before fresh tests. `A2_FINAL_PRESET` and the Python `solve_joint` defaults retain historical behavior for reproducibility; pass the confirmed preset explicitly. The CLI defaults to `--preset confirmed`; use `--preset historical` for prior A2 runs.

```python
from ris_blind_sync import solve_joint, TAES_FINAL_PRESET
result = solve_joint(y, x, **TAES_FINAL_PRESET)
```

The current [English manuscript](manuscript/Blind%20Synchronization%20and%20Two-Bit%20Demodulation%20of%20RIS-Assisted%20Ambient%20Backscatter%20LFM%20Signals%20via%20Physics-Guided%20Candidate%20Search/pc_drlu_draft.pdf) uses the Potts confirmation cohort, seeds 3000000–3000199, seven SNRs and two paired gain conditions. The frozen EXPP-I campaign used seeds 1001000–1001199 and six SNRs. See the [current results index](results/README.md) for published tables, paper figures, and local archive paths. The supplementary [holding-time experiment](reports/taes_revision_20261119/holding_sensitivity.py) and [candidate and CNN comparisons](reports/taes_revision_20261119/check_frozen_results.py) accompany the revised results.

To reproduce the supplementary holding-time table from its saved records, run the following command from the repository root. Omitting the final flag regenerates the 800 observations with the frozen receiver.

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python reports/taes_revision_20261119/holding_sensitivity.py --summarize-only
```

The [earlier confirmation](reports/taes_final_review/FINAL_REVIEW_REPORT.md) and the [historical Chinese manuscript](manuscript/中文论文.md) use seeds 130000–130199. The [expanded Chinese manuscript](manuscript/中文学位论文扩展稿.md) documents the earlier EXPP-I manuscript and its separate holding-time study. The quick-start evaluation below defaults to the historical positive-real cohort beginning at seed 9999.

Measured I/Q processing lives in `src/ris_blind_sync/measurements/`. The [measured-data reproduction commands](docs/MEASURED_DATA.md) cover narrowband checks, wideband blind reception, inter-record registration, and the residual-peak gain check. The original `.mmap` files remain in the measurement data directory.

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
  Blind Synchronization and Two-Bit Demodulation of RIS-Assisted Ambient Backscatter LFM Signals via Physics-Guided Candidate Search/
                                     TAES source, PDF, and figures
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

The current [TeX source](manuscript/Blind%20Synchronization%20and%20Two-Bit%20Demodulation%20of%20RIS-Assisted%20Ambient%20Backscatter%20LFM%20Signals%20via%20Physics-Guided%20Candidate%20Search/pc_drlu_draft.tex) contains the complete manuscript. The [presentation script](reports/taes_manuscript_consolidation/presentation.py) builds the main campaign figures and refreshes the marked result blocks.

## Historical reproduction and extension

The 2026-11-12 run is retained locally under `archive/results/reproduction_20261112/`, with reports under
`reports/reproduction_20261112/`. It uses all six prescribed SNRs and 200 matched
records per SNR, with test seeds 9999--10198. The JSON reports all four metrics,
conditional denominators, marginal intervals, and paired 95% Bootstrap intervals.
The pooled interval resamples independent seed clusters jointly over SNRs.
The signal archive preserves the actual test inputs and both symbol estimates.

The [November 12 extension](reports/taes_extension_20261112/EXTENSION_REPORT.txt) documents the earlier baseline and ablation studies. The earlier template, scripts, and figures can be recovered from the [pre-cleanup manuscript directory](https://github.com/Glause/ris-blind-sync-demod/tree/e7303795f2a07e80f37a390adef2edb4b38bfce7/manuscript/IEEE_TAES_regular_template_latex). Current publication figures and tables use the locked campaign linked above.
