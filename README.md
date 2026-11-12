# RIS-AmBC Blind Synchronization and 2-bit Demodulation

This repository studies blind delay synchronization and two-bit phase-sequence recovery for a single RIS-modulated LFM pulse. The active method is a physics-guided candidate-search solver with an optional CNN residual delay corrector.

## Research scope

- Known complex-baseband LFM reference; unknown integer pulse delay.
- Unknown two-bit phase sequence from `{1, j, -1, -j}` and one unknown complex gain.
- Single-pulse synthetic evaluation with complex Gaussian noise and zero intra-pulse Doppler.
- No claim is made here for multipath, clutter, carrier-frequency offset, phase noise, nonideal RIS states, or measured radar data.

## Method overview

`STCI coarse localization -> 1-D EXPP delay distribution -> local top-K screening -> LS-EXPP-I gain/modulation refinement -> hard QPSK quantization`

An optional 1-D CNN predicts a bounded residual delay offset in `[-8, 8]`. Its corrected window is passed back to the same model-based demodulator; the CNN does not predict the phase sequence.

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
