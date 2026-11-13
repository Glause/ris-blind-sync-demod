# Quick Start

## Environment

Python 3.10+ is recommended. Install the declared dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Run a demo

```bash
python main.py demo --snr 0 --seed 42
```

## Evaluate the mathematical solver

```bash
python main.py evaluate --samples 200
```

The evaluator runs 200 deterministic records at each SNR in `{-4,-2,0,2,4,6}` dB.

## Train the residual CNN

```bash
python main.py train-cnn --output checkpoints/cnn_record_split_seed0.pth --epochs 15 --seed 0 --device cpu
```

Training uses two candidate-centre views per original signal. The split is performed before view expansion so paired views cannot leak across train and validation sets.

## Evaluate the CNN-assisted method

```bash
python main.py evaluate --samples 200 --seed-start 9999 --checkpoint checkpoints/cnn_record_split_seed0.pth
```

## Tests

```bash
python -m pytest -q
```

## Reproducibility

Record the Git commit, Python/PyTorch/NumPy versions, checkpoint SHA-256, random-seed range, and solver preset with every reported result. Archived checkpoints and metrics should not be treated as automatically reproduced after a change to the training or inference pipeline.

## Confirmed versus historical receiver

The CLI uses the validation-confirmed direct/regularized preset. For the frozen historical behavior append `--preset historical` to `demo` or `evaluate`. For the new positive-gain CNN use `--checkpoint results/taes_final_review/cnn_training/positive_real_init0/checkpoint.pth`; initialization0 is the fixed representative, not a test-selected winner. Phase-augmented controls and all three initialization results are documented in the final review. Use a fresh `--output` path and never rerun an experiment over an archived result.
