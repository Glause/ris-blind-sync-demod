# Quick Start

## Environment

Python 3.10+ is recommended. Install the pinned dependencies with:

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
python main.py train-cnn --output checkpoints/cnn_delay_corrector.pth --epochs 15
```

Training uses two candidate-centre views per original signal. The split is performed before view expansion so paired views cannot leak across train and validation sets.

## Evaluate the CNN-assisted method

```bash
python main.py evaluate --samples 200 --checkpoint checkpoints/cnn_delay_corrector.pth
```

## Tests

```bash
python -m pytest -q
```

## Reproducibility

Record the Git commit, Python/PyTorch/NumPy versions, checkpoint SHA-256, random-seed range, and solver preset with every reported result. Archived checkpoints and metrics should not be treated as automatically reproduced after a change to the training or inference pipeline.
