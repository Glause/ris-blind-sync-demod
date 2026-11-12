"""Paired uncertainty estimates for matched per-record evaluations."""
import numpy as np

def paired_bootstrap_difference(reference, candidate, n_boot=10000, seed=1729):
    a, b = np.asarray(reference, float), np.asarray(candidate, float)
    if a.ndim != 1 or a.shape != b.shape or not len(a):
        raise ValueError("Inputs must be non-empty paired one-dimensional arrays.")
    delta = b-a
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    means = delta[indices].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_difference": float(delta.mean()), "ci95": [float(lo), float(hi)],
            "n": int(len(delta)), "n_boot": int(n_boot)}
