"""Paired record/seed-cluster bootstrap estimates for matched evaluations."""
import numpy as np


def paired_bootstrap_difference(reference, candidate, n_boot=10000, seed=1729):
    a, b = np.asarray(reference, float), np.asarray(candidate, float)
    if a.ndim != 1 or a.shape != b.shape or not len(a):
        raise ValueError("Inputs must be non-empty paired one-dimensional arrays.")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or n_boot < 1:
        raise ValueError("Inputs must be finite and n_boot must be positive.")
    delta = b - a
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    means = delta[indices].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_difference": float(delta.mean()), "ci95": [float(lo), float(hi)],
            "n": int(len(delta)), "n_boot": int(n_boot), "seed": seed}


METRICS = ("delay_mae", "hit_rate_percent", "modulation_accuracy_percent",
           "conditional_accuracy_percent")


def _estimates(sums):
    n, error, hits, acc, hit_acc = np.moveaxis(sums, -1, 0)
    conditional = np.divide(hit_acc, hits, out=np.full_like(hits, np.nan), where=hits > 0)
    return np.stack((error / n, 100 * hits / n, acc / n, conditional), axis=-1)


def _interval(values):
    defined = values[np.isfinite(values)]
    return {"ci95": np.percentile(defined, [2.5, 97.5]).tolist() if len(defined) else None,
            "defined_replicates": int(len(defined))}


def summarize_records(records, n_boot=10000, seed=1729):
    """Resample common seeds jointly across methods and SNRs.

    Conditional accuracy is a ratio over each method's own exact-delay records;
    paired replicates recompute both denominators instead of dropping unmatched hits.
    """
    if not records or n_boot < 1:
        raise ValueError("Non-empty records and positive n_boot are required.")
    seeds = sorted({row["seed"] for row in records})
    positions = {value: index for index, value in enumerate(seeds)}
    indices = np.random.default_rng(seed).integers(0, len(seeds), size=(n_boot, len(seeds)))
    methods = ("math", "cnn") if "k_cnn" in records[0] else ("math",)
    result = {"n_records": len(records), "n_independent_seeds": len(seeds),
              "bootstrap": {"n_boot": n_boot, "seed": seed, "confidence": .95,
                            "method": "percentile; paired seed-cluster resampling",
                            "difference_direction": "CNN minus mathematical",
                            "conditional_population": "each method's own exact-delay subset"}}
    replicates, estimates = {}, {}
    for method in methods:
        units = np.zeros((len(seeds), 5))
        errors = []
        for row in records:
            error = abs(row[f"k_{method}"] - row["k_true"])
            hit, accuracy = int(error == 0), row[f"acc_{method}"]
            errors.append(error)
            units[positions[row["seed"]]] += [1, error, hit, accuracy, hit * accuracy]
        point = _estimates(units.sum(axis=0))
        boot = _estimates(units[indices].sum(axis=1))
        estimates[method], replicates[method] = point, boot
        result[method] = {name: float(value) if np.isfinite(value) else None
                          for name, value in zip(METRICS, point)}
        result[method]["n_exact_delay"] = int(units[:, 2].sum())
        result[method]["marginal_bootstrap"] = {name: _interval(boot[:, i]) for i, name in enumerate(METRICS)}
        result[method]["delay_error_median"] = float(np.median(errors))
        result[method]["delay_error_max"] = int(max(errors))
    if "cnn" in methods:
        difference = estimates["cnn"] - estimates["math"]
        boot_difference = replicates["cnn"] - replicates["math"]
        result["paired_difference"] = {
            name: {"mean_difference": float(difference[i]) if np.isfinite(difference[i]) else None,
                   **_interval(boot_difference[:, i])}
            for i, name in enumerate(METRICS)}
        common = [row for row in records if row["k_math"] == row["k_cnn"] == row["k_true"]]
        result["common_exact_delay"] = {"n": len(common),
            "math_accuracy_percent": float(np.mean([r["acc_math"] for r in common])) if common else None,
            "cnn_accuracy_percent": float(np.mean([r["acc_cnn"] for r in common])) if common else None}
    return result
