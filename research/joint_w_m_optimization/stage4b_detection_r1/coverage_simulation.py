"""Stage 4B-R1-Fix: independent, reproducible coverage simulation for paired CIs.

Compares three paired-difference confidence intervals across many scenarios:

* **Newcombe Method 10** (continuity-corrected phi, the recommended fix);
* **Newcombe Method 8** (uncorrected phi, the previous implementation);
* **Wald** paired interval (the Stage 4B original).

Each scenario specifies the *true* paired four-cell probabilities (p11, p10, p01, p00),
the true proportion difference delta = p10 - p01, a fixed random seed, the sample size n
and the number of Monte Carlo replicates.  Coverage is the fraction of replicates whose
CI contains the true delta.  We report per-scenario coverage (NOT just an average), mean
width and the zero-width-interval fraction, with attention to boundary / small-discordant
cases where the methods differ most.

Reproducible: ``python -m research.joint_w_m_optimization.stage4b_detection_r1.coverage_simulation``
writes ``results/coverage_simulation.json``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .paired_stats import (
    newcombe_paired_score_ci, wald_paired_ci,
)

__all__ = ["SCENARIOS", "N_VALUES", "N_SIM", "run_simulation", "main"]

OUT = Path(__file__).resolve().parent / "results"
N_VALUES = (60, 360, 1500)
N_SIM = 20000
BASE_SEED = 20261123

# (name, (p11, p10, p01, p00), description)
SCENARIOS = [
    ("moderate_pos_corr", (0.66, 0.04, 0.02, 0.28), "positive association, delta=+0.02"),
    ("strong_pos_corr", (0.60, 0.12, 0.02, 0.26), "strong positive association, delta=+0.10"),
    ("negative_corr", (0.20, 0.30, 0.30, 0.20), "negative association, delta=0"),
    ("near_zero_corr", (0.25, 0.25, 0.25, 0.25), "independent detectors, delta=0"),
    ("low_discordant", (0.95, 0.02, 0.01, 0.02), "low discordant probability (0.03), delta=+0.01"),
    ("high_concordant", (0.90, 0.01, 0.01, 0.08), "high concordant probability (0.98), delta=0"),
    ("margins_near_0", (0.01, 0.02, 0.01, 0.96), "both marginals near 0 (0.03/0.02), delta=+0.01"),
    ("margins_near_1", (0.96, 0.02, 0.01, 0.01), "both marginals near 1 (0.98/0.97), delta=+0.01"),
    ("near_saturation", (0.99, 0.005, 0.004, 0.001), "both detectors near saturation, delta=+0.001"),
    ("identical", (0.70, 0.0, 0.0, 0.30), "identical detection results, delta=0, phi=1"),
]


def _true_phi(probs):
    p11, p10, p01, p00 = probs
    num = p11 * p00 - p10 * p01
    den = math.sqrt((p11 + p10) * (p01 + p00) * (p11 + p01) * (p10 + p00))
    return num / den if den > 0 else 0.0


def _covers(ci, delta):
    return ci["lo"] <= delta <= ci["hi"]


def run_simulation(n_sim: int = N_SIM, n_values=N_VALUES, verbose: bool = True) -> dict:
    results = []
    for si, (name, probs, desc) in enumerate(SCENARIOS):
        probs = np.asarray(probs, dtype=float)
        assert abs(probs.sum() - 1.0) < 1e-12 and np.all(probs >= 0)
        delta = float(probs[1] - probs[2])
        phi = _true_phi(probs)
        for n in n_values:
            seed = BASE_SEED + si * 1000 + n
            rng = np.random.default_rng(seed)
            counts = rng.multinomial(n, probs, size=n_sim)   # (n_sim, 4)
            cov = {"m10": 0, "m8": 0, "wald": 0}
            width = {"m10": 0.0, "m8": 0.0, "wald": 0.0}
            zwi = {"m10": 0, "m8": 0, "wald": 0}
            for e, f, g, h in counts:
                e, f, g, h = int(e), int(f), int(g), int(h)
                m10 = newcombe_paired_score_ci(e, f, g, h, continuity_correction=True)
                m8 = newcombe_paired_score_ci(e, f, g, h, continuity_correction=False)
                wd = wald_paired_ci(f, g, n)
                for key, ci in (("m10", m10), ("m8", m8), ("wald", wd)):
                    cov[key] += _covers(ci, delta)
                    width[key] += ci["hi"] - ci["lo"]
                    zwi[key] += (ci["hi"] - ci["lo"]) <= 1e-12
            row = {
                "scenario": name, "description": desc,
                "true_probs": {"p11": probs[0], "p10": probs[1], "p01": probs[2], "p00": probs[3]},
                "true_delta": delta, "true_phi": phi,
                "n": n, "n_sim": n_sim, "seed": seed,
                "coverage": {k: cov[k] / n_sim for k in cov},
                "mean_width": {k: width[k] / n_sim for k in width},
                "zero_width_fraction": {k: zwi[k] / n_sim for k in zwi},
            }
            results.append(row)
            if verbose:
                c = row["coverage"]
                print(f"  {name:20s} n={n:5d} delta={delta:+.3f} phi={phi:+.3f} | "
                      f"M10={c['m10']:.4f} M8={c['m8']:.4f} Wald={c['wald']:.4f} | "
                      f"ZWI M10={row['zero_width_fraction']['m10']:.3f} "
                      f"M8={row['zero_width_fraction']['m8']:.3f} "
                      f"Wald={row['zero_width_fraction']['wald']:.3f}", flush=True)
    # aggregate summary (per method, across scenarios) -- reported alongside per-scenario
    summary = {}
    for key in ("m10", "m8", "wald"):
        covs = [r["coverage"][key] for r in results]
        summary[key] = {"mean_coverage": float(np.mean(covs)),
                        "min_coverage": float(np.min(covs)),
                        "max_coverage": float(np.max(covs)),
                        "n_scenarios_below_0.93": sum(c < 0.93 for c in covs)}
    return {
        "stage": "4B-R1-Fix-coverage", "n_sim": n_sim, "n_values": list(n_values),
        "base_seed": BASE_SEED,
        "methods": {"m10": "Newcombe Method 10 (continuity-corrected phi)",
                    "m8": "Newcombe Method 8 (uncorrected phi)",
                    "wald": "Wald paired interval"},
        "note": ("coverage is per-scenario; mean alone is insufficient. Boundary and "
                 "small-discordant scenarios are where Method 10 differs from Method 8/Wald."),
        "scenarios": results, "summary": summary,
    }


def main() -> int:
    res = run_simulation()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage_simulation.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== summary (mean / min coverage across scenarios) ===")
    for k, v in res["summary"].items():
        print(f"  {k:5s} mean={v['mean_coverage']:.4f} min={v['min_coverage']:.4f} "
              f"max={v['max_coverage']:.4f} below0.93={v['n_scenarios_below_0.93']}")
    print(f"wrote {OUT / 'coverage_simulation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())