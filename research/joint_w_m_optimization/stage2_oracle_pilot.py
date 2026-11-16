"""Stage 2: small oracle-window pilot for discrete QPSK recovery.

Scope (task section 8)
----------------------
The true delay ``k`` is *given*, so this script studies the discrete QPSK
recovery subproblem in isolation and nothing else.  It deliberately does not
run blind synchronisation, does not generate large datasets and trains no
network.  Every number is written to a JSON file together with the complete
configuration that produced it.

Methods compared
----------------
``exact_alpha0``
    The exact finite-event phase sweep (complex gain) or the exact per-coordinate
    positive-real solution.  At ``alpha = 0`` this *is* the global ML optimum, so
    it is the reference against which every other method's attained likelihood is
    normalised.
``brute_alpha0``
    Exhaustive ``4^B`` enumeration of the same objective.  Small ``B`` only; its
    role is to re-confirm the sweep inside the Stage 2 harness.
``segmented_ls_expp_alpha6``
    The production LS-EXPP-I pulled back exactly onto ``m = S b`` (see
    ``baseline_ls_expp.py``), at the legacy production ``alpha = 6``.  This is the
    *fair* form of the current algorithm: same homotopy, same projection, same
    iteration budget, correct parameterisation.
``segmented_ls_expp_alpha0``
    The same solver with the TV prior removed, isolating how much of its behaviour
    is the prior and how much is the projected-gradient search.
``persample_ls_expp_alpha6``
    The *unmodified* production per-sample solver, its length-``M`` output read as
    block symbols by complex-mean majority vote.  Labelled ``fair = False``: it
    optimises ``M`` free variables under a sample-level TV prior, so it answers a
    different question.  It is reported to quantify that mismatch, not as the
    baseline.
``grid_dp_alpha{A}`` / ``brute_map_alpha{A}``
    The ``alpha > 0`` prior-mismatched extension: phase grid plus exact inner
    chain DP (heuristic, ``exact = False``), and the exact ``4^B`` penalised MAP.

Fairness of the gauge
---------------------
Under the complex gain model the data determines ``b`` only up to a global QPSK
rotation, so two accuracies are reported.  ``ser_canonical`` fixes ``b_1 = 1`` on
*both* estimate and truth and is the honest number: it uses no information from
the truth beyond its own first entry.  ``ser_gauge_free`` additionally picks the
best of the four rotations using the truth, which is optimistic, and is reported
only because the existing project literature (``best_phase_acc``) uses it.  Under
the positive-real gain model no gauge exists, so the two coincide and any global
rotation is simply an error.

Reproducibility
---------------
A cell is fully determined by ``(lengths, gain_model, snr_db, seed)`` because
``simulate_record`` draws ``k``, ``b``, the gain phase and the whole noise vector
from one ``default_rng(seed)``.  Nothing here cherry-picks a seed: seeds are a
contiguous range and every cell reports all of them.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research.joint_w_m_optimization.baseline_ls_expp import (  # noqa: E402
    per_sample_ls_expp_i, segmented_ls_expp_i,
)
from research.joint_w_m_optimization.model import (  # noqa: E402
    GainModel, QPSK_ALPHABET, block_correlations_at, lfm_reference, pulse_energy,
    simulate_record,
)
from research.joint_w_m_optimization.phase_sweep import (  # noqa: E402
    brute_force_max_positive_real, brute_force_max_qpsk_magnitude,
    exact_phase_sweep, max_positive_real, snap_to_qpsk,
)
from research.joint_w_m_optimization.prior_alpha import (  # noqa: E402
    ALPHA_MAIN_MODEL, LEGACY_ALPHA_TV, brute_force_map, grid_dp_map, transition_cost,
)
from research.joint_w_m_optimization.segmentation import Segmentation  # noqa: E402
from research.joint_w_m_optimization.validation import environment_snapshot  # noqa: E402

__all__ = [
    "METHODS",
    "PILOT_CONFIG",
    "RESULT_PATH",
    "Method",
    "block_accuracy_canonical",
    "block_accuracy_gauge_free",
    "explained_energy",
    "gain_error",
    "is_pure_rotation_error",
    "main",
    "profile_gain",
    "run_cell",
    "run_pilot",
]

# ----------------------------------------------------------------------
# Frozen pilot configuration -- small on purpose, and written to the JSON
# ----------------------------------------------------------------------
PILOT_CONFIG = {
    "name": "stage2_oracle_pilot",
    "description": "Oracle-window discrete QPSK recovery; the delay k is known.",
    "block_configs": [
        (7,),                    # B = 1
        (4, 5),                  # B = 2, unequal
        (3, 3, 3),               # B = 3, equal
        (5, 2, 6, 3),            # B = 4, unequal
        (2, 2, 2, 2, 2),         # B = 5, equal
        (6, 1, 4, 2, 5, 3),      # B = 6, unequal, contains a length-1 block
        (3,) * 7,                # B = 7, equal
        (4, 2, 5, 1, 3, 6, 2, 4)  # B = 8, unequal, short last block
    ],
    "snr_db": [-4.0, 0.0, 4.0, 8.0, 12.0, 20.0],
    "n_seeds": 40,
    "seed_start": 20251114,
    "sigma": 1.0,
    "n_extra_samples": 9,
    "pulse_duration_s": 8e-6,
    "bandwidth_hz": 10e6,
    "alpha_prior_extension": 0.5,
    "alpha_legacy_control": LEGACY_ALPHA_TV,
    "alpha_main_model": ALPHA_MAIN_MODEL,
    "ls_outer_iterations": 2,
    "ls_inner_iterations": 60,
    "grid_dp_n_phi": 180,
    # 4^B enumeration is only affordable for small B; beyond it the exact
    # sweep already is the global optimum and brute force adds nothing.
    "brute_force_max_B": 5,
}

#: Output location.  Deliberately inside the research package: no pre-existing
#: results directory is touched or overwritten.
RESULT_PATH = Path(__file__).resolve().parent / "stage2_oracle_results.json"


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def _gauge_canonical(b: np.ndarray) -> np.ndarray:
    """Rotate so the first entry is ``1`` -- the honest gauge fixing."""
    return snap_to_qpsk(np.conj(b[0]) * b)


def block_accuracy_canonical(estimate: np.ndarray, truth: np.ndarray,
                             gain_model: GainModel) -> float:
    """Fraction of blocks correct after fixing ``b_1 = 1`` on both sides.

    For the positive-real model no gauge exists, so the estimate must match the
    truth outright and no rotation is applied.
    """
    if gain_model is GainModel.COMPLEX:
        estimate, truth = _gauge_canonical(estimate), _gauge_canonical(truth)
    return float(np.mean(np.abs(estimate - truth) < 1e-9))


def block_accuracy_gauge_free(estimate: np.ndarray, truth: np.ndarray,
                              gain_model: GainModel) -> float:
    """Best accuracy over the four global rotations, chosen *using the truth*.

    Optimistic by construction and only meaningful for the complex gain model;
    reported for comparability with ``best_phase_acc`` in the existing code.
    """
    if gain_model is GainModel.POSITIVE_REAL:
        return float(np.mean(np.abs(estimate - truth) < 1e-9))
    return max(float(np.mean(np.abs(estimate * q - truth) < 1e-9)) for q in QPSK_ALPHABET)


def is_pure_rotation_error(estimate: np.ndarray, truth: np.ndarray) -> bool:
    """True when ``estimate`` differs from ``truth`` *only* by a global QPSK rotation.

    This separates two very different failure modes.  Under the complex gain model
    a pure rotation is not an error at all -- it is the gauge.  Under the
    positive-real model it *is* an error, because no rotation other than ``q = 1``
    keeps the gain real and non-negative, so counting these tells us how much of a
    method's positive-real failure is genuine and how much is the solver using a
    freedom the model never granted it.  The production per-sample solver has no
    positive-real mode and is expected to score high here.
    """
    estimate = np.asarray(estimate, dtype=np.complex128)
    truth = np.asarray(truth, dtype=np.complex128)
    if np.all(np.abs(estimate - truth) < 1e-9):
        return False
    return any(np.all(np.abs(estimate * q - truth) < 1e-9) for q in QPSK_ALPHABET)


def profile_gain(b: np.ndarray, c: np.ndarray, e_x: float,
                 gain_model: GainModel) -> complex:
    """Closed-form profile gain for a *given* ``b`` -- identical for all methods.

    Using one formula everywhere keeps the gain-error column comparable: it then
    measures the quality of ``b`` plus the irreducible ``sigma / sqrt(M)`` noise
    term, not each solver's internal bookkeeping.
    """
    inner = complex(np.vdot(np.asarray(b, dtype=np.complex128),
                            np.asarray(c, dtype=np.complex128)))
    if gain_model is GainModel.COMPLEX:
        return inner / e_x
    return complex(max(inner.real, 0.0) / e_x)


def explained_energy(b: np.ndarray, c: np.ndarray, e_x: float,
                     gain_model: GainModel) -> float:
    """Attained ``alpha = 0`` profile likelihood of ``b`` (the comparable scale)."""
    inner = complex(np.vdot(np.asarray(b, dtype=np.complex128),
                            np.asarray(c, dtype=np.complex128)))
    if gain_model is GainModel.COMPLEX:
        return abs(inner) ** 2 / e_x
    return max(inner.real, 0.0) ** 2 / e_x


def gain_error(b: np.ndarray, c: np.ndarray, e_x: float, gain_model: GainModel,
               g_true: complex, b_true: np.ndarray) -> float:
    """Gauge-aware gain error ``max_r |g_hat b_hat - g_true b_true|``.

    Comparing ``g_hat`` with ``g_true`` directly is meaningless under a complex
    gain: ``b_hat = q b_true`` forces ``g_hat = g_true / q`` and both describe the
    same physical signal.  Multiplying by the symbols cancels that freedom.
    """
    g_hat = profile_gain(b, c, e_x, gain_model)
    product_error = np.abs(g_hat * np.asarray(b) - g_true * np.asarray(b_true))
    return float(product_error.max())


# ----------------------------------------------------------------------
# Method table
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Method:
    name: str
    label: str
    fair: bool
    exact_optimality: str
    small_B_only: bool
    solve: Callable


def _solve_exact(y, x, seg, k, c, e_x, gm, cfg):
    if gm is GainModel.COMPLEX:
        return exact_phase_sweep(c).symbols
    return max_positive_real(c).symbols


def _solve_brute_alpha0(y, x, seg, k, c, e_x, gm, cfg):
    if gm is GainModel.COMPLEX:
        return brute_force_max_qpsk_magnitude(c)[1]
    return brute_force_max_positive_real(c)[1]


def _solve_segmented_alpha6(y, x, seg, k, c, e_x, gm, cfg):
    return segmented_ls_expp_i(y, x, seg, k, alpha=cfg["alpha_legacy_control"],
                               outer_iterations=cfg["ls_outer_iterations"],
                               inner_iterations=cfg["ls_inner_iterations"],
                               gain_model=gm).symbols


def _solve_segmented_alpha0(y, x, seg, k, c, e_x, gm, cfg):
    return segmented_ls_expp_i(y, x, seg, k, alpha=cfg["alpha_main_model"],
                               outer_iterations=cfg["ls_outer_iterations"],
                               inner_iterations=cfg["ls_inner_iterations"],
                               gain_model=gm).symbols


def _solve_persample(y, x, seg, k, c, e_x, gm, cfg):
    # The production solver has no positive-real gain mode; it always fits a
    # complex scalar.  That is itself part of the mismatch being measured.
    return per_sample_ls_expp_i(y, x, seg, k, alpha=cfg["alpha_legacy_control"],
                                outer_iterations=cfg["ls_outer_iterations"],
                                inner_iterations=cfg["ls_inner_iterations"]
                                ).block_symbols


def _solve_grid_dp(y, x, seg, k, c, e_x, gm, cfg):
    return grid_dp_map(c, e_x, cfg["alpha_prior_extension"], gm,
                       n_phi=cfg["grid_dp_n_phi"])["symbols"]


def _solve_brute_map(y, x, seg, k, c, e_x, gm, cfg):
    return brute_force_map(c, e_x, cfg["alpha_prior_extension"], gm)["symbols"]


METHODS: tuple = (
    Method("exact_alpha0", "exact finite-event sweep (alpha=0, global ML)",
           True, "proven exact", False, _solve_exact),
    Method("brute_alpha0", "exhaustive 4^B reference (alpha=0)",
           True, "proven exact", True, _solve_brute_alpha0),
    Method("segmented_ls_expp_alpha6", "LS-EXPP-I pulled back to m=Sb, legacy alpha=6",
           True, "heuristic (PG + homotopy)", False, _solve_segmented_alpha6),
    Method("segmented_ls_expp_alpha0", "LS-EXPP-I pulled back to m=Sb, alpha=0",
           True, "heuristic (PG + homotopy)", False, _solve_segmented_alpha0),
    Method("persample_ls_expp_alpha6", "production per-sample LS-EXPP-I (MISMATCHED)",
           False, "heuristic, wrong parameterisation", False, _solve_persample),
    Method("grid_dp_alpha_prior", "phase grid + exact inner DP (alpha>0)",
           True, "heuristic (exact=False)", False, _solve_grid_dp),
    Method("brute_map_alpha_prior", "exhaustive penalised MAP (alpha>0)",
           True, "proven exact", True, _solve_brute_map),
)


# ----------------------------------------------------------------------
# One cell: all methods, all seeds, one (config, gain model, SNR)
# ----------------------------------------------------------------------
def run_cell(lengths, gain_model: GainModel, snr_db: float, cfg: dict) -> dict:
    """Run every applicable method over the full seed range for one cell."""
    seg = Segmentation.from_lengths(tuple(lengths))
    x = lfm_reference(seg.M, cfg["pulse_duration_s"], cfg["bandwidth_hz"])
    e_x = pulse_energy(x)
    n_len = seg.M + cfg["n_extra_samples"]
    seeds = [cfg["seed_start"] + i for i in range(cfg["n_seeds"])]

    per_method = {m.name: {key: [] for key in
                           ("ser_canonical", "ser_gauge_free", "frame_correct",
                            "pure_rotation_error", "ll_ratio", "gain_error",
                            "gain_error_when_frame_correct",
                            "transition_cost_est", "runtime_ms")}
                  for m in METHODS if not (m.small_B_only and seg.B > cfg["brute_force_max_B"])}
    transition_cost_true: list = []

    for seed in seeds:
        record = simulate_record(seg=seg, n_len=n_len, x=x, gain_model=gain_model,
                                 snr_db=snr_db, seed=seed, sigma=cfg["sigma"])
        c = block_correlations_at(record.y, x, seg, record.k_true)
        b_true = record.b_true
        transition_cost_true.append(transition_cost(b_true))

        optimum = explained_energy(_solve_exact(record.y, x, seg, record.k_true, c,
                                                e_x, gain_model, cfg), c, e_x, gain_model)
        for method in METHODS:
            if method.name not in per_method:
                continue
            started = time.perf_counter()
            b_hat = method.solve(record.y, x, seg, record.k_true, c, e_x, gain_model, cfg)
            runtime = (time.perf_counter() - started) * 1e3
            b_hat = np.asarray(b_hat, dtype=np.complex128).ravel()

            canonical = block_accuracy_canonical(b_hat, b_true, gain_model)
            frame = canonical == 1.0
            bucket = per_method[method.name]
            bucket["ser_canonical"].append(1.0 - canonical)
            bucket["ser_gauge_free"].append(
                1.0 - block_accuracy_gauge_free(b_hat, b_true, gain_model))
            bucket["frame_correct"].append(1.0 if frame else 0.0)
            bucket["pure_rotation_error"].append(
                1.0 if is_pure_rotation_error(b_hat, b_true) else 0.0)
            bucket["ll_ratio"].append(explained_energy(b_hat, c, e_x, gain_model) / optimum
                                      if optimum > 0 else 1.0)
            bucket["gain_error"].append(
                gain_error(b_hat, c, e_x, gain_model, record.g_true, b_true))
            if frame:
                bucket["gain_error_when_frame_correct"].append(
                    gain_error(b_hat, c, e_x, gain_model, record.g_true, b_true))
            bucket["transition_cost_est"].append(transition_cost(b_hat))
            bucket["runtime_ms"].append(runtime)

    def mean_or_none(values):
        return float(np.mean(values)) if len(values) else None

    return {
        "lengths": [int(v) for v in lengths],
        "B": int(seg.B),
        "M": int(seg.M),
        "gain_model": gain_model.value,
        "snr_db": float(snr_db),
        "seeds": [int(s) for s in seeds],
        "transition_cost_true_mean": float(np.mean(transition_cost_true)),
        "theoretical_gain_error_rms": {
            "complex": float(cfg["sigma"] / np.sqrt(seg.M)),
            "positive_real": float(cfg["sigma"] / np.sqrt(2.0 * seg.M)),
        },
        "methods": {name: {key: mean_or_none(vals) for key, vals in bucket.items()}
                    for name, bucket in per_method.items()},
    }


def run_pilot(cfg: Optional[dict] = None, verbose: bool = True) -> dict:
    """Run the whole pilot and return the complete result document."""
    cfg = dict(PILOT_CONFIG if cfg is None else cfg)
    started = time.perf_counter()
    cells = []
    for lengths in cfg["block_configs"]:
        for gain_model in (GainModel.COMPLEX, GainModel.POSITIVE_REAL):
            for snr_db in cfg["snr_db"]:
                cell = run_cell(lengths, gain_model, snr_db, cfg)
                cells.append(cell)
                if verbose:
                    exact = cell["methods"]["exact_alpha0"]
                    legacy = cell["methods"].get("segmented_ls_expp_alpha6")
                    print(f"B={cell['B']:>2d} M={cell['M']:>3d} {gain_model.value:13s} "
                          f"SNR={snr_db:>5.1f}  exact: SER={exact['ser_canonical']:.3f} "
                          f"frame={exact['frame_correct']:.3f} | "
                          f"legacy alpha=6: "
                          + (f"SER={legacy['ser_canonical']:.3f} "
                             f"frame={legacy['frame_correct']:.3f}"
                             if legacy else "n/a"), flush=True)

    document = {
        "config": cfg,
        "environment": environment_snapshot(),
        "methods": [{"name": m.name, "label": m.label, "fair": m.fair,
                     "optimality": m.exact_optimality,
                     "small_B_only": m.small_B_only} for m in METHODS],
        "cells": cells,
        "wall_time_s": time.perf_counter() - started,
    }
    if verbose:
        print(f"\npilot finished in {document['wall_time_s']:.1f} s, "
              f"{len(cells)} cells", flush=True)
    return document


def main() -> int:
    document = run_pilot()
    RESULT_PATH.write_text(json.dumps(document, indent=2), encoding="utf-8")
    print(f"wrote {RESULT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
