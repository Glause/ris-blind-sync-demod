"""Joint W-m optimisation research package (Stage 1 and Stage 2).

Independent research module for *Joint W-m Optimization for Blind
Synchronization and RIS Demodulation*.  Nothing under ``src/ris_blind_sync/`` is
imported for mutation: the frozen production generator, default solver and
default configuration are used read-only (or merely reproduced numerically) so
that research records can be compared against them.

Submodules
----------
``segmentation``        general piecewise-constant block structure ``S``, ``m = S b``.
``model``               forward model, geometry, LFM reference, record generation.
``profile_likelihood``  gain elimination and the full-record profile likelihood.
``phase_sweep``         exact ``O(B log B)`` QPSK phase sweep for a complex gain.
``exact_ml``            exact full-window profile-ML solver plus exhaustive reference.
``prior_alpha``         the ``alpha`` phase-transition prior, DP and exact MAP reference.
``validation``          dense/independent cross-checks of every Stage 1 identity.

Stage 2 adds two submodules that are deliberately **not** re-exported below: they
are an oracle-window pilot and a baseline adapter rather than a stable API, and
the baseline adapter reaches into the production solver.

``baseline_ls_expp``    the production LS-EXPP-I pulled back exactly onto ``m = S b``.
``stage2_oracle_pilot`` the small fixed-seed oracle-window comparison.

See ``PROPOSAL.md`` for the mathematics, ``STAGE1_REPORT.md`` for the validated
Stage 1 results and ``STAGE2_ORACLE_REPORT.md`` for the pilot.
"""
from __future__ import annotations

from .model import (
    GainModel,
    QPSK_ALPHABET,
    SimulationRecord,
    block_correlations,
    block_correlations_at,
    lfm_reference,
    num_legal_windows,
    pulse_design_matrix,
    pulse_energy,
    random_qpsk_symbols,
    simulate_record,
)
from .segmentation import Segmentation, validate_segmentation
from .phase_sweep import (
    PhaseSweepResult,
    apply_gauge,
    brute_force_max_qpsk_magnitude,
    exact_phase_sweep,
    max_positive_real,
    objective,
    recover_symbols,
)
from .exact_ml import ExactMLResult, exhaustive_full_record_ml, exact_ml_full_window, solve_window
from .prior_alpha import (
    ALPHA_MAIN_MODEL,
    LEGACY_ALPHA_TV,
    brute_force_map,
    dp_fixed_phase,
    grid_dp_map,
    sampled_difference_identity,
)
from .profile_likelihood import (
    check_profile_consistency,
    explained_energy,
    gain_from_blocks,
    min_residual_direct,
    out_of_window_energy,
    window_only_residual,
)

__all__ = [
    "ALPHA_MAIN_MODEL",
    "ExactMLResult",
    "GainModel",
    "LEGACY_ALPHA_TV",
    "PhaseSweepResult",
    "QPSK_ALPHABET",
    "Segmentation",
    "SimulationRecord",
    "apply_gauge",
    "block_correlations",
    "block_correlations_at",
    "brute_force_map",
    "brute_force_max_qpsk_magnitude",
    "check_profile_consistency",
    "dp_fixed_phase",
    "exact_ml_full_window",
    "exact_phase_sweep",
    "exhaustive_full_record_ml",
    "explained_energy",
    "gain_from_blocks",
    "grid_dp_map",
    "lfm_reference",
    "max_positive_real",
    "min_residual_direct",
    "num_legal_windows",
    "objective",
    "out_of_window_energy",
    "pulse_design_matrix",
    "pulse_energy",
    "random_qpsk_symbols",
    "recover_symbols",
    "sampled_difference_identity",
    "simulate_record",
    "solve_window",
    "validate_segmentation",
    "window_only_residual",
]
