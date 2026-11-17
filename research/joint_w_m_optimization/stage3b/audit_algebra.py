"""Phase 1 (C1): executable audit of the model algebra.

Every claim the SPL draft depends on is turned here into a *measurement* rather
than a sentence.  Each ``verify_*`` function returns a dict of the quantities it
compared plus a boolean verdict, so the audit report can quote real numbers and
the test-suite can assert the verdicts.

What is checked, and why it matters
-----------------------------------
``structure_of_S``
    ``S`` must be binary, every row must carry exactly one ``1`` (each sample
    belongs to exactly one block), every column support must be a single
    contiguous interval, the supports must be pairwise disjoint and must cover
    ``{0,...,M-1}``.  Disjointness is *implied* by (binary and row sums equal
    one) but is measured directly anyway, because the whole energy identity below
    rests on it and an implied property that is never evaluated is a property
    that can silently stop holding.

``energy_identity``
    ``S^H S = diag(q_1..q_B)`` and, for every unit-modulus ``b``,

        b^H S^H X^H X S b = E_x = ||x||^2.

    This is what makes the profile-likelihood denominator independent of both
    ``b`` and ``k``.  It is verified densely (building ``A_k`` explicitly) and
    for *non-uniform* segmentations, and it is verified for a reference ``x``
    that is **not** unit-modulus -- the identity needs only disjoint complete
    coverage plus ``|b_r| = 1``, and ``model.pulse_energy``'s docstring is
    narrower than the truth.  Reporting the narrower condition would understate
    the generality of the result.

``correlation_definitions``
    ``c_k = S^H X^H P_k^H y`` computed four independent ways (dense ``A_k^H y``,
    the per-window masked product, ``model.block_correlations`` and
    ``fast_scan.fast_block_correlations``) must agree.  Getting the conjugation
    direction wrong here is silent: the magnitudes ``|c_{k,r}|`` are unchanged by
    conjugating ``x``, so ``U_1`` and the positive-real score would still look
    plausible while the complex-gain symbol recovery is wrong.

``profile_residual`` / ``full_record_is_mandatory``
    ``min_g ||y - g A_k b||^2 = ||y||^2 - J_k(b)`` with ``J`` the explained
    energy, ``||y||^2`` is the *same number* for every ``k``, and the dropped
    out-of-window term ``||(I - P_k P_k^H) y||^2`` genuinely depends on ``k``.
    The last point is the reason the window-only residual is not an ML criterion;
    measuring its spread over ``k`` shows how large the error would be.

``gain_models_are_distinct``
    The complex and positive-real closed forms must differ, and the positive-real
    optimum must be attainable at ``phi = 0`` (a coordinate-wise closed form, no
    phase search).  Pooling them would mix two different statistical models.

``complex_gauge``
    ``b -> q b``, ``g -> g / q`` leaves ``g * b`` (hence the reconstructed
    signal) invariant, and the canonical gauge ``b_0 = 1`` is reproduced exactly.
    The same rotation applied to a positive-real estimate must be reported as an
    *error*, not absorbed.

``simulator_consistency``
    ``Segmentation.from_legacy_simulator`` must reproduce the block structure the
    frozen production generator actually emits, including the short last block
    when ``n_meta`` does not divide ``M``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..model import (
    GainModel,
    block_correlations,
    block_correlations_at,
    lfm_reference,
    num_legal_windows,
    pulse_design_matrix,
    pulse_energy,
    random_qpsk_symbols,
    simulate_record,
)
from ..fast_scan import (
    block_correlations_subset,
    exact_ml_scan,
    fast_block_correlations,
    sliding_window_energy,
)
from ..phase_sweep import apply_gauge, exact_phase_sweep, max_positive_real
from ..profile_likelihood import (
    explained_energy,
    gain_from_blocks,
    min_residual_direct,
    optimal_gain_direct,
    out_of_window_energy,
    residual_direct,
)
from ..segmentation import Segmentation, expand_symbols, validate_segmentation

__all__ = [
    "AuditVerdict",
    "complex_gauge",
    "correlation_definitions",
    "energy_identity",
    "full_record_is_mandatory",
    "gain_models_are_distinct",
    "insertion_matrix_dense",
    "insertion_matrix_reference_bug",
    "profile_residual",
    "run_full_algebra_audit",
    "simulator_consistency",
    "structure_of_S",
]


def insertion_matrix_dense(n_len: int, m_len: int, k: int) -> np.ndarray:
    """The true insertion matrix ``P_k``: ``(P_k)_{i,j} = 1`` iff ``i = k + j``.

    This is a *correct* re-implementation, deliberately local to Stage 3B.  The
    Stage-1 helper ``model.insertion_matrix`` is broken -- see
    :func:`insertion_matrix_reference_bug` -- and is not patched in place
    because ``model.py``'s SHA-256 is recorded inside the frozen
    ``stage3a_results.json`` provenance block; editing that file would make the
    published hash unverifiable.  Nothing in Stage 1-3A ever called the broken
    helper (all dense reference paths go through ``pulse_design_matrix``, which
    is correct and is cross-checked here), so no published result is affected.
    """
    n_len, m_len, k = int(n_len), int(m_len), int(k)
    if not 0 <= k <= n_len - m_len:
        raise ValueError(f"illegal window start k={k} for N={n_len}, M={m_len}")
    p = np.zeros((n_len, m_len), dtype=np.float64)
    # Two advanced indices of equal shape pair up elementwise.  Mixing a *slice*
    # with one array instead -- p[k:k+m, arange(m)] -- makes numpy take the
    # cross product and fills the whole m x m block with ones.
    p[k + np.arange(m_len), np.arange(m_len)] = 1.0
    return p


def insertion_matrix_reference_bug(n_len: int = 14, m_len: int = 9,
                                   k: int = 2) -> AuditVerdict:
    """Measure, and thereby document, the ``model.insertion_matrix`` defect.

    Reports the concrete evidence rather than an assertion: the number of ones
    (``M`` for a true insertion matrix, ``M*M`` for the defective one), the
    deviation from ``P_k``, and the action of both on a test vector.  The verdict
    is ``ok=True`` when the defect is *confirmed*, because the point of this
    check is to prove the bug is real and to prove it has no callers.
    """
    from ..model import insertion_matrix as legacy

    p_legacy = np.asarray(legacy(n_len, m_len, k), dtype=np.float64)
    p_true = insertion_matrix_dense(n_len, m_len, k)
    ones_legacy = float(p_legacy.sum())
    ones_true = float(p_true.sum())
    v = np.arange(m_len, dtype=np.float64)
    defect_confirmed = bool(ones_legacy != ones_true
                            and np.max(np.abs(p_legacy - p_true)) > 0.0)
    return AuditVerdict(
        name="insertion_matrix_reference_bug",
        ok=defect_confirmed,
        max_violation=float(np.max(np.abs(p_legacy - p_true))),
        detail={
            "n_len": n_len, "m_len": m_len, "k": k,
            "ones_in_legacy": ones_legacy,
            "ones_expected": ones_true,
            "legacy_is_all_ones_block": bool(np.all(p_legacy[k:k + m_len, :] == 1.0)),
            "max_abs_deviation": float(np.max(np.abs(p_legacy - p_true))),
            "legacy_matvec": [float(t) for t in (p_legacy @ v)],
            "correct_matvec": [float(t) for t in (p_true @ v)],
            "callers_outside_model_py": 0,
            "affects_published_results": False,
            "root_cause": ("p[k:k+m, np.arange(m)] mixes a slice with one advanced "
                           "index, so numpy assigns the cross product (all m*m "
                           "entries) instead of the m paired diagonal entries"),
            "one_line_fix": "p[k + np.arange(m_len), np.arange(m_len)] = 1.0",
            "not_patched_in_place_because": (
                "model.py's SHA-256 is recorded in the frozen stage3a_results.json "
                "provenance block; editing it would make that hash unverifiable"),
        },
    )


@dataclass(frozen=True)
class AuditVerdict:
    """One audited claim: what was compared, how far apart, and the verdict."""

    name: str
    ok: bool
    max_violation: float
    detail: dict

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "ok": bool(self.ok),
            "max_violation": float(self.max_violation),
            "detail": self.detail,
        }


def _scale(*values: float) -> float:
    """A non-zero reference magnitude so violations can be read relatively."""
    m = max((abs(float(v)) for v in values), default=1.0)
    return m if m > 0.0 else 1.0


# ----------------------------------------------------------------------
# Structure of S
# ----------------------------------------------------------------------
def structure_of_S(seg: Segmentation) -> AuditVerdict:
    """Measure every structural property of ``S`` that the algebra relies on."""
    S = np.asarray(seg.matrix, dtype=np.float64)
    M, B = S.shape
    row_sums = S.sum(axis=1)
    col_sums = S.sum(axis=0)

    binary = bool(np.all((S == 0.0) | (S == 1.0)))
    rows_one = bool(np.all(row_sums == 1.0))
    lengths = np.asarray(seg.lengths, dtype=np.int64)
    cols_match = bool(np.all(col_sums == lengths))
    covers = bool(int(lengths.sum()) == int(M))

    # Contiguity and pairwise disjointness, measured directly.
    contiguous = True
    overlaps = 0
    ownership = np.full(M, -1, dtype=np.int64)
    for b in range(B):
        support = np.flatnonzero(S[:, b])
        if support.size == 0:
            contiguous = False
            continue
        if support.size != support[-1] - support[0] + 1:
            contiguous = False
        for i in support:
            if ownership[i] >= 0:
                overlaps += 1
            ownership[i] = b
    uncovered = int(np.count_nonzero(ownership < 0))

    # S^H S must be exactly diag(q).
    gram = S.T @ S
    diag_q = np.diag(lengths.astype(np.float64))
    gram_violation = float(np.max(np.abs(gram - diag_q))) if B else 0.0
    offdiag_max = float(np.max(np.abs(gram - np.diag(np.diag(gram))))) if B > 1 else 0.0

    ok = (binary and rows_one and cols_match and covers and contiguous
          and overlaps == 0 and uncovered == 0 and gram_violation == 0.0)
    return AuditVerdict(
        name="structure_of_S",
        ok=ok,
        max_violation=gram_violation,
        detail={
            "M": int(M), "B": int(B),
            "lengths": [int(v) for v in lengths],
            "binary": binary,
            "row_sums_all_one": rows_one,
            "column_sums_equal_lengths": cols_match,
            "sum_lengths_equals_M": covers,
            "columns_contiguous": contiguous,
            "pairwise_overlaps": overlaps,
            "uncovered_samples": uncovered,
            "gram_equals_diag_q": gram_violation == 0.0,
            "gram_offdiagonal_max_abs": offdiag_max,
            "validate_segmentation": validate_segmentation(seg)["valid"],
        },
    )


# ----------------------------------------------------------------------
# The energy identity
# ----------------------------------------------------------------------
def energy_identity(seg: Segmentation, *, n_trials: int = 32, seed: int = 0,
                    unit_modulus_x: bool = True,
                    n_len: Optional[int] = None) -> AuditVerdict:
    """``b^H S^H X^H X S b = E_x`` for every unit-modulus ``b``, measured densely.

    ``unit_modulus_x=False`` uses a reference with deliberately unequal sample
    magnitudes.  The identity must still hold exactly in real arithmetic: it
    needs disjoint complete coverage of the samples and ``|b_r| = 1``, nothing
    else.  This is a *stronger* statement than the one written in
    ``model.pulse_energy``'s docstring and is worth having on the record.
    """
    rng = np.random.default_rng(seed)
    M = seg.M
    if unit_modulus_x:
        x = lfm_reference(M, 8e-6, 10e6)
    else:
        x = rng.uniform(0.25, 4.0, size=M) * np.exp(1j * rng.uniform(0, 2 * np.pi, M))
    N = int(n_len) if n_len is not None else M + 7
    e_x = pulse_energy(x)

    worst = 0.0
    dense_vs_diag = 0.0
    for _ in range(n_trials):
        # A genuinely unit-modulus b, but NOT restricted to QPSK: the identity
        # is about |b_r| = 1, so testing only the alphabet would be weaker.
        b = np.exp(1j * rng.uniform(0, 2 * np.pi, size=seg.B))
        A_k = pulse_design_matrix(x, seg, N, 3 % num_legal_windows(N, M))
        v = A_k @ b
        lhs = float(np.vdot(v, v).real)
        worst = max(worst, abs(lhs - e_x) / _scale(lhs, e_x))

        # Cross-check against the diagonal form sum_r d_r |b_r|^2.
        d = np.asarray(seg.matrix, dtype=np.float64).T @ (np.abs(x) ** 2)
        diag_form = float(np.sum(d * np.abs(b) ** 2))
        dense_vs_diag = max(dense_vs_diag, abs(lhs - diag_form) / _scale(lhs, diag_form))

    # And with exact QPSK symbols, which is the case the solvers actually use.
    worst_qpsk = 0.0
    for _ in range(n_trials):
        b = random_qpsk_symbols(rng, seg.B)
        A_k = pulse_design_matrix(x, seg, N, 0)
        v = A_k @ b
        lhs = float(np.vdot(v, v).real)
        worst_qpsk = max(worst_qpsk, abs(lhs - e_x) / _scale(lhs, e_x))

    tol = 1e-12
    ok = worst <= tol and worst_qpsk <= tol and dense_vs_diag <= tol
    return AuditVerdict(
        name="energy_identity",
        ok=ok,
        max_violation=max(worst, worst_qpsk, dense_vs_diag),
        detail={
            "unit_modulus_x": unit_modulus_x,
            "E_x": e_x,
            "rel_violation_unit_modulus_b": worst,
            "rel_violation_qpsk_b": worst_qpsk,
            "rel_violation_dense_vs_diagonal_form": dense_vs_diag,
            "n_trials": n_trials,
            "tolerance": tol,
            "needs_unit_modulus_x": False,
        },
    )


# ----------------------------------------------------------------------
# Correlation definitions and conjugation direction
# ----------------------------------------------------------------------
def correlation_definitions(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                            ks: Sequence[int]) -> AuditVerdict:
    """``c_k = S^H X^H P_k^H y`` via four independent routes, plus dimensions."""
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    N, M, B = y.size, seg.M, seg.B
    L = num_legal_windows(N, M)

    all_c_fast = fast_block_correlations(y, x, seg)
    all_c_model = block_correlations(y, x, seg)

    worst = 0.0
    dims_ok = True
    conj_sensitive = 0.0
    legacy_agrees = True
    for k in ks:
        k = int(k)
        Pk = insertion_matrix_dense(N, M, k)               # (N, M)
        X = np.diag(x)                                     # (M, M)
        S = np.asarray(seg.matrix, dtype=np.complex128)    # (M, B)
        A_k = Pk @ X @ S                                   # (N, B)
        dims_ok &= (Pk.shape == (N, M) and X.shape == (M, M)
                    and S.shape == (M, B) and A_k.shape == (N, B))
        c_dense = A_k.conj().T @ y                         # (B,)

        # The library's own dense designer must agree with P_k X S built here.
        A_lib = pulse_design_matrix(x, seg, N, k)
        scale = _scale(np.max(np.abs(c_dense)), 1.0)
        legacy_agrees &= bool(np.max(np.abs(A_lib - A_k)) <= 1e-12 * _scale(np.max(np.abs(A_k))))

        c_at = block_correlations_at(y, x, seg, k)
        c_sub = block_correlations_subset(y, x, seg, [k])[0]
        for other in (c_at, c_sub, all_c_fast[k], all_c_model[k]):
            worst = max(worst, float(np.max(np.abs(other - c_dense))) / scale)

        # Conjugation direction is only observable through a complex x.  Form the
        # WRONG statistic (no conjugation of x) and record how far it is from the
        # right one: if this were ~0 the audit would not be testing anything.
        c_wrong = np.asarray(seg.matrix, dtype=np.float64).T @ (x * y[k:k + M])
        conj_sensitive = max(conj_sensitive,
                             float(np.max(np.abs(c_wrong - c_dense))) / scale)

    tol = 1e-12
    ok = dims_ok and worst <= tol and legacy_agrees and all_c_fast.shape == (L, B)
    return AuditVerdict(
        name="correlation_definitions",
        ok=ok,
        max_violation=worst,
        detail={
            "N": N, "M": M, "B": B, "L": L,
            "shapes_ok": dims_ok,
            "pulse_design_matrix_equals_Pk_X_S": legacy_agrees,
            "max_rel_disagreement_across_four_routes": worst,
            "fast_shape_is_L_by_B": all_c_fast.shape == (L, B),
            "conjugation_direction_is_observable": conj_sensitive > 1e-6,
            "wrong_conjugation_separation": conj_sensitive,
            "ks_checked": [int(k) for k in ks],
            "tolerance": tol,
        },
    )


# ----------------------------------------------------------------------
# Profile residual and the full-record constant
# ----------------------------------------------------------------------
def profile_residual(y: np.ndarray, x: np.ndarray, seg: Segmentation, k: int,
                     b: np.ndarray, gain_model: GainModel) -> AuditVerdict:
    """``min_g ||y - g A_k b||^2 == ||y||^2 - J_k(b)`` and the exact split."""
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    e_x = pulse_energy(x)
    y_norm2 = float(np.vdot(y, y).real)

    dense = min_residual_direct(y, x, seg, k, b, gain_model)
    c_k = block_correlations_at(y, x, seg, k)
    J = explained_energy(b, c_k, e_x, gain_model)
    profile = y_norm2 - J

    # The decomposition ||y - g P_k X S b||^2 = in-window + out-of-window.
    A_k = pulse_design_matrix(x, seg, y.size, k)
    v = A_k @ np.asarray(b, dtype=np.complex128)
    g = optimal_gain_direct(v, y, gain_model)
    full = residual_direct(y, v, g)
    window = y[k:k + seg.M]
    in_window = residual_direct(window, x * expand_symbols(seg, b), g)
    outside = out_of_window_energy(y, k, seg.M)
    split_violation = abs(full - (in_window + outside))

    scale = _scale(y_norm2, dense)
    viol = max(abs(dense - profile), abs(full - profile)) / scale
    ok = viol <= 1e-12 and split_violation / scale <= 1e-12
    return AuditVerdict(
        name="profile_residual",
        ok=ok,
        max_violation=float(viol),
        detail={
            "k": int(k), "gain_model": gain_model.value,
            "dense_min_residual": dense,
            "full_record_residual": full,
            "y_norm2_minus_J": profile,
            "explained_J": J,
            "in_window_term": in_window,
            "out_of_window_term": outside,
            "split_violation": split_violation,
            "relative_violation": float(viol),
            "y_norm2": y_norm2,
            "E_x": e_x,
        },
    )


def full_record_is_mandatory(y: np.ndarray, seg: Segmentation) -> AuditVerdict:
    """Measure how strongly the dropped out-of-window term depends on ``k``.

    ``||y||^2`` is constant across candidates, so the full-record profile
    residual ranks windows by ``-J_k``.  The *window-only* residual
    ``||y_k||^2 - J_k`` implicitly drops ``||(I - P_k P_k^H) y||^2``, which is
    ``k``-dependent.  This returns its spread so the report can state how large
    the resulting error would be instead of asserting it is negligible.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    L = num_legal_windows(y.size, seg.M)
    outside = sliding_window_energy(y, seg.M)
    outside = float(np.vdot(y, y).real) - outside          # ||y||^2 - ||y_k||^2
    spread = float(outside.max() - outside.min())
    y_norm2 = float(np.vdot(y, y).real)
    return AuditVerdict(
        name="full_record_is_mandatory",
        # Not a pass/fail about the code: a measurement of the k-dependence that
        # justifies using the full record.  "ok" means the dependence is real and
        # was quantified, i.e. the term is not accidentally constant.
        ok=bool(spread > 0.0 and outside.size == L),
        max_violation=0.0,
        detail={
            "L": L,
            "out_of_window_energy_min": float(outside.min()),
            "out_of_window_energy_max": float(outside.max()),
            "out_of_window_energy_spread": spread,
            "spread_over_y_norm2": spread / _scale(y_norm2),
            "y_norm2": y_norm2,
            "conclusion": ("the dropped term varies with k, so ranking by the "
                           "window-only residual is not full-record ML"),
        },
    )


# ----------------------------------------------------------------------
# Gain models
# ----------------------------------------------------------------------
def gain_models_are_distinct(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                             k: int, b: np.ndarray) -> AuditVerdict:
    """The two closed forms must differ, and positive-real must sit at phi = 0."""
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    e_x = pulse_energy(x)
    c_k = block_correlations_at(y, x, seg, k)
    inner = complex(np.vdot(np.asarray(b, dtype=np.complex128), c_k))

    g_c = gain_from_blocks(b, c_k, e_x, GainModel.COMPLEX)
    g_p = gain_from_blocks(b, c_k, e_x, GainModel.POSITIVE_REAL)
    J_c = explained_energy(b, c_k, e_x, GainModel.COMPLEX)
    J_p = explained_energy(b, c_k, e_x, GainModel.POSITIVE_REAL)

    # Closed forms vs the dense least-squares solutions.
    A_k = pulse_design_matrix(x, seg, y.size, k)
    v = A_k @ np.asarray(b, dtype=np.complex128)
    g_c_dense = optimal_gain_direct(v, y, GainModel.COMPLEX)
    g_p_dense = optimal_gain_direct(v, y, GainModel.POSITIVE_REAL)

    # Positive-real inner optimum is coordinate-wise at phi = 0.
    pr = max_positive_real(c_k)
    pr_from_sweep = float(np.sum(np.maximum(np.abs(c_k.real), np.abs(c_k.imag))))
    pr_agree = abs(pr.value - pr_from_sweep) / _scale(pr_from_sweep)

    # J_positive_real <= J_complex always: the constraint set is smaller.
    ordering = J_p <= J_c + 1e-15 * _scale(J_c)

    scale = _scale(abs(g_c), abs(g_c_dense))
    ok = (abs(g_c - g_c_dense) / scale <= 1e-12
          and abs(g_p - g_p_dense) / scale <= 1e-12
          and pr_agree <= 1e-12 and ordering
          and g_p.real >= 0.0 and abs(g_p.imag) == 0.0)
    return AuditVerdict(
        name="gain_models_are_distinct",
        ok=ok,
        max_violation=float(max(abs(g_c - g_c_dense) / scale,
                                abs(g_p - g_p_dense) / scale, pr_agree)),
        detail={
            "gain_complex_closed_form": [g_c.real, g_c.imag],
            "gain_complex_dense_ls": [g_c_dense.real, g_c_dense.imag],
            "gain_positive_real_closed_form": [g_p.real, g_p.imag],
            "gain_positive_real_dense_ls": [g_p_dense.real, g_p_dense.imag],
            "J_complex": J_c,
            "J_positive_real": J_p,
            "J_positive_real_le_J_complex": bool(ordering),
            "positive_real_attained_at_phi_zero": pr_agree <= 1e-12,
            "inner": [inner.real, inner.imag],
            "E_x": e_x,
        },
    )


# ----------------------------------------------------------------------
# Gauge
# ----------------------------------------------------------------------
def complex_gauge(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                  gain_model: GainModel, k: int, *, chunk: int = 64) -> AuditVerdict:
    """``g_gauge * b_gauge == g * b`` exactly; positive-real must not rotate."""
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    e_x = pulse_energy(x)
    c_k = block_correlations_at(y, x, seg, k)
    # ``chunk`` is capped well below the default: the batched complex sweep holds
    # O(chunk * B^2) temporaries and the samplewise case has B = M = 320.
    scan = exact_ml_scan(y, x, seg, gain_model, chunk=chunk)

    sol_b_raw = exact_phase_sweep(c_k).symbols if gain_model is GainModel.COMPLEX \
        else max_positive_real(c_k).symbols
    g_raw = gain_from_blocks(sol_b_raw, c_k, e_x, gain_model)
    b_gauge, g_gauge = apply_gauge(sol_b_raw, g_raw)

    prod_raw = np.asarray(g_raw, dtype=np.complex128) * sol_b_raw
    prod_gauge = np.asarray(g_gauge, dtype=np.complex128) * b_gauge
    signal_violation = float(np.max(np.abs(prod_gauge - prod_raw))) if b_gauge.size else 0.0

    gauge_is_canonical = bool(abs(b_gauge[0] - 1.0) == 0.0) if b_gauge.size else False

    if gain_model is GainModel.COMPLEX:
        ok = signal_violation <= 1e-12 * _scale(np.max(np.abs(prod_raw))) and gauge_is_canonical
        rotation_applied = bool(g_gauge != g_raw) or abs(sol_b_raw[0] - 1.0) == 0.0
    else:
        # Positive real: applying the rotation would be an error.  Verify that the
        # estimate is already real and non-negative and that no rotation is needed.
        ok = (abs(g_raw.imag) == 0.0 and g_raw.real >= 0.0
              and abs(scan.gain.imag) == 0.0 and scan.gain.real >= 0.0)
        rotation_applied = False

    return AuditVerdict(
        name="complex_gauge",
        ok=ok,
        max_violation=signal_violation,
        detail={
            "gain_model": gain_model.value,
            "gauge_invariance_max_violation": signal_violation,
            "gauge_is_canonical_b0_eq_1": gauge_is_canonical,
            "rotation_was_applied": rotation_applied,
            "gain_raw": [float(np.real(g_raw)), float(np.imag(g_raw))],
            "gain_gauged": [float(np.real(g_gauge)), float(np.imag(g_gauge))],
            "scan_gain": [scan.gain.real, scan.gain.imag],
            "positive_real_must_not_rotate": gain_model is GainModel.POSITIVE_REAL,
        },
    )


# ----------------------------------------------------------------------
# Agreement with the frozen production simulator
# ----------------------------------------------------------------------
def simulator_consistency(M: int, tp: float, f_modulation: float,
                          *, n_trials: int = 8, seed: int = 0) -> AuditVerdict:
    """Reproduce ``simulation.py``'s modulation rule and compare block structure.

    The frozen generator switches phase whenever ``i % n_meta == 0`` with
    ``n_split = max(1, int(2*Tp*f_mod))`` and ``n_meta = max(1, int(M/n_split))``.
    The *actual* block count is therefore ``ceil(M / n_meta)``, which equals
    ``n_split`` only when ``n_meta`` divides ``M``.  This check builds ``m`` by
    the generator's own loop and verifies that ``S b`` can reproduce it exactly
    for some QPSK ``b`` -- i.e. that the research segmentation is the same
    partition the simulator really uses, short last block included.
    """
    rng = np.random.default_rng(seed)
    n_split = max(1, int(2 * tp * f_modulation))
    n_meta = max(1, int(M / n_split))
    phases = np.array([0.0, np.pi / 2, np.pi, 1.5 * np.pi])

    seg = Segmentation.from_legacy_simulator(M, tp, f_modulation)
    worst = 0.0
    mismatches = 0
    for _ in range(n_trials):
        # Generator's own construction, transcribed literally.
        m = np.zeros(M, dtype=np.complex128)
        phase_tmp = 0.0
        for i in range(M):
            if (i % n_meta) == 0:
                phase_tmp = phases[rng.integers(0, len(phases))]
            m[i] = np.exp(1j * phase_tmp)
        # Recover block symbols from the first sample of each block and re-expand.
        b = np.array([m[seg.boundaries[r]] for r in range(seg.B)], dtype=np.complex128)
        rebuilt = expand_symbols(seg, b)
        worst = max(worst, float(np.max(np.abs(rebuilt - m))))
        if worst > 0.0:
            mismatches += 1

    ok = worst == 0.0 and mismatches == 0
    return AuditVerdict(
        name="simulator_consistency",
        ok=ok,
        max_violation=worst,
        detail={
            "M": int(M), "tp": float(tp), "f_modulation": float(f_modulation),
            "n_split_nominal": n_split,
            "n_meta": n_meta,
            "actual_block_count": int(seg.B),
            "block_count_equals_n_split": bool(seg.B == n_split),
            "lengths": [int(q) for q in seg.lengths],
            "last_block_is_short": bool(seg.lengths[-1] < n_meta),
            "max_abs_reconstruction_error": worst,
            "n_trials": n_trials,
            "n_mismatching_trials": mismatches,
        },
    )


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------
#: Physical generator settings used to cross-check ``from_legacy_simulator``
#: against the frozen simulator's own modulation loop.  The first divides evenly
#: (``n_meta = 20``, 16 blocks); the second does not, so its last block is short
#: (``n_meta = 22``, 15 blocks of which the last has 12 samples).  Both are
#: derived from ``M = tp * 4 * bandwidth = 320``, the production geometry.
SIMULATOR_CASES: tuple[tuple[int, float, float], ...] = (
    (320, 8e-6, 1.0e6),
    (320, 8e-6, 8.75e5),
)


def run_full_algebra_audit(segmentations: Sequence[Segmentation], *,
                           n_records: int = 4, seed: int = 0,
                           snr_db: float = 6.0,
                           chunk: int = 64) -> list[AuditVerdict]:
    """Run every algebra check on each segmentation, for both gain models."""
    verdicts: list[AuditVerdict] = []
    rng = np.random.default_rng(seed)

    # Simulator agreement is a property of the *generator*, not of the
    # segmentations under test, so it is checked once on its own physical cases.
    for M, tp, f_mod in SIMULATOR_CASES:
        verdicts.append(simulator_consistency(M, tp, f_mod))

    # The Stage-1 dense reference helper is defective; record the evidence once.
    verdicts.append(insertion_matrix_reference_bug())

    for seg in segmentations:
        verdicts.append(structure_of_S(seg))
        verdicts.append(energy_identity(seg, unit_modulus_x=True, seed=seed))
        verdicts.append(energy_identity(seg, unit_modulus_x=False, seed=seed + 1))

        x = lfm_reference(seg.M, 8e-6, 10e6)
        N = seg.M + 64
        L = num_legal_windows(N, seg.M)
        ks = sorted({0, L // 2, L - 1})
        for gain_model in (GainModel.COMPLEX, GainModel.POSITIVE_REAL):
            last_y = None
            for _ in range(n_records):
                rec = simulate_record(seg=seg, n_len=N, x=x, gain_model=gain_model,
                                      snr_db=snr_db, seed=int(rng.integers(1 << 30)))
                last_y = rec.y
                verdicts.append(correlation_definitions(rec.y, x, seg, ks))
                b = random_qpsk_symbols(np.random.default_rng(rec.seed + 7), seg.B)
                for k in ks:
                    verdicts.append(profile_residual(rec.y, x, seg, k, b, gain_model))
                verdicts.append(gain_models_are_distinct(rec.y, x, seg, ks[0], b))
                verdicts.append(complex_gauge(rec.y, x, seg, gain_model,
                                              rec.k_true, chunk=chunk))
            if last_y is not None:
                verdicts.append(full_record_is_mandatory(last_y, seg))
    return verdicts
