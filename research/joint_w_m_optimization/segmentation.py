"""General piecewise-constant segmentation of a pulse into QPSK modulation blocks.

Mathematical content
--------------------
The research model does **not** fix the number of modulation blocks nor the
number of samples per block.  Let

    M : number of pulse samples,
    B : number of modulation blocks,
    q_b : number of samples in block b,   sum_b q_b = M,
    0 = n_0 < n_1 < ... < n_B = M : block boundaries,   q_b = n_b - n_{b-1}.

The *segmentation matrix* is the binary repetition matrix

    S in {0,1}^{M x B},   S[i, b] = 1  iff  n_b <= i < n_{b+1}.

Every row of ``S`` contains exactly one ``1`` (``S 1_B = 1_M``) and every column
is the indicator of one *contiguous* sample interval.  A piecewise-constant
QPSK modulation is

    m = S b,      b in Q^B,      Q = {1, j, -1, -j}.

Because the column supports of ``S`` are pairwise disjoint, for any diagonal
``X = diag(x)``

    S^H X^H X S = diag( sum_{i in block b} |x_i|^2 )

is diagonal, and for any ``b`` with ``|b_r| = 1``

    b^H (S^H X^H X S) b = sum_b |b_r|^2 * d_r ... = sum_b d_b = ||x||_2^2 = E_x,

i.e. the quadratic form equals the *total* pulse energy and is independent of
both ``b`` and of the individual block lengths.  This identity is what makes the
profile-likelihood denominator constant; it does **not** require equal blocks.

Sampling-rate behaviour
-----------------------
If each block has physical duration ``T_s`` and the sampling frequency is
``F_s``, then ``q_b ~ T_s F_s`` changes with ``F_s`` while the physical block
count ``B ~ T_p / T_s`` does not.  ``from_timing`` therefore rebuilds both
``M`` and ``S`` from ``(T_p, T_s, F_s)``.  No fixed integer ratio between
``B``, ``M`` and ``q_b`` is ever assumed, and the last block is kept even when
it is shorter than a full block (samples are never dropped).

Scope
-----
Stage 1 treats the boundaries as *known experimental configuration*.  Blind
estimation of the boundaries is explicitly out of scope.

This module contains no hard-coded block count and no hard-coded samples-per
-block: every quantity is derived from the arguments.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import numpy as np

__all__ = [
    "Segmentation",
    "segmentation_matrix",
    "block_difference_operator",
    "difference_operator",
    "expand_symbols",
    "validate_segmentation",
]


def _as_int_tuple(values: Sequence[int]) -> tuple[int, ...]:
    out = []
    for v in values:
        iv = int(v)
        if iv != float(v):
            raise ValueError(f"segmentation boundaries must be integers, got {v!r}")
        out.append(iv)
    return tuple(out)


@lru_cache(maxsize=256)
def segmentation_matrix(boundaries: tuple[int, ...]) -> np.ndarray:
    """Return the dense ``M x B`` repetition matrix for the given boundaries.

    ``S[i, b] = 1`` iff ``boundaries[b] <= i < boundaries[b+1]``.  Cached
    because the same configuration is reused across Monte-Carlo records; the
    returned array must be treated as read-only.
    """
    n_blocks = len(boundaries) - 1
    if n_blocks < 1:
        raise ValueError("boundaries must contain at least two entries")
    if boundaries[0] != 0:
        raise ValueError("boundaries must start at 0")
    m_len = boundaries[-1]
    matrix = np.zeros((m_len, n_blocks), dtype=np.float64)
    for b in range(n_blocks):
        lo, hi = boundaries[b], boundaries[b + 1]
        if hi < lo:
            raise ValueError("boundaries must be non-decreasing")
        matrix[lo:hi, b] = 1.0
    matrix.flags.writeable = False
    return matrix


@dataclass(frozen=True)
class Segmentation:
    """Immutable description of a piecewise-constant block structure."""

    boundaries: tuple[int, ...]

    def __post_init__(self) -> None:
        bounds = _as_int_tuple(self.boundaries)
        object.__setattr__(self, "boundaries", bounds)
        if len(bounds) < 2:
            raise ValueError("need at least one block, i.e. two boundaries")
        if bounds[0] != 0:
            raise ValueError("first boundary must be 0")
        if any(bounds[i + 1] < bounds[i] for i in range(len(bounds) - 1)):
            raise ValueError("boundaries must be non-decreasing")
        if bounds[-1] < 1:
            raise ValueError("pulse length M must be at least 1")

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------
    @property
    def M(self) -> int:
        """Pulse length (number of samples inside one pulse)."""
        return self.boundaries[-1]

    @property
    def B(self) -> int:
        """Number of modulation blocks."""
        return len(self.boundaries) - 1

    @property
    def lengths(self) -> tuple[int, ...]:
        """``q_b = n_{b+1} - n_b`` for every block."""
        return tuple(
            self.boundaries[i + 1] - self.boundaries[i] for i in range(self.B)
        )

    @property
    def matrix(self) -> np.ndarray:
        """The ``M x B`` repetition matrix ``S`` (read-only, cached)."""
        return segmentation_matrix(self.boundaries)

    @property
    def is_uniform(self) -> bool:
        q = self.lengths
        return len(set(q)) <= 1

    def block_of(self, sample_index: int) -> int:
        """Return the block index owning ``sample_index`` (0-based)."""
        if not 0 <= sample_index < self.M:
            raise IndexError("sample index outside the pulse")
        return int(np.searchsorted(np.asarray(self.boundaries[1:]), sample_index, side="right"))

    def expand(self, symbols: np.ndarray) -> np.ndarray:
        """Return ``m = S b`` (length ``M``) for block symbols ``b``."""
        return expand_symbols(self, symbols)

    # ------------------------------------------------------------------
    # Constructors -- none of them hard-codes a block count or block length
    # ------------------------------------------------------------------
    @staticmethod
    def from_boundaries(boundaries: Sequence[int]) -> "Segmentation":
        return Segmentation(tuple(boundaries))

    @staticmethod
    def from_lengths(lengths: Sequence[int]) -> "Segmentation":
        """Build ``S`` from explicit block lengths ``q_b`` (equal or not)."""
        qs = _as_int_tuple(lengths)
        if len(qs) == 0:
            raise ValueError("need at least one block length")
        if any(q < 1 for q in qs):
            raise ValueError("every block must contain at least one sample")
        bounds = [0]
        for q in qs:
            bounds.append(bounds[-1] + q)
        return Segmentation(tuple(bounds))

    @staticmethod
    def from_uniform(m_len: int, n_blocks: int) -> "Segmentation":
        """Split ``m_len`` samples into ``n_blocks`` blocks as evenly as possible.

        Earlier blocks absorb the remainder, so ``max(q) - min(q) <= 1`` and
        ``sum(q) == m_len`` holds exactly for any ``(M, B)`` pair, including
        pairs without an integer ratio.
        """
        m_len, n_blocks = int(m_len), int(n_blocks)
        if m_len < 1:
            raise ValueError("M must be >= 1")
        if n_blocks < 1:
            raise ValueError("B must be >= 1")
        if n_blocks > m_len:
            raise ValueError("B must be <= M (every block needs one sample)")
        base, extra = divmod(m_len, n_blocks)
        lengths = [base + 1] * extra + [base] * (n_blocks - extra)
        return Segmentation.from_lengths(lengths)

    @staticmethod
    def from_timing(
        pulse_duration_s: float,
        segment_duration_s: float,
        fs_hz: float,
    ) -> "Segmentation":
        """Rebuild ``M`` and ``S`` from physical timing and the sampling rate.

        ``M = fix(T_p * F_s)``; the nominal samples per block are
        ``fix(T_s * F_s)`` and block boundaries are placed at its multiples.  A
        trailing partial block is kept as a shorter last block instead of
        dropping samples.  Changing ``F_s`` changes ``M`` and the ``q_b`` but
        leaves the physical block durations untouched.
        """
        if pulse_duration_s <= 0 or segment_duration_s <= 0 or fs_hz <= 0:
            raise ValueError("durations and sampling rate must be positive")
        m_len = int(np.fix(pulse_duration_s * fs_hz))
        if m_len < 1:
            raise ValueError("pulse too short for the given sampling rate")
        nominal = max(1, int(np.fix(segment_duration_s * fs_hz)))
        bounds = [0]
        while bounds[-1] + nominal < m_len:
            bounds.append(bounds[-1] + nominal)
        bounds.append(m_len)
        return Segmentation(tuple(bounds))

    @staticmethod
    def from_legacy_simulator(
        m_len: int,
        pulse_duration_s: float,
        modulation_frequency_hz: float,
    ) -> "Segmentation":
        """Reproduce the block structure implied by ``simulation.py``.

        The production generator uses ``n_split = max(1, int(2*T_p*f_mod))`` and
        ``n_meta = max(1, int(M / n_split))``, then switches the phase whenever
        ``i % n_meta == 0``.  Consequently the *actual* block count is
        ``ceil(M / n_meta)``, which equals ``n_split`` only when ``n_meta``
        divides ``M``; otherwise the last block is shorter.  This helper exists
        so the research model can be cross-checked against the frozen generator
        without modifying it.
        """
        n_split = max(1, int(2 * pulse_duration_s * modulation_frequency_hz))
        n_meta = max(1, int(m_len) // n_split)
        bounds = list(range(0, int(m_len), n_meta))
        if bounds[-1] != m_len:
            bounds.append(int(m_len))
        return Segmentation(tuple(bounds))


def expand_symbols(seg: Segmentation, symbols: np.ndarray) -> np.ndarray:
    """Return ``m = S b`` for block symbols ``b`` (any complex values)."""
    symbols = np.asarray(symbols, dtype=np.complex128).ravel()
    if symbols.size != seg.B:
        raise ValueError(f"expected {seg.B} block symbols, got {symbols.size}")
    return seg.matrix.astype(np.complex128) @ symbols


def difference_operator(n: int) -> np.ndarray:
    """Unnormalised first-difference operator ``D`` of shape ``(n-1, n)``.

    ``(D v)_i = v_{i+1} - v_i``.  No division by the sampling interval is
    performed: a sampling-interval-normalised continuous-time derivative
    regulariser would carry its own ``F_s`` scaling and must not reuse the same
    penalty weight (see PROPOSAL.md section 5.2).
    """
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1")
    d = np.zeros((max(0, n - 1), n), dtype=np.float64)
    for i in range(n - 1):
        d[i, i] = -1.0
        d[i, i + 1] = 1.0
    return d


def block_difference_operator(n_blocks: int) -> np.ndarray:
    """``D_b`` acting on block symbols; ``||D_b b||^2 = sum_r |b_{r+1}-b_r|^2``."""
    return difference_operator(n_blocks)


def validate_segmentation(seg: Segmentation, *, min_block_length: int = 1) -> dict:
    """Check the structural invariants of ``S`` and return them as a dict.

    Verified properties:

    * ``S 1_B = 1_M`` (each sample belongs to exactly one block);
    * every column support is a single contiguous integer interval;
    * column supports are pairwise disjoint and cover ``{0,...,M-1}``;
    * ``sum_b q_b = M``;
    * ``q_b >= min_block_length``.
    """
    matrix = seg.matrix
    lengths = np.asarray(seg.lengths)
    row_sums = matrix.sum(axis=1)
    col_sums = matrix.sum(axis=0)
    contiguous = []
    for b in range(seg.B):
        support = np.flatnonzero(matrix[:, b])
        if support.size == 0:
            contiguous.append(False)
            continue
        contiguous.append(
            bool(support.size == support[-1] - support[0] + 1)
        )
    report = {
        "M": int(seg.M),
        "B": int(seg.B),
        "lengths": [int(q) for q in lengths],
        "sum_lengths_equals_M": bool(int(lengths.sum()) == int(seg.M)),
        "row_sums_all_one": bool(np.all(row_sums == 1.0)),
        "column_sums_match_lengths": bool(np.all(col_sums == lengths)),
        "columns_contiguous": bool(all(contiguous)),
        "min_block_length_ok": bool(np.all(lengths >= min_block_length)),
        "S_binary": bool(np.all((matrix == 0.0) | (matrix == 1.0))),
        "is_uniform": bool(seg.is_uniform),
    }
    report["valid"] = bool(
        report["sum_lengths_equals_M"]
        and report["row_sums_all_one"]
        and report["column_sums_match_lengths"]
        and report["columns_contiguous"]
        and report["min_block_length_ok"]
        and report["S_binary"]
    )
    if not report["valid"]:
        raise ValueError(f"invalid segmentation: {report}")
    return report
