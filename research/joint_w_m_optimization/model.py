"""Forward model, geometry and record generation for the joint W-m study.

Model (PROPOSAL.md section 2.1)
------------------------------
Full received record of length ``N``:

    y = g * P_k X S b + w,        w ~ CN(0, sigma^2 I_N)

with

* ``k in {0, ..., L-1}``, ``L = N - M + 1`` the number of legal contiguous
  window starts;
* ``P_k in {0,1}^{N x M}`` the insertion matrix, ``(P_k)_{i,j} = 1`` iff
  ``i = k + j``.  Hence ``P_k^H y = y[k:k+M]`` and ``P_k^H P_k = I_M``;
* ``X = diag(x)`` with the known LFM reference ``x`` (length ``M``);
* ``S in {0,1}^{M x B}`` the block repetition matrix (see ``segmentation.py``);
* ``b in Q^B`` the unknown QPSK block symbols, ``Q = {1, j, -1, -j}``;
* ``g`` the unknown scalar gain.  Two *different* gain models are supported and
  must never be mixed in one table:

    ``GainModel.COMPLEX``         g in C     (random propagation phase),
    ``GainModel.POSITIVE_REAL``   g in R>=0  (the frozen production generator
                                              uses ``g = 10^(SNR_dB/20) > 0``).

Writing ``A_k = P_k X S`` the model is ``y = g A_k b + w``.  Nothing in this
module conditions on a particular ``B``, ``M`` or ``q_b``, and no default
production file is modified: the frozen ``simulation.py`` is only *reproduced*
numerically by ``lfm_reference`` / ``legacy_default_geometry`` /
``Segmentation.from_legacy_simulator`` so that research records can be compared
against it.

Conjugation convention
----------------------
All inner products follow the physics/matrix convention
``<u, v> = u^H v = sum conj(u_i) v_i`` (``np.vdot(u, v)``).  Gradients with
respect to a complex vector are Wirtinger gradients w.r.t. the conjugate
argument, ``d f / d z^*``; where they appear they are labelled explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

import numpy as np

from .segmentation import Segmentation, expand_symbols

__all__ = [
    "GainModel",
    "QPSK_ALPHABET",
    "QPSK_INDEX_OF",
    "SimulationRecord",
    "block_correlations",
    "block_correlations_at",
    "block_energies",
    "embed_window",
    "extract_window",
    "insertion_matrix",
    "legacy_default_geometry",
    "lfm_reference",
    "num_legal_windows",
    "pulse_design_matrix",
    "pulse_energy",
    "random_qpsk_symbols",
    "simulate_record",
]

#: QPSK alphabet in the canonical order used for *all* deterministic
#: tie-breaking: index 0 -> 1, 1 -> j, 2 -> -1, 3 -> -j.
QPSK_ALPHABET: np.ndarray = np.array([1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j], dtype=np.complex128)

#: Reverse lookup, exact for the four unit-modulus alphabet points.
QPSK_INDEX_OF = {complex(v): i for i, v in enumerate(QPSK_ALPHABET)}


class GainModel(str, Enum):
    """Which scalar-gain constraint the statistical model imposes."""

    COMPLEX = "complex"
    POSITIVE_REAL = "positive_real"


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------
def num_legal_windows(n_len: int, m_len: int) -> int:
    """``L = N - M + 1``; the number of legal contiguous window starts."""
    n_len, m_len = int(n_len), int(m_len)
    if m_len < 1 or n_len < m_len:
        raise ValueError("need 1 <= M <= N")
    return n_len - m_len + 1


def insertion_matrix(n_len: int, m_len: int, k: int) -> np.ndarray:
    """Dense ``P_k`` (``N x M``).  Reference/validation only -- never in a loop.

    ``(P_k)_{i,j} = 1`` iff ``i = k + j``, so ``P_k^H y = y[k:k+M]`` and
    ``P_k^H P_k = I_M``.

    Repaired in Stage 3B-R1 (roadmap section 2.4).  The original line was
    ``p[k:k + m_len, np.arange(m_len)] = 1.0``, which mixes a *slice* with a
    *single* advanced index.  NumPy then assigns the cross product of the two,
    filling the whole ``m_len x m_len`` block with ones instead of the ``m_len``
    paired diagonal entries: ``insertion_matrix(14, 9, 2).sum()`` returned 81
    rather than 9.  Two advanced indices of equal shape pair elementwise, which is
    what the definition requires.  The defect had no callers -- every dense
    reference path uses :func:`pulse_design_matrix` -- so no Stage 1-3A result
    depends on it; see ``stage3b_r1/reports/STAGE3B_R1_BUGFIX_REPORT.md`` for the
    before/after source hashes and the full call-path audit.
    """
    n_len, m_len, k = int(n_len), int(m_len), int(k)
    if m_len < 1:
        raise ValueError("m_len must be at least 1")
    if not 0 <= k <= n_len - m_len:
        raise ValueError(f"illegal window start k={k} for N={n_len}, M={m_len}")
    p = np.zeros((n_len, m_len), dtype=np.float64)
    idx = np.arange(m_len)
    p[k + idx, idx] = 1.0
    return p


def extract_window(y: np.ndarray, k: int, m_len: int) -> np.ndarray:
    """``P_k^H y`` -- the hard window extraction (a view, no copy)."""
    y = np.asarray(y)
    k, m_len = int(k), int(m_len)
    if not 0 <= k <= y.shape[0] - m_len:
        raise ValueError(f"illegal window start k={k}")
    return y[k:k + m_len]


def embed_window(v: np.ndarray, n_len: int, k: int) -> np.ndarray:
    """``P_k v`` -- place a length-``M`` vector at offset ``k`` in a length-``N`` record."""
    v = np.asarray(v, dtype=np.complex128)
    out = np.zeros(int(n_len), dtype=np.complex128)
    out[int(k):int(k) + v.size] = v
    return out


def pulse_design_matrix(x: np.ndarray, seg: Segmentation, n_len: int, k: int) -> np.ndarray:
    """Dense ``A_k = P_k X S`` of shape ``(N, B)``.  Reference/validation only."""
    x = np.asarray(x, dtype=np.complex128)
    if x.size != seg.M:
        raise ValueError("reference length must equal M")
    xs = x[:, None] * seg.matrix.astype(np.complex128)      # X S, shape (M, B)
    return embed_window_rows(xs, int(n_len), int(k))


def embed_window_rows(xs: np.ndarray, n_len: int, k: int) -> np.ndarray:
    """``P_k @ xs`` for a 2-D ``xs`` of shape ``(M, B)`` (dense reference form)."""
    xs = np.asarray(xs, dtype=np.complex128)
    out = np.zeros((int(n_len), xs.shape[1]), dtype=np.complex128)
    out[int(k):int(k) + xs.shape[0], :] = xs
    return out


def pulse_energy(x: np.ndarray) -> float:
    """``E_x = ||x||_2^2 = tr(S^H X^H X S)``.

    For any ``b`` with unit-modulus entries, ``b^H (S^H X^H X S) b = E_x``
    exactly, independently of the block lengths (see ``segmentation.py``).
    """
    x = np.asarray(x, dtype=np.complex128)
    return float(np.vdot(x, x).real)


def block_energies(x: np.ndarray, seg: Segmentation) -> np.ndarray:
    """Diagonal of ``S^H X^H X S``: per-block reference energy ``d_b``."""
    x = np.asarray(x, dtype=np.complex128)
    abs2 = np.abs(x) ** 2
    return seg.matrix.astype(np.float64).T @ abs2


def block_correlations(y: np.ndarray, x: np.ndarray, seg: Segmentation) -> np.ndarray:
    """All matched-filter block correlations ``c_k = S^H X^H P_k^H y``, shape ``(L, B)``.

    ``c_k[b] = sum_{i in block b} conj(x_i) y_{k+i}``.  Each block is one
    ``np.correlate(..., 'valid')`` call, i.e. a cross-correlation of ``y`` with
    the reference masked to that block.  Total cost ``O(L M)``, memory
    ``O(L B)``; no dense ``A_k`` and no copied sliding-window matrix is built.
    """
    y = np.asarray(y, dtype=np.complex128)
    x = np.asarray(x, dtype=np.complex128)
    if x.size != seg.M:
        raise ValueError("reference length must equal M")
    n_len = y.size
    L = num_legal_windows(n_len, seg.M)
    out = np.empty((L, seg.B), dtype=np.complex128)
    matrix = seg.matrix.astype(np.float64)
    for b in range(seg.B):
        mask = matrix[:, b]
        # np.correlate(a, v, 'valid')[k] = sum_n a[k+n] * conj(v[n]), so the
        # reference must be passed *un*conjugated to obtain sum conj(x_n) y_{k+n}.
        out[:, b] = np.correlate(y, x * mask, mode="valid")
    return out


def block_correlations_at(y: np.ndarray, x: np.ndarray, seg: Segmentation, k: int) -> np.ndarray:
    """``c_k`` for a single window start (``S^H X^H P_k^H y``), shape ``(B,)``."""
    x = np.asarray(x, dtype=np.complex128)
    window = extract_window(y, k, seg.M)
    dechirped = np.conj(x) * window
    return seg.matrix.astype(np.float64).T @ dechirped


# ----------------------------------------------------------------------
# Reference waveform and record generation
# ----------------------------------------------------------------------
def lfm_reference(m_len: int, pulse_duration_s: float, bandwidth_hz: float) -> np.ndarray:
    """Unit-magnitude baseband LFM, identical in form to ``simulation.py``.

    ``mu = B/T_p``, ``t0 = arange(M)/M * T_p``, ``x = exp(1j*pi*mu*t0^2)``.
    ``|x_i| = 1`` for all ``i``, hence ``E_x = M`` and ``X^H X = I_M``.
    """
    m_len = int(m_len)
    if m_len < 1:
        raise ValueError("M must be >= 1")
    if pulse_duration_s <= 0 or bandwidth_hz <= 0:
        raise ValueError("pulse duration and bandwidth must be positive")
    mu = bandwidth_hz / pulse_duration_s
    t0 = np.arange(m_len, dtype=np.float64) / m_len * pulse_duration_s
    return np.exp(1j * np.pi * mu * t0 ** 2)


def legacy_default_geometry(
    pulse_duration_s: float = 8e-6,
    bandwidth_hz: float = 10e6,
    prt_s: float = 80e-6,
) -> dict:
    """``(M, N, fs)`` implied by the frozen production configuration.

    Reproduces ``simulation.py``: ``fs = 4*B``, ``ts = 1/fs``, ``M = fix(T_p/ts)``,
    ``N = fix(PRT/ts)``.  Used only to document the default special case; the
    research model treats ``M``/``N``/``fs`` as free configuration.
    """
    fs = 4.0 * bandwidth_hz
    ts = 1.0 / fs
    return {
        "fs": fs,
        "ts": ts,
        "M": int(np.fix(pulse_duration_s / ts)),
        "N": int(np.fix(prt_s / ts)),
    }


def random_qpsk_symbols(rng: np.random.Generator, n_blocks: int) -> np.ndarray:
    """i.i.d. uniform draw from ``Q`` -- the ML main model's true prior."""
    idx = rng.integers(0, QPSK_ALPHABET.size, size=int(n_blocks))
    return QPSK_ALPHABET[idx]


@dataclass
class SimulationRecord:
    """One synthetic full-record observation plus its complete provenance."""

    y: np.ndarray
    x: np.ndarray
    seg: Segmentation
    N: int
    M: int
    L: int
    k_true: int
    b_true: np.ndarray
    g_true: complex
    gain_model: GainModel
    snr_db: float
    sigma: float
    seed: int
    doppler_hz: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def m_true(self) -> np.ndarray:
        return expand_symbols(self.seg, self.b_true)

    @property
    def y_clean(self) -> np.ndarray:
        """Noiseless observation mean ``g * P_k X S b``."""
        return self.g_true * embed_window(self.x * self.m_true, self.N, self.k_true)

    @property
    def noise(self) -> np.ndarray:
        """The realised additive noise ``w = y - g P_k X S b``."""
        return self.y - self.y_clean


def simulate_record(
    *,
    seg: Segmentation,
    n_len: int,
    x: np.ndarray,
    gain_model: GainModel,
    snr_db: float,
    seed: int,
    sigma: float = 1.0,
    k_true: Optional[int] = None,
    b_true: Optional[Sequence[complex]] = None,
    doppler_hz: float = 0.0,
) -> SimulationRecord:
    """Generate one research record under the full-record model.

    Noise convention matches the frozen generator: ``sigma * (n_r + j n_i)/sqrt(2)``
    with ``n_r, n_i ~ N(0,1)``, i.e. ``w ~ CN(0, sigma^2 I_N)``.  The gain is

        COMPLEX:        g = sigma * 10^(SNR_dB/20) * exp(j*theta),  theta ~ U[0, 2*pi)
        POSITIVE_REAL:  g = sigma * 10^(SNR_dB/20)                (> 0)

    so that, because ``|x_i| = |m_i| = 1``, the per-sample signal power is
    ``|g|^2`` and ``SNR_dB = 10 log10(|g|^2 / sigma^2)`` in both models.

    ``doppler_hz`` must stay ``0``: Doppler is deferred work.
    """
    if doppler_hz:
        raise NotImplementedError("in-pulse Doppler is explicitly deferred work")
    x = np.asarray(x, dtype=np.complex128)
    if x.size != seg.M:
        raise ValueError("reference length must equal M")
    n_len = int(n_len)
    L = num_legal_windows(n_len, seg.M)
    rng = np.random.default_rng(int(seed))

    k = int(rng.integers(0, L)) if k_true is None else int(k_true)
    if not 0 <= k <= L - 1:
        raise ValueError(f"k_true={k} outside the legal window range [0, {L - 1}]")
    b = random_qpsk_symbols(rng, seg.B) if b_true is None else np.asarray(b_true, dtype=np.complex128)
    if b.size != seg.B:
        raise ValueError("b_true must have exactly B entries")

    amplitude = float(sigma) * float(10.0 ** (snr_db / 20.0))
    if gain_model is GainModel.COMPLEX:
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        g = complex(amplitude * np.exp(1j * theta))
    elif gain_model is GainModel.POSITIVE_REAL:
        g = complex(amplitude)
    else:  # pragma: no cover - guarded by the enum
        raise ValueError(f"unknown gain model {gain_model!r}")

    noise = sigma * (rng.normal(size=n_len) + 1j * rng.normal(size=n_len)) / np.sqrt(2.0)
    mean = embed_window(x * expand_symbols(seg, b), n_len, k)
    y = g * mean + noise

    return SimulationRecord(
        y=y,
        x=x,
        seg=seg,
        N=n_len,
        M=seg.M,
        L=L,
        k_true=k,
        b_true=b,
        g_true=g,
        gain_model=GainModel(gain_model),
        snr_db=float(snr_db),
        sigma=float(sigma),
        seed=int(seed),
        doppler_hz=0.0,
        extra={"amplitude": amplitude},
    )
