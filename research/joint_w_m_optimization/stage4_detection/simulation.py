"""Stage 4A: H0 / H1 record generators for the noncooperative detection problem.

The separation that matters
---------------------------
The generator may use a piecewise-constant QPSK sequence with random boundaries, random
segment count and random hold times -- that is the physical scenario.  The **receiver**
gets only ``y``, ``x`` and the alphabet.  The true segmentation is returned in a separate
``truth`` object marked ``evaluation_only`` and is never passed to the GLRT or to B1.

This is enforced structurally rather than by convention: :func:`h1_record` returns
``(y, x, truth)`` and the detection entry point :func:`stage4_detection.glrt.glrt_detect`
accepts only ``y`` and ``x`` -- it has no segmentation parameter at all, so there is no
argument through which the truth could leak.

H1 coverage required by the plan (section 5.1)
---------------------------------------------
* several uniform hold times;
* non-uniform and random hold times;
* different numbers of actual state changes;
* adjacent control segments that happen to pick the same state (an internal control
  event that is **not observable** in the echo, and must not be counted as a recoverable
  phase transition);
* samplewise independent QPSK as the most general stress case.

The delay is drawn uniformly from **all** legal windows, not from a narrow range prior.
The gain is complex with a random common phase.  H0 and H1 use independent, reproducible
seeds derived from a sha256 of the cell identity -- never ``hash(str)``, which Python
randomises per process.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

import numpy as np

from ..model import QPSK_ALPHABET, GainModel, lfm_reference, num_legal_windows, simulate_record
from ..segmentation import Segmentation

__all__ = [
    "H1Truth",
    "SEGMENTATION_MODES",
    "h0_record",
    "h1_record",
    "random_segmentation",
    "seed_for",
]

#: The segmentation modes the generator supports.  None of them is a fixed 16-segment
#: assumption; ``samplewise`` is the most general and is the stress case.
SEGMENTATION_MODES = (
    "uniform_short",       # hold time 2
    "uniform_medium",      # hold time 4
    "uniform_long",        # hold time 8
    "nonuniform",          # random hold times in 1..8
    "random_blocks",       # random number of blocks, random lengths
    "samplewise",          # every sample independent -- B = M
)


def seed_for(*parts) -> int:
    """Deterministic seed from a cell identity.  Never ``hash(str)``."""
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:8], 16) % (2 ** 31)


def random_segmentation(M: int, mode: str, rng: np.random.Generator) -> Segmentation:
    """A random legal segmentation of ``M`` samples, for the **generator** only."""
    if mode == "samplewise":
        return Segmentation.from_lengths([1] * M)
    if mode == "uniform_short":
        q = 2
    elif mode == "uniform_medium":
        q = 4
    elif mode == "uniform_long":
        q = 8
    elif mode in ("nonuniform", "random_blocks"):
        lengths = []
        remaining = M
        while remaining > 0:
            hi = min(8, remaining)
            q = int(rng.integers(1, hi + 1))
            lengths.append(q)
            remaining -= q
        return Segmentation.from_lengths(lengths)
    else:
        raise ValueError(f"unknown segmentation mode {mode!r}")
    lengths = []
    remaining = M
    while remaining > 0:
        take = min(q, remaining)
        lengths.append(take)
        remaining -= take
    return Segmentation.from_lengths(lengths)


@dataclass
class H1Truth:
    """Generator-side truth.  ``evaluation_only`` -- never an input to the receiver."""

    evaluation_only: bool = True
    k_true: int = 0
    g_true: complex = 0j
    snr_db: float = 0.0
    sigma2: float = 1.0
    seed: int = 0
    M: int = 0
    N: int = 0
    L: int = 0
    #: The expanded samplewise sequence the echo actually carries.  This is what the
    #: oracle baseline uses and what recovery metrics compare against (gauge-aligned).
    m_true_samplewise: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.complex128))
    #: The generator's segmentation and per-block states.  For evaluating observable
    #: transition recovery only; the receiver never sees it.
    true_lengths: tuple = ()
    true_block_states: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.complex128))
    segmentation_mode: str = ""
    #: Number of *observable* phase transitions: adjacent blocks with different states.
    #: Adjacent blocks that happen to share a state are an unobservable control event.
    n_observable_transitions: int = 0
    n_control_segments: int = 0

    def as_dict(self) -> dict:
        return {
            "evaluation_only": True,
            "k_true": int(self.k_true), "g_true": [self.g_true.real, self.g_true.imag],
            "snr_db": float(self.snr_db), "sigma2": float(self.sigma2),
            "seed": int(self.seed), "M": int(self.M), "N": int(self.N), "L": int(self.L),
            "segmentation_mode": self.segmentation_mode,
            "true_lengths": list(self.true_lengths),
            "n_control_segments": int(self.n_control_segments),
            "n_observable_transitions": int(self.n_observable_transitions),
            "m_true_samplewise": [[complex(z).real, complex(z).imag]
                                  for z in self.m_true_samplewise],
        }


def h0_record(N: int, *, sigma2: float = 1.0, seed: int = 0) -> tuple:
    """``y = w`` with ``w ~ CN(0, sigma^2 I_N)``: real and imag each ``N(0, sigma^2/2)``.

    Returns ``(y, info)``.  The convention is stated because a factor-of-two error here
    shifts every calibrated threshold by 3 dB.
    """
    if N < 1:
        raise ValueError("N must be positive")
    if not (sigma2 > 0) or not np.isfinite(sigma2):
        raise ValueError("sigma^2 must be positive and finite")
    rng = np.random.default_rng(seed)
    s = np.sqrt(sigma2 / 2.0)
    y = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * s
    return y, {"hypothesis": "H0", "N": int(N), "sigma2": float(sigma2),
               "seed": int(seed), "noise_convention": "E|w_i|^2 = sigma^2"}


def h1_record(M: int, N: int, *, snr_db: float, sigma2: float = 1.0,
              mode: str = "nonuniform", seed: int = 0,
              k_true: Optional[int] = None) -> tuple:
    """``y = g P_k X m + w`` with random segmentation, states, delay and gain phase.

    Returns ``(y, x, truth)``.  ``truth`` is marked ``evaluation_only``; the receiver is
    given ``y`` and ``x`` and nothing else.

    The delay is uniform over all ``L = N - M + 1`` legal windows unless ``k_true`` is
    supplied explicitly (used by the boundary tests).
    """
    if N < M:
        raise ValueError("N must be at least M")
    if mode not in SEGMENTATION_MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {SEGMENTATION_MODES}")
    rng = np.random.default_rng(seed)
    seg = random_segmentation(M, mode, rng)
    # per-block QPSK states, drawn independently -- adjacent blocks MAY coincide, which
    # is the unobservable-control-event case the plan requires us to cover
    b = np.array([QPSK_ALPHABET[int(rng.integers(0, 4))] for _ in range(seg.B)],
                 dtype=np.complex128)
    m = np.repeat(b, np.asarray(seg.lengths))       # expand to samplewise
    L = num_legal_windows(N, M)
    k = int(rng.integers(0, L)) if k_true is None else int(k_true)
    if not 0 <= k < L:
        raise ValueError(f"k_true={k} outside the legal range 0..{L - 1}")
    x = lfm_reference(M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=N, x=x, gain_model=GainModel.COMPLEX,
                          snr_db=float(snr_db), seed=int(seed), sigma=float(np.sqrt(sigma2)),
                          k_true=k, b_true=b)
    n_obs = int(np.count_nonzero(b[1:] != b[:-1]))
    truth = H1Truth(
        k_true=k, g_true=complex(rec.g_true), snr_db=float(snr_db), sigma2=float(sigma2),
        seed=int(seed), M=M, N=N, L=L, m_true_samplewise=m,
        true_lengths=tuple(int(v) for v in seg.lengths), true_block_states=b,
        segmentation_mode=mode, n_observable_transitions=n_obs,
        n_control_segments=int(seg.B))
    return rec.y, x, truth
