"""Stage 4A-R1: H0 / H1 generators with genuinely independent random substreams.

The defect this module fixes
----------------------------
Stage 4A's ``h1_record`` drew the segmentation, the QPSK states and the delay from
``rng = np.random.default_rng(seed)``, then called ``simulate_record(..., seed=seed)``.
``simulate_record`` internally does ``rng = np.random.default_rng(int(seed))`` -- the
**same seed, a fresh generator**.  Because ``k_true`` and ``b_true`` were passed in, it
skipped its own delay/state draws, so its first consumed values were the gain phase
``uniform(0, 2*pi)`` and then the two noise vectors.

Those therefore came from the *same PCG64 stream, read from position 0*, that had already
produced the segmentation and state draws.  The gain phase and the noise were not
independent of the modulation structure: they were a deterministic function of the same
underlying bits.  That is a random-stream reuse defect, not a cosmetic one.

The fix
-------
One ``SeedSequence`` root per record, ``spawn(5)`` into named children, one generator per
random quantity:

    segmentation -> block boundaries / hold times
    state        -> per-block QPSK states
    delay        -> the target delay k
    gain         -> the common propagation phase theta
    noise        -> the AWGN real and imaginary parts

``simulate_record`` is **not called at all**; ``y = g P_k X m + w`` is constructed directly
here, so there is no second place where a seed could re-initialise a stream.

What is and is not claimed
--------------------------
``SeedSequence.spawn`` is NumPy's standard reproducible scheme for deriving independent
child streams, and the spawn keys are recorded so any record can be regenerated exactly.
**Finite tests cannot mathematically prove the streams independent.**  What is verified
here is reproducibility, distinct spawn keys, and that each quantity is drawn from its
own generator; the independence is a property of the SeedSequence construction, not an
empirical conclusion.

The second defect: nonuniform == random_blocks
----------------------------------------------
Stage 4A's ``nonuniform`` and ``random_blocks`` ran the *same* sequential algorithm, so
the six "different" modes were really five.  Here they are genuinely different:

* ``nonuniform``: sequential hold lengths i.i.d. uniform on {1..8}, last one truncated to
  cover M.  Short blocks dominate; B concentrates near M/4.5.
* ``random_blocks``: draw B uniform on {1..M}, then choose B-1 distinct boundaries
  uniformly from the M-1 internal positions.  Given B this is uniform over all
  compositions of M into B positive parts, and B itself is uniform -- so B=1 and B=M both
  occur with probability 1/M, which ``nonuniform`` cannot produce for M > 8.

Receiver isolation
------------------
Truth (segmentation, block states, delay, gain) lives in ``H1Truth`` marked
``evaluation_only``.  The receiver gets ``y`` and ``x`` only; ``glrt_detect`` in this
package has no segmentation parameter, so the truth cannot leak in through an argument.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from ..model import QPSK_ALPHABET, lfm_reference, num_legal_windows
from ..segmentation import Segmentation

__all__ = [
    "GENERATOR_NAME",
    "H0Record",
    "H1Truth",
    "SEGMENTATION_MODES",
    "STREAM_NAMES",
    "StreamProvenance",
    "h0_record",
    "h1_record",
    "random_segmentation",
    "seed_for",
    "spawn_streams",
]

#: The five independent substreams, in spawn order.  Order is part of the contract: the
#: spawn key of a name is its index here, so changing the order changes every record.
STREAM_NAMES = ("segmentation", "state", "delay", "gain", "noise")
GENERATOR_NAME = "PCG64"          # np.random.default_rng's default bit generator

SEGMENTATION_MODES = (
    "uniform_short",       # hold time 2
    "uniform_medium",      # hold time 4
    "uniform_long",        # hold time 8
    "nonuniform",          # sequential i.i.d. hold lengths in 1..8
    "random_blocks",       # B ~ U{1..M}, then B-1 uniform distinct internal boundaries
    "samplewise",          # every sample independent, B = M
)


def seed_for(*parts) -> int:
    """Deterministic root seed from a cell identity.  Never ``hash(str)``."""
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:8], 16) % (2 ** 31)


@dataclass(frozen=True)
class StreamProvenance:
    """Everything needed to regenerate one substream exactly."""

    name: str
    spawn_key: tuple
    entropy: int
    bit_generator: str
    pool_size: int
    n_children_spawned: int

    def as_dict(self) -> dict:
        return {"name": self.name, "spawn_key": list(self.spawn_key),
                "entropy": int(self.entropy), "bit_generator": self.bit_generator,
                "pool_size": int(self.pool_size),
                "n_children_spawned": int(self.n_children_spawned)}


def spawn_streams(root_seed: int) -> tuple:
    """``(generators, provenance, root_info)`` from one ``SeedSequence`` root.

    Each of the five quantities gets its own child.  The children's spawn keys are
    ``(0,), (1,), (2,), (3,), (4,)`` -- distinct by construction, and recorded.
    """
    root = np.random.SeedSequence(int(root_seed))
    children = root.spawn(len(STREAM_NAMES))
    gens, prov = {}, []
    for name, ss in zip(STREAM_NAMES, children):
        rng = np.random.default_rng(ss)
        gens[name] = rng
        prov.append(StreamProvenance(
            name=name, spawn_key=tuple(int(v) for v in ss.spawn_key),
            entropy=int(ss.entropy), bit_generator=type(rng.bit_generator).__name__,
            pool_size=int(ss.pool_size), n_children_spawned=int(ss.n_children_spawned)))
    root_info = {"entropy": int(root.entropy), "spawn_key": list(root.spawn_key),
                 "pool_size": int(root.pool_size),
                 "n_children_spawned": int(root.n_children_spawned),
                 "bit_generator": GENERATOR_NAME,
                 "scheme": "np.random.SeedSequence(root).spawn(5), one Generator per child"}
    return gens, prov, root_info


def random_segmentation(M: int, mode: str, rng: np.random.Generator) -> Segmentation:
    """A random legal segmentation of ``M`` samples, for the **generator** only."""
    M = int(M)
    if M < 1:
        raise ValueError("M must be positive")
    if mode == "samplewise":
        return Segmentation.from_lengths([1] * M)
    if mode in ("uniform_short", "uniform_medium", "uniform_long"):
        q = {"uniform_short": 2, "uniform_medium": 4, "uniform_long": 8}[mode]
        lengths, remaining = [], M
        while remaining > 0:
            take = min(q, remaining)
            lengths.append(take)
            remaining -= take
        return Segmentation.from_lengths(lengths)
    if mode == "nonuniform":
        # sequential i.i.d. hold lengths in 1..8, last truncated to cover M
        lengths, remaining = [], M
        while remaining > 0:
            hi = min(8, remaining)
            q = int(rng.integers(1, hi + 1))
            lengths.append(q)
            remaining -= q
        return Segmentation.from_lengths(lengths)
    if mode == "random_blocks":
        # B uniform on {1..M}; then B-1 distinct boundaries uniform over the M-1 internal
        # positions.  Given B this is uniform over all compositions of M into B parts.
        B = int(rng.integers(1, M + 1))
        if B == 1:
            return Segmentation.from_lengths([M])
        internal = np.arange(1, M, dtype=np.int64)
        cuts = np.sort(rng.choice(internal, size=B - 1, replace=False))
        bounds = [0] + [int(v) for v in cuts] + [M]
        return Segmentation.from_boundaries(bounds)
    raise ValueError(f"unknown segmentation mode {mode!r}; choose from {SEGMENTATION_MODES}")


def _draw_block_states(rng: np.random.Generator, B: int) -> np.ndarray:
    """i.i.d. uniform QPSK per block.  Adjacent blocks MAY coincide -- that is the
    unobservable-control-event case, and it is deliberately not excluded."""
    return QPSK_ALPHABET[rng.integers(0, QPSK_ALPHABET.size, size=int(B))]


def _awgn(rng: np.random.Generator, N: int, sigma2: float) -> np.ndarray:
    """``w ~ CN(0, sigma^2 I_N)``: real and imag each ``N(0, sigma^2/2)``.

    So ``E|w_i|^2 = sigma^2``.  Stating the convention matters: a factor-of-two error
    shifts every calibrated threshold by 3 dB.
    """
    s = math.sqrt(float(sigma2) / 2.0)
    return s * (rng.standard_normal(N) + 1j * rng.standard_normal(N))


@dataclass
class H1Truth:
    """Generator-side truth.  ``evaluation_only`` -- never an input to the receiver."""

    evaluation_only: bool = True
    k_true: int = 0
    g_true: complex = 0j
    gain_phase_rad: float = 0.0
    gain_amplitude: float = 0.0
    snr_db: float = 0.0
    sigma2: float = 1.0
    seed: int = 0
    M: int = 0
    N: int = 0
    L: int = 0
    m_true_samplewise: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.complex128))
    true_lengths: tuple = ()
    true_block_states: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.complex128))
    segmentation_mode: str = ""
    n_observable_transitions: int = 0
    n_control_segments: int = 0
    streams: tuple = ()
    root_seed_sequence: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "evaluation_only": True,
            "k_true": int(self.k_true), "g_true": [self.g_true.real, self.g_true.imag],
            "gain_phase_rad": float(self.gain_phase_rad),
            "gain_amplitude": float(self.gain_amplitude),
            "snr_db": float(self.snr_db), "sigma2": float(self.sigma2),
            "seed": int(self.seed), "M": int(self.M), "N": int(self.N), "L": int(self.L),
            "segmentation_mode": self.segmentation_mode,
            "true_lengths": list(self.true_lengths),
            "n_control_segments": int(self.n_control_segments),
            "n_observable_transitions": int(self.n_observable_transitions),
            "m_true_samplewise": [[complex(z).real, complex(z).imag]
                                  for z in self.m_true_samplewise],
            "streams": [s.as_dict() for s in self.streams],
            "root_seed_sequence": self.root_seed_sequence,
        }


@dataclass
class H0Record:
    """H0 noise plus the genie side-information, drawn from the H1 QPSK prior.

    Under H0 there is no true target sequence.  The genie-aided detector is nevertheless
    given *some* sequence, and the choice matters: because the statistic maximises over
    delays, different templates have different correlation structure, so an arbitrary
    fixed sequence need not have the same null distribution.  The sequence here is drawn
    from the **same prior as H1's** (a mode uniform over the H1 grid's modes, then that
    mode's segmentation and i.i.d. block states), from the ``state`` substream, which is
    independent of the ``noise`` substream.
    """

    y: np.ndarray
    genie_m_samplewise: np.ndarray
    genie_mode: str
    genie_lengths: tuple
    sigma2: float
    seed: int
    M: int
    N: int
    streams: tuple = ()
    root_seed_sequence: dict = field(default_factory=dict)
    noise_convention: str = "E|w_i|^2 = sigma^2"

    def as_dict(self) -> dict:
        return {"hypothesis": "H0", "sigma2": float(self.sigma2), "seed": int(self.seed),
                "M": int(self.M), "N": int(self.N),
                "genie_mode": self.genie_mode, "genie_lengths": list(self.genie_lengths),
                "noise_convention": self.noise_convention,
                "genie_prior": "same as H1: mode uniform over SEGMENTATION_MODES, then "
                               "that mode's segmentation and i.i.d. uniform block states",
                "genie_independent_of_noise": "separate SeedSequence children (state vs noise)",
                "streams": [s.as_dict() for s in self.streams],
                "root_seed_sequence": self.root_seed_sequence}


def h0_record(M: int, N: int, *, sigma2: float = 1.0, seed: int = 0,
              genie_modes: Sequence[str] = SEGMENTATION_MODES) -> tuple:
    """``y = w`` plus genie side-information.  Returns ``(y, H0Record)``.

    ``M`` is needed only to draw the genie sequence of the right length; the noise itself
    depends on ``N`` and ``sigma2`` alone.
    """
    if N < 1 or M < 1:
        raise ValueError("M and N must be positive")
    if not (sigma2 > 0) or not np.isfinite(sigma2):
        raise ValueError("sigma^2 must be positive and finite")
    gens, prov, root_info = spawn_streams(seed)
    y = _awgn(gens["noise"], N, sigma2)
    modes = tuple(genie_modes)
    mode = modes[int(gens["segmentation"].integers(0, len(modes)))]
    seg = random_segmentation(M, mode, gens["segmentation"])
    b = _draw_block_states(gens["state"], seg.B)
    m = np.repeat(b, np.asarray(seg.lengths))
    return y, H0Record(y=y, genie_m_samplewise=m, genie_mode=mode,
                       genie_lengths=tuple(int(v) for v in seg.lengths),
                       sigma2=float(sigma2), seed=int(seed), M=int(M), N=int(N),
                       streams=tuple(prov), root_seed_sequence=root_info)


def h1_record(M: int, N: int, *, snr_db: float, sigma2: float = 1.0,
              mode: str = "nonuniform", seed: int = 0,
              k_true: Optional[int] = None) -> tuple:
    """``y = g P_k X m + w`` with five independent substreams.  Returns ``(y, x, truth)``.

    ``g = A exp(j theta)`` with ``A = sqrt(sigma2) * 10^(SNR_dB/20)`` and ``theta`` from the
    ``gain`` substream, so ``|g|^2/sigma^2 = 10^(SNR_dB/10)`` exactly as the frozen SNR
    definition requires.  ``w`` comes from the ``noise`` substream.  The delay is uniform
    over **all** ``L = N-M+1`` legal windows unless ``k_true`` is given (boundary tests).

    ``simulate_record`` is deliberately not used: it would re-initialise a generator from
    the same seed and reintroduce the stream reuse this module exists to remove.
    """
    M, N = int(M), int(N)
    if N < M:
        raise ValueError("N must be at least M")
    if mode not in SEGMENTATION_MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {SEGMENTATION_MODES}")
    if not (sigma2 > 0) or not np.isfinite(sigma2):
        raise ValueError("sigma^2 must be positive and finite")
    gens, prov, root_info = spawn_streams(seed)

    seg = random_segmentation(M, mode, gens["segmentation"])
    b = _draw_block_states(gens["state"], seg.B)
    m = np.repeat(b, np.asarray(seg.lengths))          # expand to samplewise

    L = num_legal_windows(N, M)
    k = int(gens["delay"].integers(0, L)) if k_true is None else int(k_true)
    if not 0 <= k < L:
        raise ValueError(f"k_true={k} outside the legal range 0..{L - 1}")

    x = lfm_reference(M, 8e-6, 10e6)
    amplitude = math.sqrt(float(sigma2)) * float(10.0 ** (float(snr_db) / 20.0))
    theta = float(gens["gain"].uniform(0.0, 2.0 * np.pi))
    g = complex(amplitude * np.exp(1j * theta))

    mean = np.zeros(N, dtype=np.complex128)
    mean[k:k + M] = x * m                              # P_k X m
    w = _awgn(gens["noise"], N, sigma2)
    y = g * mean + w

    n_obs = int(np.count_nonzero(b[1:] != b[:-1]))
    truth = H1Truth(
        k_true=k, g_true=g, gain_phase_rad=theta, gain_amplitude=amplitude,
        snr_db=float(snr_db), sigma2=float(sigma2), seed=int(seed), M=M, N=N, L=L,
        m_true_samplewise=m, true_lengths=tuple(int(v) for v in seg.lengths),
        true_block_states=b, segmentation_mode=mode, n_observable_transitions=n_obs,
        n_control_segments=int(seg.B), streams=tuple(prov), root_seed_sequence=root_info)
    return y, x, truth