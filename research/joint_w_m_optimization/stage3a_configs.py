"""Physically consistent radar configurations for the Stage 3A benchmark.

Stage 2 studied the oracle-window problem on tiny geometries (``B <= 8``,
``M <= 27``, true window known).  Stage 3A must evaluate the *full blind
synchronisation* problem

    y = g P_k X S b + w,      k in {0, ..., L-1},  b in Q^B,  g unknown

at realistic radar dimensions.  This module derives every geometry from
**physical timing quantities only** -- pulse duration ``T_p``, chirp bandwidth
``B_w``, pulse repetition time ``PRT``, sampling rate ``F_s``, physical
modulation-segment duration ``T_s`` and target range -- exactly as the frozen
production generator does, and never from a hard-coded block count, block
length or ``B``-to-``M`` ratio.

Relationship to the frozen production generator
-----------------------------------------------
``src/ris_blind_sync/simulation.py`` uses ``fs = 4 * bandwidth``,
``M = fix(T_p * fs)``, ``N = fix(PRT * fs)``, and derives the modulation blocks
from ``n_split = int(2 * T_p * f_mod)`` and ``n_meta = M // n_split``.  With its
defaults (``T_p = 8 us``, ``B_w = 10 MHz``, ``PRT = 80 us``, ``f_mod = 1 MHz``)
that yields ``M = 320``, ``N = 3200``, ``L = 2881`` and 16 uniform blocks of 20
samples.  ``RadarConfig.production()`` reproduces that geometry *from physics*:
the modulation frequency ``f_mod`` is converted to a physical segment duration
``T_s = 1 / (2 f_mod) = 0.5 us``, and :meth:`Segmentation.from_timing` then
regenerates the identical boundaries (asserted in the test-suite).  The
"frozen" 16/20 numbers are therefore an *output* of the configuration, never an
input to the algorithms.

Physical consistency
--------------------
:meth:`RadarConfig.consistency_report` evaluates every constraint that a radar
configuration must satisfy and returns it as a dict; :meth:`RadarConfig.check`
raises on any hard violation.  Constraints checked:

* ``T_p, B_w, PRT, F_s, T_s > 0`` and ``T_s <= T_p``;
* **Nyquist**: ``F_s >= 2 B_w`` (flagged as borderline when exactly ``2 B_w``);
* **record geometry**: ``M = fix(T_p F_s) >= 1``, ``N = fix(PRT F_s)``,
  ``PRT > T_p`` so that ``L = N - M + 1 >= 2`` windows exist;
* **sampling of segments**: ``q = fix(T_s F_s) >= 1`` so no segment collapses;
* **time-bandwidth product** ``T_p B_w >= 1`` (pulse compression meaningful);
* **unambiguous range**: ``2 R_max / c < PRT`` so the echo of interest returns
  inside the listening window, equivalently ``R_max < c PRT / 2``;
* **delay feasibility**: every integer delay implied by
  ``R in [R_min, R_max]`` satisfies ``0 <= n_delay <= L - 1``, i.e. the pulse
  fits entirely inside the record.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .model import lfm_reference, num_legal_windows
from .segmentation import Segmentation

__all__ = [
    "SPEED_OF_LIGHT_M_S",
    "DelayMode",
    "RadarConfig",
    "STAGE3A_CONFIGS",
    "STAGE3A_PROTOCOL",
    "config_by_name",
    "default_delay_from_range",
]

#: Value used by the frozen production configuration module.
SPEED_OF_LIGHT_M_S = 3e8


class DelayMode:
    """How the true window start ``k`` is drawn for one record.

    ``RANGE`` reproduces the production generator: a target range is drawn
    uniformly and converted to an integer delay through the two-way propagation
    time.  The resulting delays occupy a physically motivated sub-band of the
    record.  ``UNIFORM`` draws ``k`` uniformly over *all* legal windows, which
    is the fully blind worst case and carries no range prior at all.  Both are
    reported separately because a coarse-to-fine candidate search benefits from
    a narrow delay prior in a way that a genuinely blind search does not.
    """

    RANGE = "range"
    UNIFORM = "uniform"
    ALL = (RANGE, UNIFORM)


def default_delay_from_range(range_m: float, fs_hz: float,
                             c: float = SPEED_OF_LIGHT_M_S) -> int:
    """Integer sample delay of a target at ``range_m`` (two-way propagation).

    ``n_delay = round(2 R / c * F_s)``, identical to the frozen generator.
    """
    if range_m < 0:
        raise ValueError("range must be non-negative")
    return int(np.round(2.0 * float(range_m) / float(c) * float(fs_hz)))


@dataclass(frozen=True)
class RadarConfig:
    """One fully specified radar/observation geometry.

    Only physical quantities are stored.  ``M``, ``N``, ``L``, the reference
    waveform and the segmentation are *derived*, so a configuration can never
    disagree with the physics that produced it.
    """

    name: str
    pulse_duration_s: float
    bandwidth_hz: float
    prt_s: float
    fs_hz: float
    segment_duration_s: float
    range_min_m: float = 5000.0
    range_max_m: float = 6000.0
    block_lengths: Optional[tuple[int, ...]] = None
    """Explicit non-uniform block lengths; when given it overrides ``segment_duration_s``.

    Used for the ``mixed_lengths`` configuration, whose segments do not come
    from a single physical segment duration.  Must sum exactly to ``M``.
    """
    description: str = ""

    # ------------------------------------------------------------------
    # Derived geometry
    # ------------------------------------------------------------------
    @property
    def ts_s(self) -> float:
        """Sampling interval ``1 / F_s``."""
        return 1.0 / self.fs_hz

    @property
    def M(self) -> int:
        """Samples per pulse, ``fix(T_p * F_s)``."""
        return int(np.fix(self.pulse_duration_s * self.fs_hz))

    @property
    def N(self) -> int:
        """Full received record length, ``fix(PRT * F_s)``."""
        return int(np.fix(self.prt_s * self.fs_hz))

    @property
    def L(self) -> int:
        """Number of legal contiguous window starts, ``N - M + 1``."""
        return num_legal_windows(self.N, self.M)

    @property
    def chirp_rate(self) -> float:
        """LFM chirp rate ``mu = B_w / T_p``."""
        return self.bandwidth_hz / self.pulse_duration_s

    @property
    def time_bandwidth_product(self) -> float:
        return self.pulse_duration_s * self.bandwidth_hz

    @property
    def range_resolution_m(self) -> float:
        """``c / (2 B_w)`` -- the matched-filter range resolution."""
        return SPEED_OF_LIGHT_M_S / (2.0 * self.bandwidth_hz)

    @property
    def samples_per_range_cell(self) -> float:
        """Range resolution expressed in samples: ``F_s c / (2 B_w)``."""
        return self.fs_hz * self.range_resolution_m / SPEED_OF_LIGHT_M_S

    @property
    def unambiguous_range_m(self) -> float:
        """``c * PRT / 2`` -- the maximum range unambiguous at this PRT."""
        return SPEED_OF_LIGHT_M_S * self.prt_s / 2.0

    @property
    def nominal_samples_per_segment(self) -> int:
        """``fix(T_s * F_s)``, the samples one physical segment occupies."""
        return max(1, int(np.fix(self.segment_duration_s * self.fs_hz)))

    @property
    def segmentation(self) -> Segmentation:
        """Block structure implied by the physical timing (or by ``block_lengths``)."""
        if self.block_lengths is not None:
            return Segmentation.from_lengths(self.block_lengths)
        return Segmentation.from_timing(
            self.pulse_duration_s, self.segment_duration_s, self.fs_hz)

    @property
    def B(self) -> int:
        """Number of modulation blocks (an output, never an input)."""
        return self.segmentation.B

    def reference(self) -> np.ndarray:
        """Unit-magnitude baseband LFM of length ``M`` (``E_x = M``)."""
        return lfm_reference(self.M, self.pulse_duration_s, self.bandwidth_hz)

    def delay_bounds(self) -> tuple[int, int]:
        """Smallest/largest integer delay implied by ``[range_min_m, range_max_m]``."""
        lo = default_delay_from_range(self.range_min_m, self.fs_hz)
        hi = default_delay_from_range(self.range_max_m, self.fs_hz)
        return (min(lo, hi), max(lo, hi))

    def describe(self) -> dict:
        """Complete JSON-serialisable description: inputs, derived geometry, checks.

        Everything the report needs to reproduce a configuration is here, so the
        results file never has to be read together with this source file.
        """
        seg = self.segmentation
        lengths = [int(v) for v in seg.lengths]
        n_min, n_max = self.delay_bounds()
        report = self.consistency_report()
        return {
            "name": self.name,
            "description": self.description,
            "inputs": {
                "pulse_duration_s": self.pulse_duration_s,
                "bandwidth_hz": self.bandwidth_hz,
                "prt_s": self.prt_s,
                "fs_hz": self.fs_hz,
                "segment_duration_s": self.segment_duration_s,
                "range_min_m": self.range_min_m,
                "range_max_m": self.range_max_m,
                "block_lengths_override": (None if self.block_lengths is None
                                           else [int(v) for v in self.block_lengths]),
            },
            "derived": {
                "ts_s": self.ts_s,
                "M": self.M,
                "N": self.N,
                "L": self.L,
                "B": seg.B,
                "block_lengths": lengths,
                "block_lengths_uniform": len(set(lengths)) == 1,
                "block_length_min": min(lengths),
                "block_length_max": max(lengths),
                "last_block_is_short_tail": bool(lengths[-1] < max(lengths)),
                "chirp_rate_hz_per_s": self.chirp_rate,
                "time_bandwidth_product": self.time_bandwidth_product,
                "range_resolution_m": self.range_resolution_m,
                "samples_per_range_cell": self.samples_per_range_cell,
                "unambiguous_range_m": self.unambiguous_range_m,
                "nominal_samples_per_segment": self.nominal_samples_per_segment,
                "delay_min": n_min,
                "delay_max": n_max,
                "pulse_energy_E_x": float(self.M),
            },
            "consistency": {
                "all_checks_passed": bool(report["all_checks_passed"]),
                "checks": {str(key): bool(value)
                           for key, value in report["checks"].items()},
                "warnings": list(report["warnings"]),
            },
        }

    # ------------------------------------------------------------------
    # Physical consistency
    # ------------------------------------------------------------------
    def consistency_report(self) -> dict:
        """Evaluate every physical constraint; see the module docstring.

        Returns a dict with one boolean per hard constraint, the derived
        geometry, and a ``warnings`` list for borderline-but-legal settings.
        Nothing here is allowed to raise: the report exists so that a *rejected*
        configuration can be explained.
        """
        # ``self.L`` calls ``num_legal_windows``, which refuses ``N < M``; a
        # report whose whole purpose is to *explain a rejected configuration*
        # must not raise on exactly the geometries it exists to reject, so L is
        # formed directly here and its legality is decided by ``geometry_ok``.
        M, N = self.M, self.N
        L = N - M + 1
        seg = self.segmentation
        lengths = np.asarray(seg.lengths)
        n_min, n_max = self.delay_bounds()
        warnings: list[str] = []

        positive_params = all(
            v > 0 for v in (self.pulse_duration_s, self.bandwidth_hz, self.prt_s,
                            self.fs_hz, self.segment_duration_s))
        nyquist_ratio = self.fs_hz / (2.0 * self.bandwidth_hz)
        nyquist_ok = nyquist_ratio >= 1.0
        if nyquist_ok and nyquist_ratio <= 1.0 + 1e-12:
            warnings.append(
                "F_s == 2*B_w exactly: critical sampling, one sample per range cell")
        segment_within_pulse = self.segment_duration_s <= self.pulse_duration_s
        pulse_fits_record = self.prt_s > self.pulse_duration_s
        geometry_ok = M >= 1 and N >= M + 1 and L >= 2
        segment_sampling_ok = bool(np.all(lengths >= 1))
        tbp_ok = self.time_bandwidth_product >= 1.0
        unambiguous_ok = self.range_max_m < self.unambiguous_range_m
        delay_feasible = 0 <= n_min and n_max <= L - 1
        lengths_ok = bool(lengths.sum() == M) and bool(np.all(lengths >= 1))

        report = {
            "name": self.name,
            "M": M,
            "N": N,
            "L": L,
            "B": seg.B,
            "block_lengths": seg.lengths,
            "uniform_blocks": bool(seg.is_uniform),
            "min_block_length": int(lengths.min()),
            "max_block_length": int(lengths.max()),
            "shorter_last_block": bool(seg.lengths[-1] < max(seg.lengths)),
            "fs_over_2bandwidth": float(nyquist_ratio),
            "time_bandwidth_product": float(self.time_bandwidth_product),
            "range_resolution_m": float(self.range_resolution_m),
            "samples_per_range_cell": float(self.samples_per_range_cell),
            "unambiguous_range_m": float(self.unambiguous_range_m),
            "delay_min": int(n_min),
            "delay_max": int(n_max),
            "n_delays_in_range_band": int(max(0, n_max - n_min + 1)),
            "checks": {
                "positive_physical_parameters": bool(positive_params),
                "nyquist": bool(nyquist_ok),
                "segment_within_pulse": bool(segment_within_pulse),
                "pulse_fits_record": bool(pulse_fits_record),
                "geometry": bool(geometry_ok),
                "segment_sampling": bool(segment_sampling_ok),
                "block_lengths_sum_to_M": bool(lengths_ok),
                "time_bandwidth_product": bool(tbp_ok),
                "unambiguous_range": bool(unambiguous_ok),
                "delay_feasible": bool(delay_feasible),
            },
            "warnings": warnings,
        }
        report["all_checks_passed"] = bool(all(report["checks"].values()))
        return report

    def check(self) -> dict:
        """``consistency_report`` but raise ``ValueError`` on any hard violation."""
        report = self.consistency_report()
        failed = sorted(k for k, v in report["checks"].items() if not v)
        if failed:
            raise ValueError(
                f"configuration {self.name!r} is physically inconsistent: {failed}")
        return report

    def draw_delay(self, rng: np.random.Generator, delay_mode: str) -> int:
        """Draw a legal true window start for one record.

        ``RANGE``: uniform target range converted to an integer two-way delay.
        ``UNIFORM``: uniform over all ``L`` legal windows.
        """
        if delay_mode == DelayMode.RANGE:
            r = float(rng.uniform(self.range_min_m, self.range_max_m))
            k = default_delay_from_range(r, self.fs_hz)
            k = int(np.clip(k, 0, self.L - 1))
            return k
        if delay_mode == DelayMode.UNIFORM:
            return int(rng.integers(0, self.L))
        raise ValueError(f"unknown delay mode {delay_mode!r}")

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @staticmethod
    def production(**overrides) -> "RadarConfig":
        """The frozen standard radar configuration, re-derived from physics.

        ``f_mod = 1 MHz`` of ``SimulationConfig`` corresponds to a physical
        modulation-segment duration ``T_s = 1 / (2 f_mod) = 0.5 us``.
        """
        base = dict(
            name="production",
            pulse_duration_s=8e-6,
            bandwidth_hz=10e6,
            prt_s=80e-6,
            fs_hz=40e6,
            segment_duration_s=0.5e-6,
            description="frozen standard config: Tp=8us, Bw=10MHz, PRT=80us, "
                        "Fs=4*Bw=40MHz, Ts=0.5us -> M=320, N=3200, B=16 uniform",
        )
        base.update(overrides)
        return RadarConfig(**base)


def _vary(base: RadarConfig, **overrides) -> RadarConfig:
    """Return a copy of ``base`` with the given physical fields replaced."""
    from dataclasses import replace
    return replace(base, **overrides)


def build_stage3a_configs() -> tuple[RadarConfig, ...]:
    """The Stage 3A configuration suite.

    Covers, as required: different block counts ``B`` (8, 12, 14, 16, 32),
    uniform and non-uniform segmentation, a shorter last block, different
    physical modulation-segment durations (0.25/0.5/0.6/1.0 us) and different
    sampling rates (20/40 MHz).  Every entry passes :meth:`RadarConfig.check`.
    """
    prod = RadarConfig.production()

    configs = [
        prod,
        _vary(prod, name="fast_modulation", segment_duration_s=0.25e-6,
              description="Ts=0.25us at Fs=40MHz: twice the production modulation "
                          "rate -> B=32 uniform blocks of 10 samples"),
        _vary(prod, name="slow_modulation", segment_duration_s=1.0e-6,
              description="Ts=1.0us at Fs=40MHz: half the production modulation "
                          "rate -> B=8 uniform blocks of 40 samples"),
        _vary(prod, name="nyquist_fs", fs_hz=20e6,
              description="Fs=2*Bw=20MHz (critical sampling): same physical timing "
                          "as production, M and every q_b halved -> M=160, L=1441"),
        _vary(prod, name="short_tail", segment_duration_s=0.6e-6,
              description="Ts=0.6us does not divide Tp: 13 blocks of 24 samples "
                          "plus a shorter final block of 8 -> non-uniform, B=14"),
        _vary(prod, name="long_pulse", pulse_duration_s=16e-6,
              description="Tp=16us (double pulse width, TBP=160): M=640, L=2561, "
                          "B=32 uniform blocks of 20 samples"),
        RadarConfig(
            name="mixed_lengths",
            pulse_duration_s=8e-6,
            bandwidth_hz=10e6,
            prt_s=80e-6,
            fs_hz=40e6,
            segment_duration_s=0.5e-6,
            block_lengths=(30, 18, 42, 25, 12, 36, 22, 48, 17, 28, 34, 8),
            description="explicit non-uniform block lengths (no single physical "
                        "segment duration), twelve distinct lengths summing to "
                        "M = 320 with a shorter last block of 8, B=12",
        ),
    ]
    for cfg in configs:
        cfg.check()
    return tuple(configs)


#: The validated Stage 3A configuration suite.
STAGE3A_CONFIGS: tuple[RadarConfig, ...] = build_stage3a_configs()


def config_by_name(name: str) -> RadarConfig:
    for cfg in STAGE3A_CONFIGS:
        if cfg.name == name:
            return cfg
    raise KeyError(f"unknown configuration {name!r}")


#: Statistical experiment protocol (task section 6).
STAGE3A_PROTOCOL: dict = {
    "snr_db": [-4.0, 0.0, 4.0, 8.0, 12.0, 20.0],
    "n_records": 100,
    "seed_start": 20261117,
    "sigma": 1.0,
    "delay_modes": list(DelayMode.ALL),
    "gain_models": ["complex", "positive_real"],
    "candidate_K": [1, 2, 4, 8, 16, 32, 64],
    "bootstrap": {"n_boot": 2000, "seed": 1729, "confidence": 0.95},
    "notes": (
        "Paired protocol: one record per (config, delay_mode, snr, gain_model, "
        "seed) is generated once and fed unchanged to every method.  Seeds are "
        "fixed and derived from seed_start; no hyper-parameter may be tuned on "
        "the reported cells.  n_records is the per-cell target; the actual count "
        "is stored in the results JSON."),
}
