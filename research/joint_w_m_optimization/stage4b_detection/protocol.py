"""Stage 4B: the pre-registered, frozen experimental protocol.

Everything that determines the experiment is fixed here and hashed **before** any record
is generated: geometries, SNR grid, modulation modes, per-cell sample sizes, target
false-alarm rates, confidence level, the seed-derivation rule, and the analysis plan.
The campaign reads the frozen protocol; it cannot drift from it, and nothing is tuned
from test results.

Sample-size facts (computed exactly from the tolerance-bound rank rule, not estimated)
-------------------------------------------------------------------------------------
With n_calib = n_test = 3000 per geometry and 30 cells per target (6 geometries x 5
detectors):

    target   per-cell 95% min n   family-wise(30) 95% min n   rank at n=3000 (per-cell)
    0.05     59                   125                         2870  (VALID, conf 0.951)
    0.001    2995                 6394                        3000  (VALID, conf 0.950, = max)

So p=0.001 is supported **per cell** but the **family-wise** p=0.001 bound needs n>=6394
and is INSUFFICIENT at n=3000.  The reports state this rather than implying a simultaneous
guarantee.  At n_test=3000 the expected false-alarm count is 150 at p=0.05 and 3 at p=0.001.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..stage4_detection_r1.simulation import SEGMENTATION_MODES
from ..stage4_detection_r1.threshold_calibration import (
    bonferroni_alpha, choose_tolerance_rank, minimum_calibration_n,
)

__all__ = [
    "CONFIDENCE",
    "GEOMETRIES",
    "M320",
    "MODES",
    "N_CALIB",
    "N_M320",
    "N_TEST",
    "SIGMA2",
    "SNRS",
    "TARGET_PFAS",
    "all_seeds_flat",
    "build_protocol",
    "freeze_protocol",
    "geom_key",
    "h1_replicates",
    "iter_h0",
    "iter_h1",
    "load_frozen_protocol",
    "n_cells_per_target",
    "protocol_hash",
]

STAGE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = STAGE_DIR / "results"
PROTOCOL_PATH = RESULTS_DIR / "stage4b_protocol.json"

# --- frozen configuration -----------------------------------------------------------
GEOMETRIES = ((8, 24), (8, 40), (16, 48), (16, 80), (32, 96), (32, 160))
#: Transition-dense grid.  -6 dB is deliberately omitted: it is the most expensive at
#: M=32 (low SNR solves the most windows) and P_D there is ~0; H0 already covers the
#: noise-only floor.  +8 dB is kept for recovery / saturation checks.
SNRS = (-4.0, -2.0, 0.0, 2.0, 4.0, 8.0)
MODES = tuple(SEGMENTATION_MODES)
N_CALIB = 3000
N_TEST = 3000
TARGET_PFAS = (0.05, 0.001)
CONFIDENCE = 0.95
SIGMA2 = 1.0
#: M=320/N=3200 samplewise timing/certification benchmark (not a detection campaign).
M320 = (320, 3200)
N_M320 = 12                      # 6 H0 + 6 H1

SEED_PREFIX = "stage4b"


def seed_for(*parts) -> int:
    """Stage 4B root-seed derivation: sha256 of the identity, **63-bit** (fits int64).

    R1's ``seed_for`` keeps 31 bits, which is collision-safe for its ~1200 seeds but NOT
    for the ~62640 seeds of this campaign (birthday expectation ~0.9 collisions).  A
    63-bit seed drops the collision expectation to ~2e-10 while still fitting the int64
    arrays used to persist seeds.  This only widens the root seed space; the R1
    generators (``SeedSequence(root).spawn(5)``) are unchanged and reused by import.
    Never ``hash(str)`` (per-process randomised).
    """
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:16], 16) % (2 ** 63)


def h1_replicates(M: int) -> int:
    """Per-mode replicates.  M=32 gets the large budget to resolve energy-vs-GLRT."""
    return 250 if int(M) == 32 else 60


def geom_key(M: int, N: int) -> str:
    return f"M{int(M)}_N{int(N)}"


def n_cells_per_target() -> int:
    return len(GEOMETRIES) * 5      # 5 detectors


def iter_h1(M: int, N: int):
    """Yield ``(seed, mode, snr, rep)`` for every H1 record of one geometry."""
    rep_n = h1_replicates(M)
    for mode in MODES:
        for snr in SNRS:
            for rep in range(rep_n):
                s = seed_for(SEED_PREFIX, "h1", int(M), int(N), mode, snr, rep)
                yield s, mode, snr, rep


def iter_h0(M: int, N: int, family: str):
    """Yield ``(seed, i)`` for H0 calibration (``h0calib``) or test (``h0test``)."""
    n = N_CALIB if family == "h0calib" else N_TEST
    for i in range(n):
        yield seed_for(SEED_PREFIX, family, int(M), int(N), i), i


def iter_m320():
    """Yield ``(seed, hypothesis, i)`` for the M=320 benchmark."""
    M, N = M320
    half = N_M320 // 2
    for i in range(half):
        yield seed_for(SEED_PREFIX, "m320", "h0", M, N, i), "h0", i
    for i in range(half):
        yield seed_for(SEED_PREFIX, "m320", "h1", M, N, i), "h1", i


def all_seeds_flat() -> list:
    seeds = []
    for M, N in GEOMETRIES:
        seeds += [s for s, _ in iter_h0(M, N, "h0calib")]
        seeds += [s for s, _ in iter_h0(M, N, "h0test")]
        seeds += [s for s, _, _, _ in iter_h1(M, N)]
    seeds += [s for s, _, _ in iter_m320()]
    return seeds


def _counts() -> dict:
    h1 = {geom_key(M, N): len(MODES) * len(SNRS) * h1_replicates(M) for M, N in GEOMETRIES}
    return {
        "n_geometries": len(GEOMETRIES),
        "n_snrs": len(SNRS),
        "n_modes": len(MODES),
        "h1_per_geometry": h1,
        "h1_per_geom_snr": {geom_key(M, N): len(MODES) * h1_replicates(M) for M, N in GEOMETRIES},
        "n_h1_total": sum(h1.values()),
        "n_h0_calibration_total": len(GEOMETRIES) * N_CALIB,
        "n_h0_test_total": len(GEOMETRIES) * N_TEST,
        "n_records_total": sum(h1.values()) + len(GEOMETRIES) * (N_CALIB + N_TEST),
        "n_m320": N_M320,
    }


def _sample_size_facts() -> dict:
    m = n_cells_per_target()
    out = {"n_cells_per_target": m,
           "bonferroni_alpha_family_wise_95": bonferroni_alpha(1 - CONFIDENCE, m),
           "targets": {}}
    for p in TARGET_PFAS:
        alpha_pc = 1 - CONFIDENCE
        alpha_fw = bonferroni_alpha(1 - CONFIDENCE, m)
        r_pc = choose_tolerance_rank(N_CALIB, p, alpha_pc)
        r_fw = choose_tolerance_rank(N_CALIB, p, alpha_fw)
        out["targets"][str(p)] = {
            "per_cell_min_n": minimum_calibration_n(p, alpha_pc),
            "family_wise_min_n": minimum_calibration_n(p, alpha_fw),
            "per_cell_rank_at_n_calib": r_pc,
            "per_cell_status_at_n_calib": "VALID" if r_pc is not None else "INSUFFICIENT_CALIBRATION",
            "family_wise_rank_at_n_calib": r_fw,
            "family_wise_status_at_n_calib": "VALID" if r_fw is not None else "INSUFFICIENT_CALIBRATION",
            "expected_false_alarms_at_n_test": N_TEST * p,
        }
    return out


def build_protocol() -> dict:
    """The full pre-registered protocol (config + derived counts + sample-size facts)."""
    return {
        "stage": "4B",
        "research_question": ("At the same false-alarm rate, is the noncooperative GLRT "
                              "better at detecting an RIS-modulated target than conventional "
                              "LFM matched filtering and noncoherent energy detection?"),
        "geometries": [list(g) for g in GEOMETRIES],
        "snrs_db": list(SNRS),
        "snr_grid_note": ("-6 dB omitted (most expensive at M=32, P_D~0; H0 covers the noise "
                          "floor); transition region {-4,-2,0,+2,+4} dense; +8 kept for recovery."),
        "modes": list(MODES),
        "h1_replicates_per_mode": {"M32": h1_replicates(32), "M8_M16": h1_replicates(8)},
        "n_h0_calibration_per_geometry": N_CALIB,
        "n_h0_test_per_geometry": N_TEST,
        "target_pfas": list(TARGET_PFAS),
        "confidence": CONFIDENCE,
        "sigma2": SIGMA2,
        "gain_model": "complex, random common phase",
        "receiver_model": "samplewise_S_is_I_M_B_equals_M",
        "seed_derivation": "int(sha256('|'.join(parts))[:16],16) % 2**63 (63-bit, fits int64); "
                           "prefix 'stage4b'; widened from R1's 31-bit to avoid birthday "
                           "collisions at ~62640 seeds",
        "seed_identity_patterns": {
            "h0_calibration": [SEED_PREFIX, "h0calib", "<M>", "<N>", "<i>"],
            "h0_test": [SEED_PREFIX, "h0test", "<M>", "<N>", "<i>"],
            "h1": [SEED_PREFIX, "h1", "<M>", "<N>", "<mode>", "<snr_db>", "<rep>"],
            "m320": [SEED_PREFIX, "m320", "<hyp>", "<M>", "<N>", "<i>"],
        },
        "random_stream_scheme": "SeedSequence(root).spawn(5) -> segmentation/state/delay/gain/noise (R1)",
        "calibration_method": "one-sided order-statistic tolerance bound (distribution-free), R1",
        "m320_benchmark": {"M": M320[0], "N": M320[1], "n_records": N_M320,
                           "purpose": "timing/certification/B1-pruning only; no full-window "
                                      "equivalence (infeasible) and no detection statistics"},
        "counts": _counts(),
        "sample_size_facts": _sample_size_facts(),
        "analysis_plan": [
            "per (detector,geometry,target) tolerance-bound calibration: rank/eta/achieved confidence/status",
            "family-wise (Bonferroni alpha/30) calibration status reported separately",
            "P_FA per (detector,geometry,target) on independent n_test, exact one-sided + two-sided CI",
            "P_D / P_Miss per (detector,geometry,SNR,target) on the SAME H1 records, with CI",
            "paired comparisons on identical H1 at matched target P_FA: GLRT-T vs MF/energy/glrt_rho/genie; McNemar discordant counts + CI on P_D difference",
            "recovery (proposed GLRT): delay acc/MAE, gauge-aligned SER, whole-frame, joint success; unconditional AND conditional on detection, per (geometry,SNR)",
            "certification counts (UNIQUE/TIED/UNRESOLVED), degenerate flags, bound/accounting/dominance violations",
            "runtime per detector per geometry",
            "statistic magnitude vs detection-at-matched-P_FA vs post-detection recovery reported separately",
        ],
        "not_tuned_on_test": True,
        "reuse": "stage4_detection_r1 (simulation/glrt/baselines/threshold_calibration) by import; no algorithm change",
    }


def protocol_hash(protocol: dict) -> str:
    """sha256 over the canonical JSON of the protocol (excluding any stored hash)."""
    body = {k: v for k, v in protocol.items() if k != "protocol_sha256"}
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def freeze_protocol(results_dir: Path = None) -> dict:
    """Validate seeds, write the protocol JSON, and stamp its hash.  Call BEFORE running.

    ``results_dir`` defaults to the *current* ``RESULTS_DIR`` resolved at call time (not
    a def-time default, which would bind the original path and ignore monkeypatching).
    """
    results_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    seeds = all_seeds_flat()
    if len(seeds) != len(set(seeds)):
        raise ValueError("protocol seeds are not globally unique")
    # pairwise disjoint families per geometry
    for M, N in GEOMETRIES:
        cal = {s for s, _ in iter_h0(M, N, "h0calib")}
        test = {s for s, _ in iter_h0(M, N, "h0test")}
        h1 = {s for s, _, _, _ in iter_h1(M, N)}
        if cal & test or cal & h1 or test & h1:
            raise ValueError(f"seed families overlap at {geom_key(M, N)}")
    proto = build_protocol()
    proto["n_seeds_total"] = len(seeds)
    proto["seeds_unique"] = True
    proto["seed_families_disjoint"] = True
    # hash covers the whole file body except the hash field itself
    proto["protocol_sha256"] = protocol_hash(proto)
    path = Path(results_dir) / "stage4b_protocol.json"
    path.write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding="utf-8")
    return proto


def load_frozen_protocol(results_dir: Path = None) -> dict:
    """Read the frozen protocol and verify its hash.  Refuse if it was altered.

    ``results_dir`` is resolved at call time so tests can redirect it.
    """
    results_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    path = Path(results_dir) / "stage4b_protocol.json"
    proto = json.loads(path.read_text(encoding="utf-8"))
    stored = proto.get("protocol_sha256")
    if stored != protocol_hash(proto):
        raise ValueError("frozen protocol hash mismatch: the protocol was altered after freezing")
    return proto