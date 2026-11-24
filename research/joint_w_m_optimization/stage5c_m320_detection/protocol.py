"""Stage 5C: independent M=320/N=3200 noncooperative detection protocol (frozen).

This is a NEW, independent experiment.  It does NOT modify Stage 4B's frozen protocol, seed
manifest, checkpoints or results.  It reuses the Stage 4A-R1 generators (h0_record /
h1_record / lfm_reference), the five detectors (baselines.DETECTOR_NAMES) and the
distribution-free one-sided order-statistic tolerance bound (threshold_calibration), but
owns its own protocol, seeds and results directory.

Sample sizes (frozen BEFORE any formal data generation):
  N_CALIB = 4603   H0 calibration
  N_TEST  = 3000   H0 independent test
  H1      = 6 modes x 6 SNR x 250 = 9000
  total   = 16603

Calibration guarantee: five detectors, ONE geometry => family-wise Bonferroni
alpha_FW = 0.05/5 = 0.01 per target P_FA.  At p=0.001 the smallest usable n is
ceil(log(0.01)/log(0.999)) = 4603, so 4603 calibration records support a family-wise 95%
confidence guarantee for all five detectors at EACH target (p=0.05 and p=0.001).  The
strict decision rule z > eta and the exact tolerance bound are reused unchanged; no
empirical-quantile fallback.

Seeds: independent prefix "stage5c_m320", identity
  h0calib: stage5c_m320|h0calib|i
  h0test : stage5c_m320|h0test|i
  h1     : stage5c_m320|h1|mode|snr|rep
root = int(sha256(identity)[:16],16) mod 2^63 (63-bit, fits int64).  Pilot uses a separate
prefix "stage5c_m320_pilot" and is NEVER mixed into formal statistics.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..stage4_detection_r1.baselines import DETECTOR_NAMES
from ..stage4_detection_r1.simulation import SEGMENTATION_MODES
from ..stage4_detection_r1.threshold_calibration import (
    bonferroni_alpha, minimum_calibration_n,
)

__all__ = [
    "M", "N", "N_CALIB", "N_TEST", "H1_REP", "SNRS", "MODES", "TARGET_PFAS",
    "CONFIDENCE", "SIGMA2", "SEED_PREFIX", "PILOT_PREFIX", "N_TOTAL",
    "STAGE_DIR", "RESULTS_DIR", "PROTOCOL_PATH",
    "seed_for", "iter_h0", "iter_h1", "iter_pilot_h0", "iter_pilot_h1",
    "build_protocol", "freeze_protocol", "load_frozen_protocol", "protocol_hash",
    "build_seed_manifest", "family_wise_alpha", "calibration_n_justification",
]

STAGE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = STAGE_DIR / "results"
PROTOCOL_PATH = RESULTS_DIR / "protocol.json"

M, N = 320, 3200
N_CALIB = 4603
N_TEST = 3000
H1_REP = 250
SNRS = (-4.0, -2.0, 0.0, 2.0, 4.0, 8.0)
MODES = tuple(SEGMENTATION_MODES)
TARGET_PFAS = (0.05, 0.001)
CONFIDENCE = 0.95
SIGMA2 = 1.0
SEED_PREFIX = "stage5c_m320"
PILOT_PREFIX = "stage5c_m320_pilot"
N_TOTAL = N_CALIB + N_TEST + len(MODES) * len(SNRS) * H1_REP   # 16603


def seed_for(*parts) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:16], 16) % (2 ** 63)


def family_wise_alpha() -> float:
    # five detectors, single geometry => m = 5
    return bonferroni_alpha(1 - CONFIDENCE, len(DETECTOR_NAMES))


def calibration_n_justification() -> dict:
    afw = family_wise_alpha()
    per_target = {str(p): minimum_calibration_n(p, afw) for p in TARGET_PFAS}
    return {"alpha_family_wise": afw, "n_detectors": len(DETECTOR_NAMES),
            "minimum_n_per_target": per_target,
            "max_required": max(per_target.values()), "N_CALIB": N_CALIB,
            "sufficient": N_CALIB >= max(per_target.values())}


def iter_h0(family: str):
    n = N_CALIB if family == "h0calib" else N_TEST
    for i in range(n):
        yield seed_for(SEED_PREFIX, family, i), i


def iter_h1():
    for mode in MODES:
        for snr in SNRS:
            for rep in range(H1_REP):
                yield seed_for(SEED_PREFIX, "h1", mode, snr, rep), mode, snr, rep


def iter_pilot_h0(n: int):
    for i in range(n):
        yield seed_for(PILOT_PREFIX, "h0", i), i


def iter_pilot_h1(per_cell: int = 2):
    for mode in MODES:
        for snr in SNRS:
            for rep in range(per_cell):
                yield seed_for(PILOT_PREFIX, "h1", mode, snr, rep), mode, snr, rep


def protocol_hash(proto: dict) -> str:
    body = {k: v for k, v in proto.items() if k != "protocol_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def build_protocol() -> dict:
    proto = {
        "stage": "5C", "M": M, "N": N,
        "geometries": [[M, N]],
        "snrs_db": list(SNRS), "modes": list(MODES),
        "n_calib": N_CALIB, "n_test": N_TEST, "h1_replicates": H1_REP,
        "n_h1": len(MODES) * len(SNRS) * H1_REP, "n_total": N_TOTAL,
        "target_pfas": list(TARGET_PFAS), "confidence": CONFIDENCE, "sigma2": SIGMA2,
        "detectors": list(DETECTOR_NAMES),
        "seed_prefix": SEED_PREFIX, "pilot_prefix": PILOT_PREFIX,
        "seed_derivation": "int(sha256(identity)[:16],16) mod 2^63",
        "seed_identity_patterns": {
            "h0calib": f"{SEED_PREFIX}|h0calib|i",
            "h0test": f"{SEED_PREFIX}|h0test|i",
            "h1": f"{SEED_PREFIX}|h1|mode|snr|rep",
            "pilot_h0": f"{PILOT_PREFIX}|h0|i",
            "pilot_h1": f"{PILOT_PREFIX}|h1|mode|snr|rep",
        },
        "receiver_model": "samplewise_S_is_I_M_B_equals_M",
        "sweep_impl_default": "accelerated",
        "calibration_justification": calibration_n_justification(),
        "decision_rule": "z > eta (strict)",
        "calibration_method": "one-sided order-statistic tolerance bound (distribution-free)",
        "independent_of_stage4b": True,
    }
    proto["protocol_sha256"] = protocol_hash(proto)
    return proto


def freeze_protocol(results_dir: Path | None = None) -> dict:
    rd = Path(results_dir) if results_dir is not None else RESULTS_DIR
    proto = build_protocol()
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "protocol.json").write_text(json.dumps(proto, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    return proto


def load_frozen_protocol(results_dir: Path | None = None) -> dict:
    rd = Path(results_dir) if results_dir is not None else RESULTS_DIR
    proto = json.loads((rd / "protocol.json").read_text(encoding="utf-8"))
    if protocol_hash(proto) != proto["protocol_sha256"]:
        raise ValueError("protocol.json hash mismatch; refusing to run a tampered protocol")
    return proto


def build_seed_manifest(proto: dict) -> dict:
    """Full seed manifest + uniqueness / disjointness / no-overlap-with-Stage4B checks."""
    from ..stage4b_detection import protocol as P4
    h0c = [s for s, _ in iter_h0("h0calib")]
    h0t = [s for s, _ in iter_h0("h0test")]
    h1 = [{"seed": s, "mode": m, "snr": snr, "rep": r} for s, m, snr, r in iter_h1()]
    h1s = [d["seed"] for d in h1]
    all_seeds = h0c + h0t + h1s
    # Stage 4B + its M=320 benchmark seeds (different prefix; verify disjoint anyway)
    prior = set(P4.all_seeds_flat())
    for hyp in ("h0", "h1"):
        for i in range(12):
            prior.add(P4.seed_for(P4.SEED_PREFIX, "m320", hyp, P4.M320[0], P4.M320[1], i))
    overlap_prior = sorted(set(all_seeds) & prior)
    uniq = len(set(all_seeds)) == len(all_seeds)
    disjoint_ct = not (set(h0c) & set(h0t))
    disjoint_h0h1 = not ((set(h0c) | set(h0t)) & set(h1s))
    manifest = {
        "stage": "5C", "protocol_sha256": proto["protocol_sha256"],
        "seed_derivation": proto["seed_derivation"],
        "seed_identity_patterns": proto["seed_identity_patterns"],
        "random_stream_scheme": {
            "root": "np.random.SeedSequence(root_seed)",
            "children": "root.spawn(5)",
            "stream_names": ["segmentation", "state", "delay", "gain", "noise"],
            "bit_generator": "PCG64",
            "note": "reuses Stage 4A-R1 generators unchanged (import, not modification)",
        },
        "n_seeds_total": len(all_seeds),
        "seeds_unique": uniq,
        "h0calib_h0test_disjoint": disjoint_ct,
        "h0_h1_disjoint": disjoint_h0h1,
        "overlap_with_stage4b_or_m320_benchmark": overlap_prior,
        "seeds": {"h0_calibration": h0c, "h0_test": h0t, "h1": h1},
        "per_record_input_hashes": "y_sha256 / x_sha256 stored per record in checkpoints",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "seed_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest