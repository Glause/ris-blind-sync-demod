"""Stage 4B: checkpointed, resumable formal detection campaign.

Runs the frozen protocol (``protocol.load_frozen_protocol``) and persists every record's
five statistics, seed, input hash, certification status and (for H1) recovery fields.
The run is split into small blocks so a multi-hour campaign can be interrupted and
continued: a block already recorded in ``checkpoints/_progress.json`` with a matching
protocol hash is skipped.

Reuse, not duplication
----------------------
Records come from the Stage 4A-R1 generators (independent SeedSequence substreams); the
five statistics come from ``run_smoke.measure_record``, which solves the certified GLRT
**once per record** and reuses it for ``glrt_T`` and ``glrt_rho``.  No algorithm, statistic
or threshold rule is changed here.  Thresholds are NOT applied during the campaign -- they
are calibrated later in ``analysis`` from the stored H0 calibration statistics, so the
campaign cannot leak test information into a threshold.

Storage
-------
Each block is one compressed ``.npz`` of per-record arrays; ``_progress.json`` records
completed blocks and their hashes.  UNRESOLVED / degenerate records are flagged in the
arrays so ``analysis`` can extract every failure in detail.
"""
from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..stage3b_r1_4_1.environment import run_environment_contract
from ..stage4_detection_r1.baselines import DETECTOR_NAMES
from ..stage4_detection_r1.glrt import gauge_align
from ..stage4_detection_r1.run_smoke import _sha, measure_record
from ..stage4_detection_r1.simulation import h0_record, h1_record
from . import protocol as P

__all__ = ["H0_CHUNK", "block_specs", "run_block", "run_campaign"]

CKPT_DIR = P.RESULTS_DIR / "checkpoints"
PROGRESS_PATH = CKPT_DIR / "_progress.json"
H0_CHUNK = 250                     # sub-chunk H0 so a long geometry resumes finely
CERTIFIED = ("CERTIFIED_UNIQUE", "CERTIFIED_TIED_MIN_K")


def _exact_norm2(y) -> Fraction:
    return sum((Fraction(float(v.real)) ** 2 + Fraction(float(v.imag)) ** 2 for v in y),
               Fraction(0))


def block_specs(proto: dict):
    """Yield ``(block_id, kind, M, N, records)`` for every block of the campaign.

    ``kind`` is ``h0calib`` / ``h0test`` / ``h1``.  ``records`` is a list of dicts with the
    seed and the labels needed to regenerate the record deterministically.
    """
    geoms = [tuple(g) for g in proto["geometries"]]
    snrs = list(proto["snrs_db"])
    modes = list(proto["modes"])
    for M, N in geoms:
        gk = P.geom_key(M, N)
        for family in ("h0calib", "h0test"):
            recs = [{"seed": s, "i": i} for s, i in P.iter_h0(M, N, family)]
            for c0 in range(0, len(recs), H0_CHUNK):
                chunk = recs[c0:c0 + H0_CHUNK]
                bid = f"{gk}__{family}__{c0 // H0_CHUNK:03d}"
                yield bid, family, M, N, chunk
        rep_n = P.h1_replicates(M)
        for mode in modes:
            for snr in snrs:
                recs = [{"seed": P.seed_for(P.SEED_PREFIX, "h1", M, N, mode, snr, rep),
                         "mode": mode, "snr": snr, "rep": rep} for rep in range(rep_n)]
                bid = f"{gk}__h1__{mode}__{snr}"
                yield bid, "h1", M, N, recs


def _load_progress() -> dict:
    if PROGRESS_PATH.exists():
        return json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    return {"protocol_sha256": None, "blocks": {}}


def _save_progress(prog: dict) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(prog, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(PROGRESS_PATH)


def _empty_arrays(n: int, is_h1: bool) -> dict:
    # Fixed-width unicode (not object) arrays so the checkpoints load WITHOUT
    # allow_pickle: no Python object deserialisation, only plain numeric/string data.
    a = {
        "stats": np.zeros((n, len(DETECTOR_NAMES)), dtype=np.float64),
        "seeds": np.zeros(n, dtype=np.int64),
        "y_sha": np.empty(n, dtype="U64"),
        "x_sha": np.empty(n, dtype="U64"),
        "cert_status": np.empty(n, dtype="U32"),
        "safety": np.empty(n, dtype="U32"),
        "degenerate": np.empty(n, dtype="U256"),
        "T_exact": np.empty(n, dtype="U1024"),
        "rho_lo": np.zeros(n, dtype=np.float64),
        "rho_hi": np.zeros(n, dtype=np.float64),
        "bound_ok": np.zeros(n, dtype=bool),
        "acct_ok": np.zeros(n, dtype=bool),
        "dom_ok": np.zeros(n, dtype=bool),
        "glrt_time": np.zeros(n, dtype=np.float64),
    }
    if is_h1:
        a.update({
            "snr": np.zeros(n, dtype=np.float64),
            "mode": np.empty(n, dtype="U32"),
            "k_true": np.zeros(n, dtype=np.int64),
            "k_hat": np.zeros(n, dtype=np.int64),
            "delay_correct": np.zeros(n, dtype=bool),
            "delay_abs_err": np.zeros(n, dtype=np.int64),
            "ser": np.zeros(n, dtype=np.float64),
            "whole_frame": np.zeros(n, dtype=bool),
            "n_ctrl": np.zeros(n, dtype=np.int64),
            "n_obs": np.zeros(n, dtype=np.int64),
        })
    return a


def run_block(bid: str, kind: str, M: int, N: int, records: list, contract,
              proto_hash: str, prog: dict, verbose: bool = True) -> dict:
    """Generate + measure one block and persist it.  Skips if already complete."""
    existing = prog["blocks"].get(bid)
    if existing and existing.get("status") == "complete" \
            and existing.get("protocol_sha256") == proto_hash:
        return existing
    is_h1 = kind == "h1"
    n = len(records)
    a = _empty_arrays(n, is_h1)
    cache = {}
    L = N - M + 1
    from ..stage4_detection_r1.simulation import lfm_reference
    x_ref = lfm_reference(M, 8e-6, 10e6)     # built once per block, not per record
    t_block = time.perf_counter()
    for j, rec in enumerate(records):
        seed = rec["seed"]
        if is_h1:
            y, x, tr = h1_record(M, N, snr_db=rec["snr"], sigma2=P.SIGMA2,
                                 mode=rec["mode"], seed=seed)
            m_side = tr.m_true_samplewise
        else:
            y, h0 = h0_record(M, N, sigma2=P.SIGMA2, seed=seed)
            x = x_ref
            m_side = h0.genie_m_samplewise
        stats, r, tm = measure_record(y, x, m_side, contract, cache)
        for d, name in enumerate(DETECTOR_NAMES):
            a["stats"][j, d] = stats[name]
        a["seeds"][j] = seed
        a["y_sha"][j] = _sha(y)
        a["x_sha"][j] = _sha(x)
        a["cert_status"][j] = r.certification_status
        a["safety"][j] = r.safety_level
        a["degenerate"][j] = "|".join(r.degenerate_flags)
        if len(r.T_exact) > 1024:
            raise ValueError(f"T_exact string exceeds the U1024 field ({len(r.T_exact)} "
                             "chars); widen the field rather than truncate the certified "
                             "exact statistic")
        a["T_exact"][j] = r.T_exact
        a["rho_lo"][j] = r.rho_lo
        a["rho_hi"][j] = r.rho_hi
        a["glrt_time"][j] = tm.get("glrt", 0.0)
        t = Fraction(r.T_exact)
        a["bound_ok"][j] = Fraction(0) <= t <= _exact_norm2(y)
        a["acct_ok"][j] = (r.n_windows_exact_solved + r.n_windows_valid_pruned
                           == r.n_windows_scored == L)
        mf, genie = stats["matched_filter"], stats["genie_phase_aware"]
        a["dom_ok"][j] = (r.T >= mf - 1e-9 * max(1.0, mf)
                          and r.T >= genie - 1e-9 * max(1.0, genie))
        if is_h1:
            ae, _ = gauge_align(r.symbols_raw)
            at, _ = gauge_align(tr.m_true_samplewise)
            a["snr"][j] = rec["snr"]
            a["mode"][j] = rec["mode"]
            a["k_true"][j] = tr.k_true
            a["k_hat"][j] = r.k_hat
            a["delay_correct"][j] = (r.k_hat == tr.k_true)
            a["delay_abs_err"][j] = abs(int(r.k_hat) - int(tr.k_true))
            a["ser"][j] = float(np.mean(ae != at))
            a["whole_frame"][j] = bool(np.array_equal(ae, at))
            a["n_ctrl"][j] = tr.n_control_segments
            a["n_obs"][j] = tr.n_observable_transitions
    elapsed = time.perf_counter() - t_block
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    path = CKPT_DIR / f"{bid}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **a)
    tmp.replace(path)
    import hashlib
    entry = {
        "status": "complete", "kind": kind, "M": M, "N": N, "n": n,
        "protocol_sha256": proto_hash,
        "npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "n_unresolved": int(np.sum(~np.isin(a["cert_status"], CERTIFIED))),
        "n_degenerate": int(np.sum(a["degenerate"] != "")),
        "n_bound_bad": int(np.sum(~a["bound_ok"])),
        "n_acct_bad": int(np.sum(~a["acct_ok"])),
        "n_dom_bad": int(np.sum(~a["dom_ok"])),
    }
    prog["blocks"][bid] = entry
    prog["protocol_sha256"] = proto_hash
    _save_progress(prog)
    if verbose:
        print(f"  [{bid}] n={n} {elapsed:.1f}s unresolved={entry['n_unresolved']} "
              f"degen={entry['n_degenerate']} bound_bad={entry['n_bound_bad']}", flush=True)
    return entry


def run_campaign(resume: bool = True, verbose: bool = True, limit_blocks: int = 0) -> dict:
    """Run (or resume) the whole campaign.  ``limit_blocks`` > 0 runs only that many
    missing blocks (used by tests / shakedown); 0 means all."""
    proto = P.load_frozen_protocol()
    proto_hash = proto["protocol_sha256"]
    contract = run_environment_contract()
    if verbose:
        print(f"protocol {proto_hash[:16]}... certifiable={contract.certifiable}", flush=True)
        print(f"counts: {proto['counts']}", flush=True)
    prog = _load_progress() if resume else {"protocol_sha256": proto_hash, "blocks": {}}
    if prog.get("protocol_sha256") not in (None, proto_hash):
        raise ValueError("checkpoint progress belongs to a different protocol; "
                         "clear checkpoints or resume with the matching protocol")
    prog["protocol_sha256"] = proto_hash
    specs = list(block_specs(proto))
    done = 0
    t0 = time.perf_counter()
    for bid, kind, M, N, recs in specs:
        existing = prog["blocks"].get(bid)
        if existing and existing.get("status") == "complete" \
                and existing.get("protocol_sha256") == proto_hash:
            continue
        run_block(bid, kind, M, N, recs, contract, proto_hash, prog, verbose)
        done += 1
        if limit_blocks and done >= limit_blocks:
            break
    n_complete = sum(1 for b in prog["blocks"].values() if b.get("status") == "complete")
    summary = {
        "protocol_sha256": proto_hash,
        "n_blocks_total": len(specs),
        "n_blocks_complete": n_complete,
        "n_blocks_run_this_call": done,
        "elapsed_s_this_call": time.perf_counter() - t0,
        "complete": n_complete == len(specs),
    }
    (P.RESULTS_DIR / "campaign_run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"blocks complete {n_complete}/{len(specs)}; ran {done} this call; "
              f"{summary['elapsed_s_this_call']:.1f}s", flush=True)
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    ap.add_argument("--limit-blocks", type=int, default=0)
    args = ap.parse_args()
    run_campaign(resume=not args.fresh, limit_blocks=args.limit_blocks)