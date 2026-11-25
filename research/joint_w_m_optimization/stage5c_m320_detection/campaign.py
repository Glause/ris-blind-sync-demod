"""Stage 5C: resumable multi-process campaign runner for M=320/N=3200.

Engineering requirements implemented here:
* ProcessPoolExecutor (NOT threads: the core is Fraction-heavy), Windows-spawn safe with a
  TOP-LEVEL worker function; each worker initializes and verifies its own R1.4.1 environment
  contract; no shared mutable GLRT state; BLAS threads pinned to 1 to avoid oversubscription.
* The MAIN process alone writes checkpoints: per-block compressed npz, atomic tmp+replace,
  block SHA256, protocol-hash binding; resume skips completed blocks; failed records are kept
  separately (a single failure never discards a batch); re-runs never recompute done records.
* H0 persisted in chunks of <=25 records; H1 in per-mode/SNR blocks.
* Per record: seed, hyp, M/N, snr/mode/rep, y/x SHA256, T_exact, k_hat, certification status,
  solved/pruned windows, the five detector statistics, EXTERNAL wall-clock of the full GLRT
  call (formal runtime), internal timings, requested vs used sweep impl, inner-route counts,
  accelerated sweep counters, and (H1) k_true / true sequence (evaluation only) / recovery.

The formal 16603-record campaign is NOT started by this module's default invocation in the
preparation round; run_campaign(...) is provided and gated by author authorization.
"""
from __future__ import annotations

import os
# Pin BLAS/OpenMP threads BEFORE numpy is imported (also applies in spawned workers).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..stage4_detection_r1.baselines import (
    DETECTOR_NAMES, energy_detector_statistic, genie_phase_aware_statistic,
    matched_filter_statistic,
)
from ..stage4_detection_r1.glrt import gauge_align, glrt_detect
from ..stage4_detection_r1.run_smoke import _sha
from ..stage4_detection_r1.simulation import h0_record, h1_record, lfm_reference
from ..stage3b_r1_4_1.environment import run_environment_contract
from . import protocol as P

CKPT_DIR = P.RESULTS_DIR / "checkpoints"
PROGRESS_PATH = P.RESULTS_DIR / "campaign_progress.json"
H0_CHUNK = 25
CERTIFIED = ("CERTIFIED_UNIQUE", "CERTIFIED_TIED_MIN_K")

#: Per-record lifecycle states (P1-01).
SUCCESS = "SUCCESS"          # generated AND GLRT certified (UNIQUE or TIED_MIN_K)
FAILED = "FAILED"            # exception during computation; retryable with the SAME seed
UNCERTIFIED = "UNCERTIFIED"  # computed but GLRT not in CERTIFIED; blocked, awaits author


class IntegrityError(RuntimeError):
    """Checkpoint / progress / protocol integrity violation; refuse to proceed."""


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_checkpoint(bid, entry, proto_hash, expected_n):
    """P1-02: recompute the checkpoint SHA256 and cross-check metadata BEFORE trusting it.

    Raises IntegrityError if the file is missing, the manifest SHA differs from the actual
    file bytes, the protocol hash differs, or the record count differs.  Never silently
    skips and never overwrites a corrupt file.
    """
    path = CKPT_DIR / f"{bid}.npz"
    if not path.exists():
        raise IntegrityError(f"checkpoint missing for block {bid}")
    if entry is None:
        raise IntegrityError(f"no progress entry for block {bid}")
    if entry.get("protocol_sha256") != proto_hash:
        raise IntegrityError(f"block {bid} protocol hash mismatch")
    actual = _sha_file(path)
    if entry.get("sha256") != actual:
        raise IntegrityError(f"block {bid} checkpoint SHA256 mismatch "
                             f"(manifest {entry.get('sha256')} != actual {actual})")
    if entry.get("n_records") != expected_n:
        raise IntegrityError(f"block {bid} record count {entry.get('n_records')} != {expected_n}")
    return path

_CONTRACT = None


def _init_worker():
    global _CONTRACT
    _CONTRACT = run_environment_contract()


def block_specs(proto):
    """Yield (bid, family, records) with records = list of worker specs."""
    for family, n in (("h0calib", proto["n_calib"]), ("h0test", proto["n_test"])):
        seeds = list(P.iter_h0(family))
        for c0 in range(0, n, H0_CHUNK):
            chunk = seeds[c0:c0 + H0_CHUNK]
            bid = f"{family}__{c0 // H0_CHUNK:04d}"
            recs = [{"seed": s, "hyp": "h0", "family": family, "i": i,
                     "M": proto["M"], "N": proto["N"], "snr": None, "mode": None,
                     "rep": None, "sweep_impl": proto["sweep_impl_default"]}
                    for s, i in chunk]
            yield bid, family, recs
    for mode in proto["modes"]:
        for snr in proto["snrs_db"]:
            bid = f"h1__{mode}__{snr}"
            recs = [{"seed": P.seed_for(P.SEED_PREFIX, "h1", mode, snr, rep),
                     "hyp": "h1", "family": "h1", "i": rep, "M": proto["M"],
                     "N": proto["N"], "snr": snr, "mode": mode, "rep": rep,
                     "sweep_impl": proto["sweep_impl_default"]}
                    for rep in range(proto["h1_replicates"])]
            yield bid, "h1", recs


def measure_one(spec):
    """TOP-LEVEL worker: one record, full GLRT wall-clock, all required fields."""
    global _CONTRACT
    if _CONTRACT is None:
        _CONTRACT = run_environment_contract()
    M, N = int(spec["M"]), int(spec["N"])
    seed = int(spec["seed"])
    cnt = {}
    try:
        if spec["hyp"] == "h0":
            y, h0 = h0_record(M, N, sigma2=P.SIGMA2, seed=seed)
            x = lfm_reference(M, 8e-6, 10e6)
            m_side = h0.genie_m_samplewise
            k_true = None
            m_true = None
        else:
            y, x, tr = h1_record(M, N, snr_db=float(spec["snr"]), sigma2=P.SIGMA2,
                                 mode=spec["mode"], seed=seed)
            m_side = tr.m_true_samplewise
            k_true = int(tr.k_true)
            m_true = np.asarray(tr.m_true_samplewise, dtype=np.complex128)
        t0 = time.perf_counter()
        r = glrt_detect(y, x, contract=_CONTRACT, sweep_impl=spec["sweep_impl"],
                        sweep_counters=cnt)
        wall = time.perf_counter() - t0
        stats = {"matched_filter": matched_filter_statistic(y, x),
                 "energy_detector": energy_detector_statistic(y, x),
                 "glrt_T": r.T, "glrt_rho": r.rho,
                 "genie_phase_aware": genie_phase_aware_statistic(y, x, m_side)}
        # P2-01: distinguish requested / selected / ACTUAL inner routes.  At B=M>8 with a
        # complex gain and enumeration disabled, the only inner routes are the selected
        # sweep, the tightness certificate, or failure.  The accelerated sweep contributes
        # exactly B to counters["n_blocks"] per call, so its call count is n_blocks // M;
        # tightness-certified windows never call the sweep and are the residual.
        selected = r.inner_route_policy.get("sweep_impl_used")
        sc = dict(r.inner_route_policy.get("sweep_counters", {}))
        certified_solved = int(r.n_windows_exact_solved) - int(r.n_inner_uncertified)
        if selected == "accelerated":
            n_accel = int(sc.get("n_blocks", 0)) // M
            n_ref = 0
        else:
            n_accel = 0
            n_ref = certified_solved   # upper bound; tightness split not observable here
        n_tight = max(0, certified_solved - n_accel - n_ref)
        rec = {
            "seed": seed, "hyp": spec["hyp"], "family": spec["family"], "i": spec["i"],
            "M": M, "N": N, "snr": spec["snr"], "mode": spec["mode"], "rep": spec["rep"],
            "y_sha256": _sha(y), "x_sha256": _sha(x),
            "T_exact": r.T_exact, "T": r.T, "rho": r.rho,
            "k_hat": int(r.k_hat), "certification_status": r.certification_status,
            "record_status": SUCCESS if r.certification_status in CERTIFIED else UNCERTIFIED,
            "n_retries": int(spec.get("n_retries", 0)),
            "safety_level": r.safety_level,
            "degenerate_flags": list(r.degenerate_flags),
            "n_windows_scored": int(r.n_windows_scored),
            "n_windows_exact_solved": int(r.n_windows_exact_solved),
            "n_windows_valid_pruned": int(r.n_windows_valid_pruned),
            "n_inner_uncertified": int(r.n_inner_uncertified),
            "stats": stats,
            "glrt_wall_s": wall,
            "timings_s": dict(r.timings_s),
            "sweep_impl_requested": spec["sweep_impl"],
            "sweep_impl_selected": selected,
            "sweep_impl_used": selected,
            "sweep_counters": sc,
            "n_accelerated_sweep_calls": n_accel,
            "n_reference_sweep_calls": n_ref,
            "n_tightness_certificate_calls": n_tight,
            "error": None,
        }
        if spec["hyp"] == "h1":
            a, _ = gauge_align(r.symbols_raw)
            b, _ = gauge_align(m_true)
            rec.update(k_true=k_true,
                       delay_correct=bool(int(r.k_hat) == k_true),
                       delay_abs_err=int(abs(int(r.k_hat) - k_true)),
                       ser=float(np.mean(a != b)),
                       whole_frame=bool(np.array_equal(a, b)),
                       m_true_samplewise=[complex(z) for z in m_true])
        return rec
    except Exception as exc:  # keep the batch; record the failure separately (retryable)
        return {"seed": seed, "hyp": spec["hyp"], "family": spec["family"], "i": spec["i"],
                "M": M, "N": N, "snr": spec["snr"], "mode": spec["mode"], "rep": spec["rep"],
                "error": f"{type(exc).__name__}: {exc}", "certification_status": "FAILED",
                "record_status": FAILED, "n_retries": int(spec.get("n_retries", 0))}


def _empty_arrays(n, is_h1, t_width=1):
    # P2-03: T_exact uses a DYNAMIC unicode width (max observed length), never truncated,
    # never object dtype; allow_pickle=False stays valid.
    a = {"seeds": np.zeros(n, np.int64), "y_sha": np.empty(n, "U64"),
         "x_sha": np.empty(n, "U64"), "T_exact": np.empty(n, f"U{max(1, t_width)}"),
         "cert_status": np.empty(n, "U32"), "record_status": np.empty(n, "U16"),
         "n_retries": np.zeros(n, np.int64),
         "safety": np.empty(n, "U32"),
         "degenerate": np.empty(n, "U256"),
         "k_hat": np.zeros(n, np.int64),
         "n_scored": np.zeros(n, np.int64), "n_solved": np.zeros(n, np.int64),
         "n_pruned": np.zeros(n, np.int64), "n_inner_uncert": np.zeros(n, np.int64),
         "stats": np.zeros((n, len(DETECTOR_NAMES)), np.float64),
         "glrt_wall_s": np.zeros(n, np.float64),
         "sweep_requested": np.empty(n, "U16"), "sweep_selected": np.empty(n, "U16"),
         "n_accel_calls": np.zeros(n, np.int64), "n_ref_calls": np.zeros(n, np.int64),
         "n_tight_calls": np.zeros(n, np.int64),
         "sw_events": np.zeros(n, np.int64), "sw_intervals": np.zeros(n, np.int64),
         "sw_block_visits": np.zeros(n, np.int64),
         "sw_intervals_skipped": np.zeros(n, np.int64),
         "sw_candidates_evaluated": np.zeros(n, np.int64),
         "sw_fraction_comparisons": np.zeros(n, np.int64),
         "error": np.empty(n, "U256"),
         "protocol_sha256": np.empty(n, "U64"), "block_id": np.empty(n, "U64"),
         "family": np.empty(n, "U16")}
    if is_h1:
        a.update(snr=np.zeros(n, np.float64), mode=np.empty(n, "U32"),
                 rep=np.zeros(n, np.int64), k_true=np.zeros(n, np.int64),
                 delay_correct=np.zeros(n, bool), delay_abs_err=np.zeros(n, np.int64),
                 ser=np.zeros(n, np.float64), whole_frame=np.zeros(n, bool))
    return a


def _fill_record(a, j, rec, is_h1, bid, family, proto_hash):
    a["seeds"][j] = rec["seed"]
    a["record_status"][j] = rec.get("record_status", FAILED)
    a["n_retries"][j] = rec.get("n_retries", 0)
    a["error"][j] = (rec.get("error") or "")[:256]
    a["cert_status"][j] = rec.get("certification_status", "FAILED")
    a["protocol_sha256"][j] = proto_hash
    a["block_id"][j] = bid
    a["family"][j] = family
    if rec.get("record_status") == FAILED:
        return  # leave zero-initialized stats; NEVER treated as real results
    a["y_sha"][j] = rec["y_sha256"]; a["x_sha"][j] = rec["x_sha256"]
    a["T_exact"][j] = rec["T_exact"]          # full string, no truncation
    a["safety"][j] = rec["safety_level"]
    a["degenerate"][j] = "|".join(rec["degenerate_flags"])[:256]
    a["k_hat"][j] = rec["k_hat"]
    a["n_scored"][j] = rec["n_windows_scored"]
    a["n_solved"][j] = rec["n_windows_exact_solved"]
    a["n_pruned"][j] = rec["n_windows_valid_pruned"]
    a["n_inner_uncert"][j] = rec.get("n_inner_uncertified", 0)
    for d, name in enumerate(DETECTOR_NAMES):
        a["stats"][j, d] = rec["stats"][name]
    a["glrt_wall_s"][j] = rec["glrt_wall_s"]
    a["sweep_requested"][j] = rec.get("sweep_impl_requested") or ""
    a["sweep_selected"][j] = rec.get("sweep_impl_selected") or ""
    a["n_accel_calls"][j] = rec.get("n_accelerated_sweep_calls", 0)
    a["n_ref_calls"][j] = rec.get("n_reference_sweep_calls", 0)
    a["n_tight_calls"][j] = rec.get("n_tightness_certificate_calls", 0)
    sc = rec.get("sweep_counters", {})
    a["sw_events"][j] = sc.get("n_events", 0)
    a["sw_intervals"][j] = sc.get("n_intervals", 0)
    a["sw_block_visits"][j] = sc.get("n_block_visits", 0)
    a["sw_intervals_skipped"][j] = sc.get("n_intervals_skipped", 0)
    a["sw_candidates_evaluated"][j] = sc.get("n_candidates_evaluated", 0)
    a["sw_fraction_comparisons"][j] = sc.get("n_fraction_comparisons", 0)
    if is_h1:
        a["snr"][j] = rec["snr"]; a["mode"][j] = rec["mode"]; a["rep"][j] = rec["rep"]
        a["k_true"][j] = rec["k_true"]; a["delay_correct"][j] = rec["delay_correct"]
        a["delay_abs_err"][j] = rec["delay_abs_err"]; a["ser"][j] = rec["ser"]
        a["whole_frame"][j] = rec["whole_frame"]


def _load_progress():
    if PROGRESS_PATH.exists():
        return json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    return {"protocol_sha256": None, "blocks": {}}


def _save_progress(prog):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(prog, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(PROGRESS_PATH)


def _completion_violations(a, recs, proto_hash):
    """P1-01 (2.2): explicit block-completion conditions, checked on the MERGED arrays.

    Returns a list of violated conditions (empty == complete).  A block is complete ONLY if
    every expected record is present with a valid original seed matching the protocol, no
    FAILED and no UNCERTIFIED, complete finite statistics, every certification status in the
    allowed set, the record count equals the protocol block size, and the protocol SHA256
    (both manifest-bound and per-record NPZ metadata) is correct.
    """
    v = []
    n = len(recs)
    if a["seeds"].size != n:
        v.append("record_count_mismatch")
    expected = [int(r["seed"]) for r in recs]
    if [int(s) for s in a["seeds"]] != expected:
        v.append("seed_missing_or_mismatch")
    if len(set(int(s) for s in a["seeds"])) != a["seeds"].size:
        v.append("duplicate_seed")
    if np.any(a["record_status"] == FAILED):
        v.append("has_failed")
    if np.any(a["record_status"] == UNCERTIFIED):
        v.append("has_uncertified")
    if not np.all(a["record_status"] == SUCCESS):
        v.append("non_success_record")
    if not np.all(np.isin(a["cert_status"], CERTIFIED)):
        v.append("cert_status_outside_allowed")
    if not np.all(np.isfinite(a["stats"])):
        v.append("incomplete_statistics")
    if not np.all(a["protocol_sha256"] == proto_hash):
        v.append("protocol_sha_mismatch")
    return v


def run_block(bid, family, recs, proto_hash, prog, workers):
    n = len(recs)
    is_h1 = family == "h1"
    path = CKPT_DIR / f"{bid}.npz"
    existing = prog["blocks"].get(bid)
    if existing and existing.get("protocol_sha256") not in (None, proto_hash):
        raise IntegrityError(f"block {bid} bound to a different protocol")
    # A completed block is skipped ONLY after re-verifying file existence + SHA256 + protocol.
    if existing and existing.get("status") == "complete":
        verify_checkpoint(bid, existing, proto_hash, n)
        return existing
    # Recover a partial / blocked checkpoint (hash must verify) to keep SUCCESS records.
    prior = None
    if existing and path.exists():
        verify_checkpoint(bid, existing, proto_hash, n)
        with np.load(path, allow_pickle=False) as z:
            prior = {k: z[k] for k in z.files}
        if prior["record_status"].size != n:
            raise IntegrityError(f"block {bid} prior record count != {n}")
    # Decide which indices to (re)compute: only FAILED or absent; SUCCESS kept, UNCERTIFIED
    # blocked (no auto-retry).  Retries reuse the ORIGINAL seed (recs[j] unchanged).
    need = []
    for j in range(n):
        if prior is not None and prior["record_status"][j] in (SUCCESS, UNCERTIFIED):
            continue
        need.append(j)
    specs = []
    for j in need:
        sp = dict(recs[j])
        sp["n_retries"] = (int(prior["n_retries"][j]) + 1) if prior is not None else 0
        specs.append((j, sp))
    results = {}
    if specs:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            outs = list(ex.map(measure_one, [sp for _, sp in specs]))
        for (j, _), rec in zip(specs, outs):
            results[j] = rec
    # P2-03: dynamic T_exact width over every non-FAILED value (new + kept).
    t_len = 1
    for j in range(n):
        if j in results:
            if results[j].get("record_status") != FAILED:
                t_len = max(t_len, len(results[j]["T_exact"]))
        elif prior is not None and prior["record_status"][j] != FAILED:
            t_len = max(t_len, len(str(prior["T_exact"][j])))
    a = _empty_arrays(n, is_h1, t_width=t_len)
    for j in range(n):
        if j in results:
            _fill_record(a, j, results[j], is_h1, bid, family, proto_hash)
        elif prior is not None:
            for key in a:
                if key in prior:
                    a[key][j] = prior[key][j]
            a["protocol_sha256"][j] = proto_hash
            a["block_id"][j] = bid
            a["family"][j] = family
        else:
            _fill_record(a, j, {"seed": recs[j]["seed"], "record_status": FAILED,
                                "error": "missing record", "certification_status": "FAILED"},
                         is_h1, bid, family, proto_hash)
    failures, uncert = [], []
    for j in range(n):
        st = str(a["record_status"][j])
        if st == FAILED:
            failures.append({"seed": int(a["seeds"][j]), "error": str(a["error"][j]),
                             "n_retries": int(a["n_retries"][j])})
        elif st == UNCERTIFIED:
            uncert.append({"seed": int(a["seeds"][j]),
                           "certification_status": str(a["cert_status"][j])})
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CKPT_DIR / f"{bid}.tmp.npz"
    np.savez_compressed(tmp, **a)
    tmp.replace(path)
    sha = _sha_file(path)
    violations = _completion_violations(a, recs, proto_hash)
    if uncert:
        status = "blocked"
    elif failures:
        status = "partial"
    elif violations:
        status = "incomplete"
    else:
        status = "complete"
    entry = {"status": status, "protocol_sha256": proto_hash, "sha256": sha,
             "n_records": n, "n_failed": len(failures), "n_uncertified": len(uncert),
             "failures": failures, "uncertified": uncert,
             "completion_violations": violations}
    prog["blocks"][bid] = entry
    _save_progress(prog)
    return entry


def run_campaign(workers=8, resume=True, limit_blocks=0, families=None, verbose=True):
    proto = P.load_frozen_protocol()
    prog = _load_progress() if resume else {"protocol_sha256": None, "blocks": {}}
    if prog.get("protocol_sha256") not in (None, proto["protocol_sha256"]):
        raise ValueError("progress bound to a different protocol; refusing to mix")
    prog["protocol_sha256"] = proto["protocol_sha256"]
    done = 0
    for bid, family, recs in block_specs(proto):
        if families and family not in families:
            continue
        if limit_blocks and done >= limit_blocks:
            break
        t0 = time.perf_counter()
        entry = run_block(bid, family, recs, proto["protocol_sha256"], prog, workers)
        done += 1
        if verbose:
            print(f"[{bid}] n={entry['n_records']} failed={entry['n_failed']} "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)
    return prog


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-blocks", type=int, default=0)
    ap.add_argument("--families", type=str, default="")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    fam = set(args.families.split(",")) if args.families else None
    run_campaign(workers=args.workers, resume=not args.no_resume,
                 limit_blocks=args.limit_blocks, families=fam)