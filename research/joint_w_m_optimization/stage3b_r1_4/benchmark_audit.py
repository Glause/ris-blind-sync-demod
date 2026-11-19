"""Stage 3B-R1.4, task 2.6: audit the historical R1.1 inner-certification statistic.

The question
------------
R1.3's benchmark recorded R1.1's inner certification as

    "inner_certified": bool(r.candidates[0].j_exact_is_optimum)

but ``candidates`` is ``tuple(solved)`` -- the solved windows **in the order they were
solved** (descending ``U_upper``) -- while the returned window is ``r.k == best.k``.
So ``candidates[0]`` is the *first solved* window, which equals the winner only when
exactly one window was solved.  Whenever the search solved several windows and the
winner was not the first, the statistic describes a different window than the result.

This module re-runs R1.1 on the **same frozen seeds** as the R1.3 benchmark and computes
the statistic both ways, so the size of the error is measured rather than argued.

It does not modify R1.3's benchmark or its results.  The corrected statistic is written
to ``stage3b_r1_4/results/`` and the historical file is left byte-for-byte alone, as
task 2.6 requires.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

R14_DIR = Path(__file__).resolve().parent
RESULTS_DIR = R14_DIR / "results"
R13_RESULTS = R14_DIR.parent / "stage3b_r1_3" / "results"

__all__ = ["audit_r11_inner_certification", "winner_candidate"]


def winner_candidate(r11_result):
    """The candidate whose ``k`` equals the returned ``k`` -- the correct extraction.

    Returns ``None`` if no solved candidate matches, which would itself be a defect
    (the returned window must have been solved).
    """
    for c in r11_result.candidates:
        if int(c.k) == int(r11_result.k):
            return c
    return None


def audit_r11_inner_certification(verbose: bool = True) -> dict:
    """Re-run R1.1 on the R1.3 benchmark's frozen cells and compare both statistics."""
    from ..model import GainModel
    from ..stage3b_r1_3.benchmark import CONFIGS, N_RECORDS, make_record
    from ..stage3b_r1_1.certified_bnb import certified_bnb_r1_1

    hist_path = R13_RESULTS / "r1_3_benchmark.json"
    hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else None

    rows = []
    n_records = 0
    n_first_is_winner = 0
    n_multi_solved = 0
    cert_first = 0
    cert_winner = 0
    disagreements = []
    for cfg in CONFIGS:
        for gm_name in ("complex", "positive_real"):
            gm = GainModel(gm_name)
            for snr in cfg["snrs"]:
                for i in range(N_RECORDS):
                    rec, x, seg = make_record(cfg, gm_name, float(snr), i)
                    r = certified_bnb_r1_1(rec.y, x, seg, gm)
                    w = winner_candidate(r)
                    if w is None:
                        disagreements.append({
                            "config": cfg["name"], "gain_model": gm_name,
                            "snr_db": float(snr), "record_index": i,
                            "problem": "no solved candidate matches the returned k",
                            "returned_k": int(r.k)})
                        continue
                    first = r.candidates[0]
                    a = bool(first.j_exact_is_optimum)
                    b = bool(w.j_exact_is_optimum)
                    n_records += 1
                    cert_first += a
                    cert_winner += b
                    n_first_is_winner += (int(first.k) == int(r.k))
                    n_multi_solved += (len(r.candidates) > 1)
                    row = {"config": cfg["name"], "gain_model": gm_name,
                           "snr_db": float(snr), "record_index": i,
                           "seed": rec.seed, "returned_k": int(r.k),
                           "n_solved": len(r.candidates),
                           "first_solved_k": int(first.k),
                           "first_is_winner": int(first.k) == int(r.k),
                           "inner_certified_candidates0": a,
                           "inner_certified_winner": b,
                           "evidence_candidates0": first.optimum_evidence,
                           "evidence_winner": w.optimum_evidence,
                           "status": r.status}
                    rows.append(row)
                    if a != b:
                        disagreements.append(row)
                    if verbose:
                        print(f"  {cfg['name']:<22} {gm_name:<13} snr={snr:>5} i={i} "
                              f"solved={len(r.candidates):>3} k={r.k:<5} "
                              f"first_k={first.k:<5} cert[0]={a} cert[winner]={b}"
                              + ("   <-- DISAGREE" if a != b else ""), flush=True)

    per_cell = {}
    for row in rows:
        key = f"{row['config']}|{row['gain_model']}"
        d = per_cell.setdefault(key, {"n": 0, "cert_candidates0": 0,
                                      "cert_winner": 0, "multi_solved": 0,
                                      "first_is_winner": 0})
        d["n"] += 1
        d["cert_candidates0"] += row["inner_certified_candidates0"]
        d["cert_winner"] += row["inner_certified_winner"]
        d["multi_solved"] += (row["n_solved"] > 1)
        d["first_is_winner"] += row["first_is_winner"]

    payload = {
        "purpose": ("Audit of the R1.3 benchmark's R1.1 inner-certification statistic: "
                    "candidates[0] (first solved) versus the candidate matching r.k "
                    "(the returned winner). R1.3's files are NOT modified."),
        "n_records": n_records,
        "n_multi_solved": n_multi_solved,
        "n_first_is_winner": n_first_is_winner,
        "inner_certified_by_candidates0": cert_first,
        "inner_certified_by_winner": cert_winner,
        "statistic_was_wrong": cert_first != cert_winner,
        "n_disagreements": len(disagreements),
        "disagreements": disagreements,
        "per_cell": per_cell,
        "rows": rows,
        "historical_r13_benchmark_sha256": (
            hashlib.sha256(hist_path.read_bytes()).hexdigest()
            if hist_path.exists() else None),
        "historical_r13_reported_r11_inner_certified": (
            sum(v["inner_certified"]["r1_1"] for v in hist["summary"].values())
            if hist else None),
        "git_head": _git_head(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "r11_statistic_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _git_head() -> str:
    import subprocess
    try:
        return subprocess.run(("git", "rev-parse", "HEAD"), capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:
        return "<unavailable>"


def main() -> int:
    p = audit_r11_inner_certification()
    print(f"\nwrote {RESULTS_DIR / 'r11_statistic_audit.json'}")
    print(f"  records={p['n_records']}  multi_solved={p['n_multi_solved']}  "
          f"first_is_winner={p['n_first_is_winner']}")
    print(f"  inner_certified by candidates[0] = {p['inner_certified_by_candidates0']}")
    print(f"  inner_certified by winner        = {p['inner_certified_by_winner']}")
    print(f"  statistic_was_wrong = {p['statistic_was_wrong']}  "
          f"n_disagreements = {p['n_disagreements']}")
    print(f"  R1.3 report had claimed          = "
          f"{p['historical_r13_reported_r11_inner_certified']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
