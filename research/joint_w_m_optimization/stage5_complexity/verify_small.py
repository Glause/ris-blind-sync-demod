"""Stage 5A (research only): small-scale verification of the candidate accelerations.

Covers the task book's required matrix: M=1..8, many legal QPSK sequences, integer delays,
pure noise, signal, boundary windows, identical and tied optima.  Checks:

1. accelerated sweep == reference sweep (exact Fraction j_star, symbols, n_tied);
2. accelerated sweep == 4^B enumeration (independent oracle) for M<=6;
3. admissibility U >= J* for sum_moduli and groupwise(G) bounds;
4. tightness U/J* under random-phase (H0-like) vs coherent (H1-like) correlations;
5. a prune-rate proxy on synthetic H0/H1 window sets (incumbent = max exact J*);
6. triangle modulus bound <= component modulus bound;
7. small-scale timing reference vs accelerated (B<=64, NOT a M=320 profiling run).

Deterministic (fixed seeds).  Writes results/verify_small.json.  No production code is
modified and no formal experiment data is touched.
"""
from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..model import QPSK_ALPHABET
from ..stage3b_r1_2.exact_phase_sweep import exact_complex_window_optimum_sweep
from ..stage3b_r1_2.exact_rational import exact_complex_window_optimum
from . import bounds_lab as BL
from .sweep_accel import exact_sweep_accelerated

OUT = Path(__file__).resolve().parent / "results"
SEED = 20261123


def _dyadic_complex(rng, M, scale=1 << 10):
    re = rng.integers(-scale, scale + 1, M) / scale
    im = rng.integers(-scale, scale + 1, M) / scale
    return [complex(a, b) for a, b in zip(re, im)]


def _coherent_complex(rng, M, scale=1 << 10):
    amps = rng.integers(1, scale + 1, M) / scale
    m = rng.choice(QPSK_ALPHABET, M)
    return [complex(a * q) for a, q in zip(amps, m)]


def _c_rows(rng, M, n_each=12):
    rows = []
    for _ in range(n_each):
        rows.append(("noise", _dyadic_complex(rng, M)))
    for _ in range(n_each):
        rows.append(("signal", _coherent_complex(rng, M)))
    # boundary / degenerate / tie cases
    rows.append(("all_zero", [complex(0, 0)] * M))
    rows.append(("real_axis", [complex(float(i + 1), 0) for i in range(M)]))
    rows.append(("imag_axis", [complex(0, float(i + 1)) for i in range(M)]))
    rows.append(("diag_tie", [complex(1, 1)] * M))          # |R|=|I| at t=0
    rows.append(("cancel", [complex(1, 0), complex(-1, 0)] + [complex(0, 0)] * (M - 2)))
    rows.append(("single", [complex(3, 4)] + [complex(0, 0)] * (M - 1)))
    return rows


def check_sweep_equivalence(rng):
    n = 0
    mism = []
    for M in range(1, 9):
        for tag, row in _c_rows(rng, M):
            e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
            rj, rs, rt, _ = exact_complex_window_optimum_sweep(row, e_x)
            aj, as_, at, _ = exact_sweep_accelerated(row, e_x)
            n += 1
            if rj != aj or rt != at or not np.array_equal(rs, as_):
                mism.append((M, tag, str(rj), str(aj)))
            # independent 4^B oracle for small M
            if M <= 6:
                oj = exact_complex_window_optimum(row, e_x).j_star
                if oj != aj:
                    mism.append((M, tag + "/enum", str(oj), str(aj)))
    return {"n_cases": n, "n_mismatch": len(mism), "mismatches": mism[:10]}


def check_admissibility(rng):
    n = 0
    viol = []
    ratios = {"noise": {"sum": [], "g2": [], "g4": []},
              "signal": {"sum": [], "g2": [], "g4": []}}
    for M in range(1, 9):
        for tag, row in _c_rows(rng, M):
            e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
            j = BL.exact_jstar(row, e_x)
            us = BL.bound_sum_moduli(row, e_x)
            g2 = BL.bound_groupwise(row, e_x, max(1, min(2, M)))
            g4 = BL.bound_groupwise(row, e_x, max(1, min(4, M)))
            n += 1
            for name, u in (("sum", us), ("g2", g2), ("g4", g4)):
                if u < j:
                    viol.append((M, tag, name, str(u), str(j)))
            if tag in ratios and j > 0:
                ratios[tag]["sum"].append(float(us / j))
                ratios[tag]["g2"].append(float(g2 / j))
                ratios[tag]["g4"].append(float(g4 / j))
    summ = {t: {k: (float(np.mean(v)) if v else None) for k, v in d.items()}
            for t, d in ratios.items()}
    return {"n_cases": n, "n_violations": len(viol), "violations": viol[:10],
            "mean_U_over_Jstar": summ}


def check_prune_proxy(rng, M=16, L=200):
    """Synthetic H0/H1 window sets with a SEQUENTIAL incumbent (mirrors BnB phase 2):
    visit windows in descending U; solve (exact J*) until U < incumbent, then prune the
    rest.  NOTE: absolute prune rates are M- and policy-dependent and do NOT reproduce the
    frozen production M=320 figure (10.3%); this is a qualitative small-M illustration of
    how a tighter bound lowers the solved fraction."""
    out = {}
    for hyp in ("h0", "h1"):
        rows = []
        for k in range(L):
            if hyp == "h0":
                rows.append(_dyadic_complex(rng, M))
            else:
                rows.append(_coherent_complex(rng, M) if k == L // 2
                            else _dyadic_complex(rng, M))
        e_x = Fraction(1)
        js = [BL.exact_jstar(r, e_x) for r in rows]
        res = {}
        for name, fn in (("sum_moduli", lambda r: BL.bound_sum_moduli(r, e_x)),
                         ("groupwise_G4", lambda r: BL.bound_groupwise(r, e_x, 4)),
                         ("groupwise_G8", lambda r: BL.bound_groupwise(r, e_x, 8))):
            us = [fn(r) for r in rows]
            order = sorted(range(L), key=lambda k: us[k], reverse=True)
            inc = None
            solved = 0
            for k in order:
                if inc is not None and us[k] < inc:
                    break                      # remaining all have U <= us[k] < inc
                solved += 1
                inc = js[k] if inc is None else max(inc, js[k])
            res[name] = {"solved_fraction": solved / L,
                         "prune_fraction": 1 - solved / L}
        out[hyp] = res
    return out


def check_modulus_bounds(rng):
    c = np.array(_dyadic_complex(rng, 64), dtype=np.complex128)
    err = np.full(64, 1e-12)
    comp = BL.bound_component(c, err, 1.0)
    tri = BL.bound_triangle(c, err, 1.0)
    return {"n": 64, "triangle_le_component_everywhere": bool(np.all(tri <= comp + 1e-15)),
            "mean_component_over_triangle": float(np.mean(comp / tri))}


def check_timing(rng, B=64, reps=5):
    row = _dyadic_complex(rng, B)
    e_x = Fraction(1)
    t0 = time.perf_counter()
    for _ in range(reps):
        exact_complex_window_optimum_sweep(row, e_x)
    t_ref = (time.perf_counter() - t0) / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        exact_sweep_accelerated(row, e_x)
    t_acc = (time.perf_counter() - t0) / reps
    return {"B": B, "reps": reps, "reference_s": t_ref, "accelerated_s": t_acc,
            "speedup": t_ref / t_acc if t_acc > 0 else None}


def main() -> int:
    rng = np.random.default_rng(SEED)
    res = {
        "stage": "5A-verify-small", "seed": SEED,
        "sweep_equivalence": check_sweep_equivalence(rng),
        "admissibility": check_admissibility(rng),
        "prune_proxy_M16_L200": check_prune_proxy(rng),
        "modulus_bounds": check_modulus_bounds(rng),
        "timing_B64": check_timing(rng),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify_small.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print("sweep equivalence:", res["sweep_equivalence"]["n_cases"], "cases,",
          res["sweep_equivalence"]["n_mismatch"], "mismatch")
    print("admissibility:", res["admissibility"]["n_cases"], "cases,",
          res["admissibility"]["n_violations"], "violations")
    print("mean U/J*:", json.dumps(res["admissibility"]["mean_U_over_Jstar"]))
    print("prune proxy:", json.dumps(res["prune_proxy_M16_L200"]))
    print("modulus:", res["modulus_bounds"])
    print("timing:", res["timing_B64"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())