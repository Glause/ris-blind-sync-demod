"""Stage 5A-R1 (research only): small-scale verification of the certified accelerations.

R1 changes:
* P1-01: complexity is verified EMPIRICALLY via profiling counters (n_block_visits must scale
  ~O(B), not O(B^2)), in addition to the B=64 wall-clock timing (which alone is not a
  complexity proof).
* P1-02: all admissibility checks compare in the STRICT rational domain (U >= J* as
  Fractions, no float tolerance); sqrt envelopes are checked against a high-precision
  independent reference (decimal) and by the exact inequality env^2 >= x.
* P2-02: the H0/H1 groupwise control is redesigned: multiple independent window sets, several
  M and G, Rayleigh-amplitude/uniform-phase (H0-like) and coherent (H1-like) correlations,
  exact J* per window, U/J* distributions, a COMMON sequential visit rule, actual exact-solve
  counts, and groupwise bound-cost accounting.  Synthetic prune rates are NOT formal M=320
  performance evidence.
* P2-01: a unified cost model C_total = C_bound(M,G) + S * C_sweep(M) is evaluated for the four
  combinations (orig/accel sweep x orig/groupwise bound) using the MEASURED solve counts S.

Deterministic (fixed seeds).  Writes results/verify_small.json.  No production code modified,
no formal experiment data touched, no large-scale M=320 profiling.
"""
from __future__ import annotations

import json
import math
import time
from decimal import Decimal, getcontext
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


def _rayleigh_complex(rng, M):
    """H0-like: Rayleigh amplitude, uniform phase (proper complex Gaussian)."""
    w = (rng.normal(size=M) + 1j * rng.normal(size=M)) / math.sqrt(2)
    return [complex(z) for z in w]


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
    rows.append(("all_zero", [complex(0, 0)] * M))
    rows.append(("real_axis", [complex(float(i + 1), 0) for i in range(M)]))
    rows.append(("imag_axis", [complex(0, float(i + 1)) for i in range(M)]))
    rows.append(("diag_tie", [complex(1, 1)] * M))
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
            if M <= 6:
                oj = exact_complex_window_optimum(row, e_x).j_star
                if oj != aj:
                    mism.append((M, tag + "/enum", str(oj), str(aj)))
    return {"n_cases": n, "n_mismatch": len(mism), "mismatches": mism[:10]}


def check_complexity_scaling(rng):
    """P1-01: empirical counters.  n_block_visits must be ~O(B) (each block flips <=once),
    independent of interval count; the old per-event full scan would give ~O(B^2)."""
    rows = []
    for B in (16, 32, 64, 128, 256):
        row = _rayleigh_complex(rng, B)
        e_x = Fraction(1)
        st = {}
        t0 = time.perf_counter()
        exact_sweep_accelerated(row, e_x, stats=st)
        t_acc = time.perf_counter() - t0
        t0 = time.perf_counter()
        exact_complex_window_optimum_sweep(row, e_x)
        t_ref = time.perf_counter() - t0
        rows.append({"B": B, "n_events": st["n_events"], "n_intervals": st["n_intervals"],
                     "n_block_visits": st["n_block_visits"],
                     "visits_over_B": st["n_block_visits"] / B,
                     "n_intervals_skipped": st["n_intervals_skipped"],
                     "accel_s": t_acc, "ref_s": t_ref,
                     "speedup": t_ref / t_acc if t_acc > 0 else None})
    # linearity check: visits/B should stay ~constant (<=1), NOT grow with B
    ratios = [r["visits_over_B"] for r in rows]
    return {"rows": rows, "visits_over_B_max": max(ratios),
            "block_visits_le_B_everywhere": all(r["n_block_visits"] <= r["B"] for r in rows),
            "note": "n_block_visits ~ O(B) confirms O(B log B) total; B=64 timing alone is not a complexity proof"}


def check_sqrt_upper(rng):
    """P1-02: env^2 >= x exactly (rational), and env close to a high-precision decimal ref."""
    getcontext().prec = 60
    n = 0
    viol = []
    worst_rel = 0.0
    vals = [Fraction(0), Fraction(1), Fraction(1, 3), Fraction(2), Fraction(10 ** 30, 7),
            Fraction(7, 10 ** 30), Fraction(123456789, 987654321)]
    for _ in range(60):
        vals.append(Fraction(int(rng.integers(1, 10 ** 12)), int(rng.integers(1, 10 ** 12))))
    for x in vals:
        env = BL.sqrt_upper(x)
        n += 1
        if env * env < x:
            viol.append(str(x))
        if x > 0:
            ref = (Decimal(x.numerator) / Decimal(x.denominator)).sqrt()
            rel = float(Decimal(env.numerator) / Decimal(env.denominator) - ref) / float(ref)
            worst_rel = max(worst_rel, rel)
    return {"n_cases": n, "n_violations": len(viol), "violations": viol[:5],
            "worst_relative_overestimate": worst_rel}


def check_admissibility(rng):
    """P1-02: strict rational U >= J* (no float tolerance)."""
    n = 0
    viol = []
    ratios = {"noise": {"sum": [], "g2": [], "g4": []},
              "signal": {"sum": [], "g2": [], "g4": []}}
    for M in range(1, 9):
        for tag, row in _c_rows(rng, M):
            e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
            j = BL.exact_jstar(row, e_x)
            us = BL.bound_sum_moduli(row, e_x)
            g2 = BL.bound_groupwise(row, e_x, min(2, M))
            g4 = BL.bound_groupwise(row, e_x, min(4, M))
            n += 1
            for name, u in (("sum", us), ("g2", g2), ("g4", g4)):
                if u < j:                      # exact Fraction comparison
                    viol.append((M, tag, name, str(u), str(j)))
            if tag in ratios and j > 0:
                ratios[tag]["sum"].append(float(us / j))
                ratios[tag]["g2"].append(float(g2 / j))
                ratios[tag]["g4"].append(float(g4 / j))
    summ = {t: {k: (float(np.mean(v)) if v else None) for k, v in d.items()}
            for t, d in ratios.items()}
    return {"n_cases": n, "n_violations": len(viol), "violations": viol[:10],
            "mean_U_over_Jstar": summ, "comparison": "strict rational (Fraction), no tolerance"}


def check_modulus_bounds(rng):
    c = np.array(_dyadic_complex(rng, 64), dtype=np.complex128)
    err = np.full(64, 1e-12)
    comp = BL.bound_component(c, err, 1.0)
    tri = BL.bound_triangle(c, err, 1.0)
    tc = BL.bound_triangle_certified(c, err)
    cc = BL.bound_component_certified(c, err)
    cert_le = all(t <= k for t, k in zip(tc, cc))          # exact Fraction
    return {"n": 64, "float_triangle_le_component": bool(np.all(tri <= comp + 1e-15)),
            "certified_triangle_le_component_exact": cert_le,
            "mean_component_over_triangle": float(np.mean(comp / tri))}


def _sequential_solved(us, js):
    """Common visit rule: descending U; solve until U < incumbent; return #solved."""
    order = sorted(range(len(us)), key=lambda k: us[k], reverse=True)
    inc = None
    solved = 0
    for k in order:
        if inc is not None and us[k] < inc:
            break
        solved += 1
        inc = js[k] if inc is None else max(inc, js[k])
    return solved


def check_groupwise_control(rng, Ms=(8, 16, 32), Gs=(2, 4), n_sets=2, L=100):
    """P2-02 redesigned H0/H1 control + P2-01 four-combination cost model (small-M, synthetic)."""
    out = []
    for M in Ms:
        for hyp in ("h0", "h1"):
            for s in range(n_sets):
                rows = []
                for k in range(L):
                    if hyp == "h0":
                        rows.append(_rayleigh_complex(rng, M))
                    else:
                        rows.append(_coherent_complex(rng, M) if k == L // 2
                                    else _rayleigh_complex(rng, M))
                e_x = Fraction(1)
                js = [BL.exact_jstar(r, e_x) for r in rows]
                us_sum = [BL.bound_sum_moduli(r, e_x) for r in rows]
                S_sum = _sequential_solved(us_sum, js)
                noise_idx = [k for k in range(L) if not (hyp == "h1" and k == L // 2)]
                rat_sum = [float(us_sum[k] / js[k]) for k in noise_idx if js[k] > 0]
                # cost proxies (rational-op counts); constants/Fraction bits NOT modelled
                c_sweep_orig = M * M
                c_sweep_accel = M * max(1, math.log2(M))
                c_bound_sum = M
                base = {"M": M, "hyp": hyp, "set": s, "L": L,
                        "S_sum": S_sum, "solved_frac_sum": S_sum / L,
                        "U_over_J_mean_sum": float(np.mean(rat_sum)) if rat_sum else None,
                        "U_over_J_p90_sum": float(np.percentile(rat_sum, 90)) if rat_sum else None}
                for G in Gs:
                    if G > M:
                        continue
                    us_g = [BL.bound_groupwise(r, e_x, G) for r in rows]
                    S_g = _sequential_solved(us_g, js)
                    rat_g = [float(us_g[k] / js[k]) for k in noise_idx if js[k] > 0]
                    c_bound_g_orig = G * (M / G) ** 2          # = M^2/G
                    c_bound_g_accel = G * (M / G) * max(1, math.log2(M / G))
                    tot = {
                        "orig_sweep_orig_bound": L * c_bound_sum + S_sum * c_sweep_orig,
                        "accel_sweep_orig_bound": L * c_bound_sum + S_sum * c_sweep_accel,
                        "orig_sweep_group_bound": L * c_bound_g_orig + S_g * c_sweep_orig,
                        "accel_sweep_group_bound": L * c_bound_g_accel + S_g * c_sweep_accel,
                    }
                    base[f"G{G}"] = {
                        "S_g": S_g, "solved_frac_g": S_g / L,
                        "U_over_J_mean_g": float(np.mean(rat_g)) if rat_g else None,
                        "group_sweep_calls": L * G,
                        "cost_proxy": tot,
                        "net_gain_accel_group_vs_accel_orig":
                            1 - tot["accel_sweep_group_bound"] / tot["accel_sweep_orig_bound"],
                    }
                out.append(base)
    return out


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
            "speedup": t_ref / t_acc if t_acc > 0 else None,
            "note": "B=64 small-scale timing, NOT a M=320 measurement"}


def main() -> int:
    rng = np.random.default_rng(SEED)
    res = {
        "stage": "5A-R1-verify-small", "seed": SEED,
        "sweep_equivalence": check_sweep_equivalence(rng),
        "complexity_scaling": check_complexity_scaling(rng),
        "sqrt_upper": check_sqrt_upper(rng),
        "admissibility": check_admissibility(rng),
        "modulus_bounds": check_modulus_bounds(rng),
        "groupwise_control": check_groupwise_control(rng),
        "timing_B64": check_timing(rng),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify_small.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print("sweep equivalence:", res["sweep_equivalence"]["n_cases"], "cases,",
          res["sweep_equivalence"]["n_mismatch"], "mismatch")
    print("complexity scaling:", json.dumps(res["complexity_scaling"]["rows"]))
    print("sqrt_upper:", res["sqrt_upper"])
    print("admissibility:", res["admissibility"]["n_cases"], "cases,",
          res["admissibility"]["n_violations"], "violations")
    print("modulus:", res["modulus_bounds"])
    for b in res["groupwise_control"]:
        g = {k: v for k, v in b.items() if k.startswith("G")}
        print(f"  M={b['M']} {b['hyp']} set{b['set']}: S_sum={b['S_sum']} "
              f"U/J*sum={b['U_over_J_mean_sum']:.3f} | "
              + " ".join(f"{k}:S={v['S_g']},U/J*={v['U_over_J_mean_g']:.3f},"
                         f"gain={v['net_gain_accel_group_vs_accel_orig']:+.2f}"
                         for k, v in g.items()))
    print("timing:", res["timing_B64"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())