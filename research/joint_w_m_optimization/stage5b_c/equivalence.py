"""Stage 5B-C Phase 1 & Phase 3: Fraction-level equivalence of the production accelerated
sweep against the untouched reference (and a 4^M oracle), and full BnB path equivalence.

Phase 1 (M=1..8): compare reference sweep vs accelerated sweep vs 4^M enumeration on
noise / coherent / zero / single / real / imag / a=b / a=-b / shared-event / cancelling /
tied / tiny-dyadic rows.  Equality is EXACT Fraction / array equality (no tolerance):
j_star, symbols, n_tied, and (with inner_prune=False) the full candidate (t,value_sq)
multiset.

Phase 3: run certified_bnb_r1_3 with sweep_impl="reference" vs "accelerated" on the SAME
input (enumeration disabled so the sweep is exercised) and compare every certification
path element: per-window exact J*, symbols, tie counts, prune/solve step sequence
(k, action, u_upper, incumbent_lower, exact_j_star), tied_ks, final k / symbols / T /
status, window accounting.  The only permitted differences are the implementation label
(inner_method suffix / sweep_impl) and the diagnostic counters.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..model import QPSK_ALPHABET, GainModel
from ..segmentation import Segmentation
from ..stage3b_r1_2.exact_phase_sweep import exact_complex_window_optimum_sweep
from ..stage3b_r1_2.exact_phase_sweep_accel import exact_complex_window_optimum_sweep_accel
from ..stage3b_r1_2.exact_rational import exact_complex_window_optimum
from ..stage3b_r1_3.certified_bnb import certified_bnb_r1_3

OUT = Path(__file__).resolve().parent / "results"


def _rows(rng, M):
    rows = []
    for _ in range(8):
        re = rng.integers(-64, 65, M) / 64
        im = rng.integers(-64, 65, M) / 64
        rows.append(("noise", [complex(a, b) for a, b in zip(re, im)]))
    for _ in range(4):
        amps = rng.integers(1, 65, M) / 64
        m = rng.choice(QPSK_ALPHABET, M)
        rows.append(("coherent", [complex(a * q) for a, q in zip(amps, m)]))
    rows.append(("all_zero", [complex(0, 0)] * M))
    rows.append(("single", [complex(3, 4)] + [complex(0, 0)] * (M - 1)))
    rows.append(("real_axis", [complex(float(i + 1), 0) for i in range(M)]))
    rows.append(("imag_axis", [complex(0, float(i + 1)) for i in range(M)]))
    rows.append(("a_eq_b", [complex(1, 1)] * M))
    rows.append(("a_eq_minus_b", [complex(1, -1)] * M))
    rows.append(("shared_event", [complex(1, 2)] * M))
    rows.append(("cancel", [complex(1, 0), complex(-1, 0)] + [complex(0, 0)] * (M - 2)))
    rows.append(("tiny_dyadic", [complex(2.0 ** -40, 2.0 ** -40)] * M))
    rows.append(("tie_half", [complex(1, 0), complex(0, 1)] * (M // 2)
                 + [complex(0, 0)] * (M % 2)))
    return rows


def phase1_sweep_equivalence(seed=20261123):
    rng = np.random.default_rng(seed)
    n = 0
    mism = []
    for M in range(1, 9):
        for tag, row in _rows(rng, M):
            e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
            rj, rs, rt, rc = exact_complex_window_optimum_sweep(row, e_x, keep_candidates=True)
            aj, as_, at, ac = exact_complex_window_optimum_sweep_accel(
                row, e_x, keep_candidates=True, inner_prune=False)
            n += 1
            ok = (rj == aj) and (rt == at) and np.array_equal(rs, as_)
            ok &= sorted((c.t, c.value_sq) for c in rc) == sorted((c.t, c.value_sq) for c in ac)
            if not ok:
                mism.append({"M": M, "tag": tag, "ref": str(rj), "accel": str(aj)})
            if M <= 5:
                oj = exact_complex_window_optimum(row, e_x).j_star
                if oj != aj:
                    mism.append({"M": M, "tag": tag + "/enum", "ref": str(oj), "accel": str(aj)})
    return {"n_cases": n, "n_mismatch": len(mism), "mismatches": mism[:10]}


def _norm_method(m):
    return m.replace("_accel", "")


def phase3_bnb_equivalence(y, x, M):
    seg = Segmentation.from_lengths([1] * M)
    kw = dict(allow_exact_enumeration=False, max_exact_B=0, allow_exact_sweep=True)
    ref = certified_bnb_r1_3(y, x, seg, GainModel.COMPLEX, sweep_impl="reference", **kw)
    acc = certified_bnb_r1_3(y, x, seg, GainModel.COMPLEX, sweep_impl="accelerated", **kw)
    diffs = []

    def cmp(name, a, b):
        if a != b:
            diffs.append(name)

    cmp("k", ref.k, acc.k)
    cmp("status", ref.status, acc.status)
    cmp("explained_exact", ref.explained_exact, acc.explained_exact)
    cmp("tied_ks", ref.tied_ks, acc.tied_ks)
    cmp("symbols", np.array_equal(ref.symbols, acc.symbols), True)
    for f in ("n_windows_scored", "n_windows_invalid", "n_windows_invalid_solved",
              "n_windows_valid_solved", "n_windows_valid_pruned", "n_windows_exact_solved",
              "n_inner_uncertified", "max_u_upper", "terminal_margin"):
        cmp(f, getattr(ref, f), getattr(acc, f))
    cmp("n_solved_windows", len(ref.solved_windows), len(acc.solved_windows))
    for wr, wa in zip(ref.solved_windows, acc.solved_windows):
        cmp(f"win{wr.k}.k", wr.k, wa.k)
        cmp(f"win{wr.k}.j_star", wr.j_star_exact, wa.j_star_exact)
        cmp(f"win{wr.k}.symbols", np.array_equal(wr.symbols, wa.symbols), True)
        cmp(f"win{wr.k}.n_tied", wr.n_tied_at_selected_parameter, wa.n_tied_at_selected_parameter)
        cmp(f"win{wr.k}.method", _norm_method(wr.inner_method), _norm_method(wa.inner_method))
        cmp(f"win{wr.k}.u_upper", wr.u_upper, wa.u_upper)
    cmp("n_prune_steps", len(ref.prune_steps), len(acc.prune_steps))
    for pr, pa in zip(ref.prune_steps, acc.prune_steps):
        cmp(f"step{pr.position}.k", pr.k, pa.k)
        cmp(f"step{pr.position}.action", pr.action, pa.action)
        cmp(f"step{pr.position}.phase", pr.phase, pa.phase)
        cmp(f"step{pr.position}.u_upper", pr.u_upper, pa.u_upper)
        cmp(f"step{pr.position}.incumbent", pr.incumbent_lower, pa.incumbent_lower)
        cmp(f"step{pr.position}.exact_j", pr.exact_j_star, pa.exact_j_star)
    return {"equal": not diffs, "diffs": diffs,
            "ref_status": ref.status, "acc_status": acc.status,
            "ref_solved": len(ref.solved_windows), "acc_solved": len(acc.solved_windows),
            "ref_pruned": ref.n_windows_valid_pruned, "acc_pruned": acc.n_windows_valid_pruned,
            "acc_counters": dict(acc.sweep_counters)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p1 = phase1_sweep_equivalence()
    rng = np.random.default_rng(7)
    p3 = []
    for M in (8, 16, 32):
        N = 3 * M
        for hyp in ("h0", "h1"):
            if hyp == "h0":
                y = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
            else:
                m = rng.choice(QPSK_ALPHABET, M)
                x = np.exp(1j * np.pi * (np.arange(M) ** 2) / M)
                k = N // 2
                y = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
                y[k:k + M] += 3.0 * x * m
            x = np.exp(1j * np.pi * (np.arange(M) ** 2) / M)
            r = phase3_bnb_equivalence(y, x, M)
            r.update(M=M, hyp=hyp)
            p3.append(r)
    res = {"phase1": p1, "phase3": p3,
           "phase3_all_equal": all(r["equal"] for r in p3)}
    (OUT / "equivalence.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print("phase1:", p1["n_cases"], "cases,", p1["n_mismatch"], "mismatch")
    for r in p3:
        print(f"  phase3 M={r['M']} {r['hyp']}: equal={r['equal']} diffs={r['diffs'][:5]} "
              f"solved ref/acc={r['ref_solved']}/{r['acc_solved']}")
    print("phase3_all_equal:", res["phase3_all_equal"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())