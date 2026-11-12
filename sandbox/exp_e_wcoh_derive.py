"""Experiment E -- numerical verification of WHY the w_c*C(k) coherent term in
eq(15) of the manuscript is inert (a dead parameter), and what a *correct*
normalized coherent term would have to look like.

Recall the fast score actually implemented in src/solve_window_v3_core.py:

    t  = x * m                       # demodulated replica (dechirp + remove 2-bit m)
    s1 = |<y_win, t>|^2              # matched-filter main term          ~ O(M^2 * SNR)
    z  = y_win * conj(x)             # dechirp ONLY, m NOT removed
    s2 = |sum z|^2 / (sum |z|^2)     # = C(k) in eq(15)                  ~ O(1)
    S_fast(k) = s1 + w_c * s2        # (w_ncoh = 0)

Claims to verify numerically (per SNR, over the candidate set around k_init):

 (1) SCALE   : median C(k)/s1(k) ~ w_c/M^2 ~ 1e-6  -> main term dominates.
 (2) ENERGY  : ||y_win,k||^2 (=sum|z|^2) has small coeff-of-variation over k
               -> the normalizer is nearly constant across candidates.
 (3) PROPORT : the *demodulated* normalized MF  C'(k)=s1/||y_win,k||^2  is
               rank-correlated with s1 (Spearman ~ 1) -> adding it cannot reorder.
 (4) NO-DEMOD: C(k)=s2 (m not removed) has LOW rank-corr with s1, and |sum m|/sqrt(M)~1
               (random-walk) -> the coherent sum in s2 is scrambled by the modulation,
               so s2 is a weak discriminator even if its scale were fixed.
 (5) TOP-K   : sweeping w_c from 0.2 to 1e6, the fast-screening top-8 set stays
               identical for w_c <= ~1e3 (Jaccard=1), and only distorts (top-1 hit
               rate DROPS) once w_c is large enough to compete with s1.

Runs in a few seconds (pure numpy, no full solver). Writes results/exp_e_wcoh.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sandbox/ for common
import numpy as np

import common as C
from solve_window_v3_core import build_sliding_matrix, stci_coarse, m_sign_init

M = 320
HALF = 12          # candidate half-width (paper low-SNR preset)
TOPK = 8
SNRS = (-4.0, 0.0, 6.0)
N = 40             # paper seeds 9999..9999+N-1
SEED0 = 9999
WC_LIST = (0.0, 0.2, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)


def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=float)
    r[order] = np.arange(len(a))
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def analyze_snr(snr: float) -> dict:
    scale_ratio, energy_cv = [], []
    sp_s1_Cp, sp_s1_s2, sum_m_ratio = [], [], []
    wc_stat = {w: {"jac": [], "top1_same": [], "top1_true": []} for w in WC_LIST}

    for i in range(N):
        c = C.generate_case(snr, SEED0 + i)
        y, x = c["y"], c["x"]
        m_true = c["m_true"]
        k_true = c["n_delay_true_1based"] - 1
        Y = build_sliding_matrix(y, M)
        L = Y.shape[1]
        k_init = stci_coarse(Y, x)
        m_cur = m_sign_init(Y[:, k_init], x)

        lo, hi = max(0, k_init - HALF), min(L - 1, k_init + HALF)
        cands = list(range(lo, hi + 1))
        s1 = np.zeros(len(cands))
        s2 = np.zeros(len(cands))
        en = np.zeros(len(cands))
        for j, k in enumerate(cands):
            yw = Y[:, k]
            t = x * m_cur
            s1[j] = float(np.abs(np.vdot(yw, t)) ** 2)
            z = yw * np.conj(x)
            e = float(np.sum(np.abs(z) ** 2))
            en[j] = e
            s2[j] = float(np.abs(np.sum(z)) ** 2 / (e + 1e-12))

        jb = int(np.argmax(s1))
        scale_ratio.append(float(s2[jb] / (s1[jb] + 1e-12)))
        energy_cv.append(float(en.std() / (en.mean() + 1e-12)))
        Cp = s1 / (en + 1e-12)                 # demodulated normalized MF
        sp_s1_Cp.append(spearman(s1, Cp))
        sp_s1_s2.append(spearman(s1, s2))      # eq(15) C(k) vs main term
        sum_m_ratio.append(float(np.abs(np.sum(m_true)) / np.sqrt(M)))

        order0 = np.argsort(s1)[::-1]
        base_top = set(order0[:TOPK].tolist())
        base_top1 = int(order0[0])
        for w in WC_LIST:
            sc = s1 + w * s2
            order = np.argsort(sc)[::-1]
            top = set(order[:TOPK].tolist())
            top1 = int(order[0])
            wc_stat[w]["jac"].append(len(top & base_top) / len(top | base_top))
            wc_stat[w]["top1_same"].append(1.0 if top1 == base_top1 else 0.0)
            wc_stat[w]["top1_true"].append(1.0 if cands[top1] == k_true else 0.0)

    def _f(v):
        v = np.array(v, dtype=float)
        return float(np.nanmean(v))

    out = {
        "snr": snr,
        "median_C_over_s1": float(np.median(scale_ratio)),
        "max_C_over_s1": float(np.max(scale_ratio)),
        "energy_coeff_of_variation": _f(energy_cv),
        "spearman_s1_vs_normMF_Cprime": _f(sp_s1_Cp),
        "spearman_s1_vs_C_eq15": _f(sp_s1_s2),
        "abs_sum_m_over_sqrtM": _f(sum_m_ratio),
        "wc_sweep": {
            f"{w:g}": {
                "topk_jaccard_vs_wc0": _f(wc_stat[w]["jac"]),
                "top1_same_as_wc0": _f(wc_stat[w]["top1_same"]),
                "top1_hits_ktrue": _f(wc_stat[w]["top1_true"]),
            }
            for w in WC_LIST
        },
    }
    return out


def main():
    res = {"M": M, "half": HALF, "topk": TOPK, "n": N, "seed0": SEED0,
           "wc_list": list(WC_LIST), "per_snr": {}}
    for snr in SNRS:
        r = analyze_snr(snr)
        res["per_snr"][f"{snr:g}"] = r
        print(f"\n=== SNR={snr:g} dB (N={N}) ===", flush=True)
        print(f"  median C(k)/s1(k)          = {r['median_C_over_s1']:.3e}   "
              f"(max {r['max_C_over_s1']:.3e})  -> w_c*C/s1 ~ w_c*1e-6", flush=True)
        print(f"  ||y_win||^2 coeff-of-var   = {r['energy_coeff_of_variation']:.4f} "
              f"(small => normalizer ~ const over k)", flush=True)
        print(f"  Spearman s1 vs C'=s1/||y||^2 = {r['spearman_s1_vs_normMF_Cprime']:.4f} "
              f"(~1 => demod normalized MF cannot reorder)", flush=True)
        print(f"  Spearman s1 vs C(k)=eq15     = {r['spearman_s1_vs_C_eq15']:.4f} "
              f"(low => C(k) is a different, weak signal)", flush=True)
        print(f"  |sum m_true|/sqrt(M)         = {r['abs_sum_m_over_sqrtM']:.3f} "
              f"(~1 => random walk, s2 coherent sum scrambled)", flush=True)
        print(f"  w_c sweep  : top8-Jaccard-vs-wc0 | top1-same | top1-hits-ktrue", flush=True)
        for w in WC_LIST:
            s = r["wc_sweep"][f"{w:g}"]
            print(f"    w_c={w:>8g} : {s['topk_jaccard_vs_wc0']:.3f} | "
                  f"{s['top1_same_as_wc0']:.3f} | {s['top1_hits_ktrue']:.3f}", flush=True)
    p = C.save_json("exp_e_wcoh.json", res)
    print(f"\nsaved -> {p}", flush=True)


if __name__ == "__main__":
    main()
