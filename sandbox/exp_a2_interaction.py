"""sandbox/exp_a2_interaction.py

Experiment A2: interaction sweep over the parameters that ACTUALLY matter
(from exp_a findings), plus the LS demodulator depth (ls_outer/ls_inner)
which was not swept in A.

Fixed (dead params kept at BASE, n_starts cut to 1 since 1==3 exactly):
    n_starts=1, am_iter=3, expp_inner=60, gate_ratio=0.5, w_coh=0.2, w_ncoh=0

Swept:
    1) 2D grid: search_half x top_k   (top_k capped at 2*search_half+1)
    2) 1D: ls_outer, ls_inner at the best (search_half, top_k)
    3) 1D: alpha_tv refined around 4 and 12

Uses 40 seeds at -4dB and 0dB (paper-matched) for direct comparability.
"""
from __future__ import annotations

import json
import sys
import time
from typing import Dict, List, Sequence

import numpy as np

from common import BASE_PRESET, RESULTS, run_sweep, save_json

SNRS = (-4.0, 0.0)
N_SAMPLES = 40

_LOG = RESULTS / "exp_a2_log.txt"
_fh = open(_LOG, "w", encoding="utf-8")
_o = sys.stdout


class _Tee:
    def write(self, s):
        _o.write(s); _fh.write(s); _fh.flush()
    def flush(self):
        _o.flush(); _fh.flush()


sys.stdout = _Tee()

# Fast base: n_starts=1 (3x faster, identical output), keep other dead params
FASTBASE = dict(BASE_PRESET)
FASTBASE["n_starts"] = 1


def _merge(**ov) -> Dict:
    kw = dict(FASTBASE)
    kw.update(ov)
    return kw


def eval_cfg(kw: Dict, tag: str) -> Dict:
    res = run_sweep(kw, snrs=SNRS, n_samples=N_SAMPLES, n_workers=0,
                    verbose=False, tag=tag)
    m4 = res["per_snr"]["-4"]["m_acc_mean"]
    m0 = res["per_snr"]["0"]["m_acc_mean"]
    row = {
        "tag": tag, "kwargs_diff": {k: kw[k] for k in kw if kw[k] != BASE_PRESET.get(k)},
        "m4": m4, "m0": m0, "joint": 0.5 * (m4 + m0),
        "hit4": res["per_snr"]["-4"]["win_hit"] * 100,
        "hit0": res["per_snr"]["0"]["win_hit"] * 100,
        "mae4": res["per_snr"]["-4"]["win_MAE"],
        "mae0": res["per_snr"]["0"]["win_MAE"],
        "wall_s": res["wall_time_s"],
    }
    print(f"  {tag:<34} | -4dB m={m4:5.2f} hit={row['hit4']:5.1f} MAE={row['mae4']:5.2f}"
          f" | 0dB m={m0:5.2f} hit={row['hit0']:5.1f} MAE={row['mae0']:5.2f}"
          f" | joint={row['joint']:5.2f} ({row['wall_s']:.1f}s)")
    return row


def main():
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "fastbase": FASTBASE, "snrs": list(SNRS), "n_samples": N_SAMPLES}
    t0 = time.time()

    # ---- 1) 2D grid search_half x top_k ----
    print("\n### 2D grid: search_half x top_k (n_starts=1) ###")
    grid: List[Dict] = []
    for sh in [4, 6, 8, 10, 12]:
        max_tk = 2 * sh + 1
        for tk in [3, 5, 8, 12, 17]:
            if tk > max_tk:
                continue
            grid.append(eval_cfg(_merge(search_half=sh, top_k=tk),
                                 f"sh={sh},tk={tk}"))
    out["grid_sh_tk"] = grid
    save_json("exp_a2_interaction.json", out)

    best_grid = max(grid, key=lambda r: r["joint"])
    print(f"\n  >> best grid: {best_grid['tag']} joint={best_grid['joint']:.2f}")
    bsh = best_grid["kwargs_diff"].get("search_half", FASTBASE["search_half"])
    btk = best_grid["kwargs_diff"].get("top_k", FASTBASE["top_k"])

    # ---- 2) ls_outer / ls_inner at best (sh, tk) ----
    print(f"\n### ls_outer x ls_inner at search_half={bsh}, top_k={btk} ###")
    ls_grid: List[Dict] = []
    for lo in [1, 2, 3, 4]:
        for li in [20, 40, 60]:
            ls_grid.append(eval_cfg(
                _merge(search_half=bsh, top_k=btk, ls_outer=lo, ls_inner=li),
                f"lo={lo},li={li}"))
    out["grid_ls"] = ls_grid
    save_json("exp_a2_interaction.json", out)
    best_ls = max(ls_grid, key=lambda r: r["joint"])
    print(f"\n  >> best ls: {best_ls['tag']} joint={best_ls['joint']:.2f}")
    blo = best_ls["kwargs_diff"].get("ls_outer", FASTBASE["ls_outer"])
    bli = best_ls["kwargs_diff"].get("ls_inner", FASTBASE["ls_inner"])

    # ---- 3) alpha_tv refined at best (sh, tk, lo, li) ----
    print(f"\n### alpha_tv refined at sh={bsh},tk={btk},lo={blo},li={bli} ###")
    atv: List[Dict] = []
    for a in [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0]:
        atv.append(eval_cfg(
            _merge(search_half=bsh, top_k=btk, ls_outer=blo, ls_inner=bli, alpha_tv=a),
            f"alpha_tv={a}"))
    out["grid_alpha_tv"] = atv
    save_json("exp_a2_interaction.json", out)
    best_atv = max(atv, key=lambda r: r["joint"])
    print(f"\n  >> best alpha_tv: {best_atv['tag']} joint={best_atv['joint']:.2f}")

    # ---- final combined best ----
    final_kw = _merge(search_half=bsh, top_k=btk, ls_outer=blo, ls_inner=bli,
                      alpha_tv=best_atv["kwargs_diff"].get("alpha_tv", 4.0))
    print("\n### FINAL combined config ###")
    print("  kwargs:", final_kw)
    fin = eval_cfg(final_kw, "FINAL")
    out["final"] = {"kwargs": final_kw, "row": fin}
    out["total_wall_s"] = time.time() - t0
    save_json("exp_a2_interaction.json", out)

    base_joint = 0.5 * (54.38 + 87.24)
    print(f"\n=== A2 SUMMARY ===")
    print(f"  BASE (paper) joint = {base_joint:.2f}  (-4dB 54.38 / 0dB 87.24)")
    print(f"  FINAL  joint = {fin['joint']:.2f}  (-4dB {fin['m4']:.2f} / 0dB {fin['m0']:.2f})")
    print(f"  gain = {fin['joint']-base_joint:+.2f} pts, speedup ~3x (n_starts 3->1)")


if __name__ == "__main__":
    main()
