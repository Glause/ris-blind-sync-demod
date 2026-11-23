"""Stage 5B-C Phase 2: complexity scaling B=16..320 with REAL B=320 timing (no extrapolation
from B=64), profiling counters, Fraction bit-size and peak-memory diagnostics.

Input categories: H0-like random complex, H1-like coherent, low amplitude, high amplitude,
many repeated events, many zero blocks, high tie.  For each B and category we time the
reference sweep and the accelerated sweep on the SAME exact correlation row, record the
accelerated counters (n_block_visits must be ~O(B)), the exact J* Fraction bit sizes (to
detect abnormal growth), and peak traced memory of one call of each.

Synthetic only; NOT a formal detection experiment and NOT a M=320 full-record H0 calibration.
"""
from __future__ import annotations

import json
import math
import time
import tracemalloc
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..model import QPSK_ALPHABET
from ..stage3b_r1_2.exact_phase_sweep import exact_complex_window_optimum_sweep
from ..stage3b_r1_2.exact_phase_sweep_accel import exact_complex_window_optimum_sweep_accel

OUT = Path(__file__).resolve().parent / "results"
BS = (16, 32, 64, 128, 256, 320)


def _row(rng, B, cat):
    if cat == "h0_like":
        w = (rng.normal(size=B) + 1j * rng.normal(size=B)) / math.sqrt(2)
        return [complex(z) for z in w]
    if cat == "h1_like":
        amps = rng.integers(1, 65, B) / 64
        m = rng.choice(QPSK_ALPHABET, B)
        return [complex(a * q) for a, q in zip(amps, m)]
    if cat == "low_amp":
        return [complex(1e-6, 1e-6) * z for z in
                (rng.normal(size=B) + 1j * rng.normal(size=B))]
    if cat == "high_amp":
        return [complex(1e6, 1e6) * z for z in
                (rng.normal(size=B) + 1j * rng.normal(size=B))]
    if cat == "repeated_events":
        return [complex(1, 2)] * B
    if cat == "many_zero":
        row = [complex(0, 0)] * B
        for j in range(0, B, 8):
            row[j] = complex(1, 2)
        return row
    if cat == "high_tie":
        return [complex(1, 0), complex(0, 1)] * (B // 2) + [complex(0, 0)] * (B % 2)
    raise ValueError(cat)


CATS = ("h0_like", "h1_like", "low_amp", "high_amp", "repeated_events", "many_zero", "high_tie")


def _peak_mem(fn, row, e_x):
    tracemalloc.start()
    fn(row, e_x)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def main():
    rng = np.random.default_rng(20261123)
    rows = []
    for B in BS:
        for cat in CATS:
            row = _row(rng, B, cat)
            e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
            reps = 3 if B <= 128 else 1
            t0 = time.perf_counter()
            for _ in range(reps):
                rj, _, _, _ = exact_complex_window_optimum_sweep(row, e_x)
            t_ref = (time.perf_counter() - t0) / reps
            st = {}
            t0 = time.perf_counter()
            for _ in range(reps):
                aj, _, _, _ = exact_complex_window_optimum_sweep_accel(row, e_x, stats=st)
            t_acc = (time.perf_counter() - t0) / reps
            mem_ref = _peak_mem(exact_complex_window_optimum_sweep, row, e_x)
            mem_acc = _peak_mem(exact_complex_window_optimum_sweep_accel, row, e_x)
            rows.append({
                "B": B, "category": cat, "value_equal": rj == aj,
                "ref_s": t_ref, "accel_s": t_acc,
                "speedup": t_ref / t_acc if t_acc > 0 else None,
                "n_events": st["n_events"], "n_intervals": st["n_intervals"],
                "n_block_visits": st["n_block_visits"],
                "visits_over_B": st["n_block_visits"] / B,
                "n_intervals_skipped": st["n_intervals_skipped"],
                "n_candidates_evaluated": st["n_candidates_evaluated"],
                "n_fraction_comparisons": st["n_fraction_comparisons"],
                "j_num_bits": rj.numerator.bit_length(),
                "j_den_bits": rj.denominator.bit_length(),
                "peak_mem_ref_bytes": mem_ref, "peak_mem_accel_bytes": mem_acc,
            })
            print(f"B={B:3d} {cat:16s} equal={rj == aj} ref={t_ref:.4f}s acc={t_acc:.4f}s "
                  f"speedup={t_ref / t_acc if t_acc else 0:.1f}x visits/B={st['n_block_visits'] / B:.2f} "
                  f"bits={rj.numerator.bit_length()}/{rj.denominator.bit_length()}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"stage": "5B-C-phase2", "Bs": list(BS), "categories": list(CATS), "rows": rows,
           "all_values_equal": all(r["value_equal"] for r in rows),
           "note": "synthetic single-window sweep timing; B=320 measured, not extrapolated"}
    (OUT / "scaling.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print("all_values_equal:", res["all_values_equal"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())