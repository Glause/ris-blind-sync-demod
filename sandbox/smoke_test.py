"""sandbox/smoke_test.py

Reproduce paper's 40-seed baseline at -4dB / 0dB with BASE preset.
Expected: -4dB m_acc ~ 54.38%, hit ~ 27.5%;  0dB m_acc ~ 87.24%, hit ~ 85%.
If numbers are far off, all subsequent sweeps are unreliable.
"""
from __future__ import annotations

import time
from common import BASE_PRESET, run_sweep, save_json


def main():
    print("== Smoke test: reproduce paper baseline (BASE preset, 40 seeds) ==")
    print("BASE:", BASE_PRESET)
    t0 = time.time()
    # single-worker first for timing reference on 4 samples
    print("\n[timing] single-worker, 4 samples at -4dB:")
    small = run_sweep(BASE_PRESET, snrs=[-4.0], n_samples=4,
                      n_workers=1, verbose=True, tag="small")
    per = small["wall_time_s"] / 4
    print(f"    -> {per:.2f} s/sample single-worker")

    print("\n[baseline] parallel, 40 samples at -4dB & 0dB:")
    res = run_sweep(BASE_PRESET, snrs=[-4.0, 0.0], n_samples=40,
                    n_workers=0, verbose=True, tag="paper_baseline")
    save_json("smoke_baseline.json", res)
    print(f"\ntotal wall {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
