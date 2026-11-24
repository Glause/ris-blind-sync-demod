"""Stage 5C: parallel throughput pilot (NON-FORMAL, independent pilot seeds).

H0 pilot: worker counts {4, 8, 16} (capped by physical cores), >=2 full batches each, each
batch = 2*workers records.  Records per-record wall-clock, batch throughput, system CPU%,
peak RSS (main+workers), certification status.  H1 pilot: 6 SNR x 6 modes x 2 = 72 records to
estimate per-SNR / per-mode runtime.  All seeds use the independent prefix
"stage5c_m320_pilot" and are NEVER mixed into formal calibration / test / H1 statistics.

Uses ProcessPoolExecutor with the top-level campaign.measure_one worker (Windows spawn safe,
per-worker R1.4.1 contract, BLAS pinned to 1).  Results -> results/pilot.json (non_formal=True).
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import psutil

from . import protocol as P
from .campaign import _init_worker, measure_one

OUT = P.RESULTS_DIR
WORKER_COUNTS = (4, 8, 16)
N_BATCHES = 2


class _Sampler(threading.Thread):
    """Sample system CPU% and total RSS (main+children) while a batch runs."""

    def __init__(self, interval=0.2):
        super().__init__(daemon=True)
        self.interval = interval
        self.cpu = []
        self.peak_rss = 0
        self._halt = threading.Event()
        self.proc = psutil.Process()

    def run(self):
        while not self._halt.is_set():
            self.cpu.append(psutil.cpu_percent(interval=None))
            rss = self.proc.memory_info().rss
            try:
                for c in self.proc.children(recursive=True):
                    try:
                        rss += c.memory_info().rss
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
            self.peak_rss = max(self.peak_rss, rss)
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()


def _run_batch(specs, workers):
    sampler = _Sampler()
    sampler.start()
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        recs = list(ex.map(measure_one, specs))
    wall = time.perf_counter() - t0
    sampler.stop()
    sampler.join(timeout=2)
    cpu = [c for c in sampler.cpu if c > 0]
    return recs, wall, (float(np.mean(cpu)) if cpu else None), sampler.peak_rss


def h0_pilot(max_workers_cap=None):
    cap = max_workers_cap or os.cpu_count() or 8
    rows = []
    idx = 0
    for workers in WORKER_COUNTS:
        if workers > cap:
            continue
        for batch in range(N_BATCHES):
            n = 2 * workers
            specs = []
            for s, i in P.iter_pilot_h0(idx + n):
                if i >= idx:
                    specs.append({"seed": s, "hyp": "h0", "family": "pilot_h0", "i": i,
                                  "M": P.M, "N": P.N, "snr": None, "mode": None,
                                  "rep": None, "sweep_impl": "accelerated"})
            idx += n
            recs, wall, cpu, rss = _run_batch(specs, workers)
            walls = [r.get("glrt_wall_s", 0.0) for r in recs if not r.get("error")]
            certs = {}
            for r in recs:
                certs[r.get("certification_status", "FAILED")] = \
                    certs.get(r.get("certification_status", "FAILED"), 0) + 1
            rows.append({"workers": workers, "batch": batch, "n_records": len(recs),
                         "batch_wall_s": wall,
                         "throughput_rec_per_s": len(recs) / wall if wall else None,
                         "per_record_wall_mean_s": float(np.mean(walls)) if walls else None,
                         "per_record_wall_max_s": float(np.max(walls)) if walls else None,
                         "cpu_percent_mean": cpu, "peak_rss_bytes": rss,
                         "certification": certs,
                         "n_failed": sum(1 for r in recs if r.get("error"))})
            print(f"[h0 pilot] workers={workers} batch={batch} n={len(recs)} "
                  f"wall={wall:.1f}s thr={len(recs) / wall:.3f}/s cpu={cpu} "
                  f"rss={rss / 1e6:.0f}MB", flush=True)
    return rows


def h1_pilot(workers=8):
    specs = [{"seed": s, "hyp": "h1", "family": "pilot_h1", "i": rep, "M": P.M, "N": P.N,
              "snr": snr, "mode": mode, "rep": rep, "sweep_impl": "accelerated"}
             for s, mode, snr, rep in P.iter_pilot_h1(2)]
    recs, wall, cpu, rss = _run_batch(specs, workers)
    by_snr, by_mode = {}, {}
    for r in recs:
        if r.get("error"):
            continue
        by_snr.setdefault(str(r["snr"]), []).append(r["glrt_wall_s"])
        by_mode.setdefault(r["mode"], []).append(r["glrt_wall_s"])
    return {"workers": workers, "n_records": len(recs), "batch_wall_s": wall,
            "cpu_percent_mean": cpu, "peak_rss_bytes": rss,
            "by_snr_mean_s": {k: float(np.mean(v)) for k, v in by_snr.items()},
            "by_mode_mean_s": {k: float(np.mean(v)) for k, v in by_mode.items()},
            "n_failed": sum(1 for r in recs if r.get("error"))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    h0 = h0_pilot()
    h1 = h1_pilot()
    res = {"stage": "5C-pilot", "non_formal": True,
           "pilot_prefix": P.PILOT_PREFIX,
           "note": "pilot seeds are independent and NEVER enter formal statistics",
           "physical_cores": os.cpu_count(), "h0": h0, "h1": h1}
    (OUT / "pilot.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    print("wrote", OUT / "pilot.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())