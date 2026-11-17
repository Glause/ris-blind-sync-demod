"""Peak-memory probe run in a fresh subprocess, so timing stays undistorted.

Why this exists
---------------
Measuring peak memory with ``tracemalloc`` inside the timed region inflates the
wall clock by roughly 3x, because the tracer hooks every allocation.  The first
Stage 3B samplewise record was timed at 5.66 s for a configuration that
pre-flight measured at 1.85 s -- a pure instrumentation artefact that would have
been published as a runtime.  Timing and memory are therefore measured in
separate passes:

* timing: no tracer attached, ``time.perf_counter`` only;
* memory: this module, one method in one brand-new interpreter, reporting the
  operating system's own peak working-set figure minus the interpreter floor.

The reported number is the OS high-water mark for the whole process, so it
includes the interpreter, numpy and the loaded record.  ``interpreter_floor_mib``
is measured before any work and subtracted, which makes the result an *attributable*
peak rather than a raw process size.  On Windows the source is
``memory_info().peak_wset``; on POSIX it is ``ru_maxrss``.  These are not the same
quantity, so the source string is recorded alongside the value.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

__all__ = ["floor_mib", "measure_peak_memory", "peak_mib", "peak_source"]

_IS_WINDOWS = sys.platform == "win32"


def peak_source() -> str:
    return "psutil.memory_info().peak_wset" if _IS_WINDOWS else "resource.ru_maxrss"


def peak_mib() -> float:
    """Current process peak working set in MiB, from the OS rather than a tracer."""
    if _IS_WINDOWS:
        import psutil
        return psutil.Process(os.getpid()).memory_info().peak_wset / 2**20
    import resource
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes.
    return ru / 1024.0 if sys.platform.startswith("linux") else ru / 2**20


def floor_mib() -> float:
    """Peak working set of a bare interpreter with numpy imported."""
    return peak_mib()


def _child_main(argv) -> int:
    """Run one method on one record and print the attributable peak as JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--gain-model", required=True)
    ap.add_argument("--snr-db", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--method", required=True,
                    choices=("reference", "certified", "stage3a_plain"))
    args = ap.parse_args(argv)

    floor = floor_mib()

    import numpy as np
    from ..fast_scan import exact_ml_scan
    from ..model import GainModel, lfm_reference, num_legal_windows, simulate_record
    from ..multihypothesis import bound_driven_full_prune
    from ..segmentation import Segmentation
    from .certified import certified_bnb
    from .samplewise import SAMPLEWISE_CELLS, cache_aware_chunk, samplewise_segmentation

    spec = next(c for c in SAMPLEWISE_CELLS if c["cell"] == args.cell)
    M, N = int(spec["M"]), int(spec["N"])
    seg = samplewise_segmentation(M)
    x = lfm_reference(M, 8e-6, 10e6)
    gm = GainModel(args.gain_model)
    rec = simulate_record(seg=seg, n_len=N, x=x, gain_model=gm,
                          snr_db=args.snr_db, seed=args.seed)

    t0 = time.perf_counter()
    if args.method == "reference":
        exact_ml_scan(rec.y, x, seg, gm, chunk=cache_aware_chunk(seg.B))
    elif args.method == "certified":
        certified_bnb(rec.y, x, seg, gm, certify=True)
    else:
        bound_driven_full_prune(rec.y, x, seg, gm)
    dt = time.perf_counter() - t0

    print(json.dumps({
        "cell": args.cell, "gain_model": args.gain_model,
        "snr_db": args.snr_db, "seed": args.seed, "method": args.method,
        "peak_mib_raw": peak_mib(),
        "interpreter_floor_mib": floor,
        "peak_mib_attributable": max(0.0, peak_mib() - floor),
        "peak_source": peak_source(),
        "L": num_legal_windows(N, M), "M": M, "B": seg.B,
        "elapsed_s": dt,
        "platform": platform.platform(),
    }))
    return 0


def measure_peak_memory(cell: str, gain_model: str, snr_db: float, seed: int,
                        method: str, timeout: int = 1800) -> dict:
    """Spawn a fresh interpreter, run one method once, return its peak memory."""
    cmd = [sys.executable, "-m",
           "research.joint_w_m_optimization.stage3b.memprobe",
           "--cell", cell, "--gain-model", gain_model,
           "--snr-db", str(float(snr_db)), "--seed", str(int(seed)),
           "--method", method]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        return {"cell": cell, "gain_model": gain_model, "method": method,
                "error": (r.stderr or r.stdout)[-2000:], "returncode": r.returncode}
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if not line:
        return {"cell": cell, "gain_model": gain_model, "method": method,
                "error": "no JSON line in child output", "stdout": r.stdout[-2000:]}
    return json.loads(line[-1])


if __name__ == "__main__":
    raise SystemExit(_child_main(sys.argv[1:]))
