"""Stage 5C: background watcher that analyzes immediately upon campaign completion.

Polls the campaign progress manifest; when EVERY protocol block is present and complete
(integrity gate already enforced per block), runs analysis.run_analysis(write=True) and
writes results/stage5c_analysis.json plus results/CAMPAIGN_COMPLETE.json.  Does not modify
the protocol, seeds, or checkpoints; read-only on checkpoints except the analysis output.

Launch: python -m research.joint_w_m_optimization.stage5c_m320_detection.watch_and_analyze
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import protocol as P
from .campaign import PROGRESS_PATH, block_specs, _load_progress
from . import analysis as AN

OUT = P.RESULTS_DIR


def _all_complete(prog, proto):
    blocks = prog.get("blocks", {})
    for bid, family, recs in block_specs(proto):
        e = blocks.get(bid)
        if e is None or e.get("status") != "complete":
            return False, bid
        if e.get("n_records") != len(recs):
            return False, bid
    return True, None


def main(poll_s=60):
    proto = P.load_frozen_protocol()
    while True:
        prog = _load_progress()
        ok, pending = _all_complete(prog, proto)
        done = sum(1 for e in prog.get("blocks", {}).values()
                   if e.get("status") == "complete")
        total = sum(1 for _ in block_specs(proto))
        print(f"[watch] complete {done}/{total} pending={pending}", flush=True)
        if ok:
            break
        time.sleep(poll_s)
    res = AN.run_analysis(write=True)
    marker = {"stage": "5C", "protocol_sha256": proto["protocol_sha256"],
              "n_calib": res["n_calib"], "n_test": res["n_test"], "n_h1": res["n_h1"],
              "certification": res["certification"],
              "n_accounting_violations": res["n_accounting_violations"],
              "analyzed_at": time.time()}
    (OUT / "CAMPAIGN_COMPLETE.json").write_text(json.dumps(marker, indent=2),
                                                encoding="utf-8")
    print("[watch] campaign complete; analysis written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())