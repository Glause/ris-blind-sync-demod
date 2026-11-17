"""Run the frozen Stage 3B samplewise campaign.

Usage::

    python -m research.joint_w_m_optimization.stage3b.run_samplewise [--freeze-only]

Section 16.1 requires the code snapshot to be committed *before* the experiment
runs, and the manifest to record the HEAD and the dirty/clean flag, so that it is
always possible to say which version of the code produced which number.  This
driver therefore refuses to start a campaign from a dirty tree unless
``--allow-dirty`` is passed explicitly, and it prints the provenance it recorded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from .protocol import RESULTS_DIR, git_provenance
from .samplewise import (
    N_RECORDS,
    SAMPLEWISE_CELLS,
    SAMPLEWISE_SNR_DB,
    freeze_samplewise_protocol,
    run_samplewise_campaign,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze-only", action="store_true",
                    help="write the pre-registration manifest and stop")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run even though the working tree has uncommitted changes")
    ap.add_argument("--n-records", type=int, default=N_RECORDS)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    prov = git_provenance()
    print("=== provenance at start ===")
    print(f"  branch : {prov['branch']}")
    print(f"  head   : {prov['head']}")
    print(f"  subject: {prov['head_subject']}")
    print(f"  dirty  : {prov['dirty']}")
    if prov["dirty"]:
        for ln in prov["dirty_files"][:10]:
            print(f"           {ln}")
        if not args.allow_dirty:
            print("\nREFUSING to start: section 16.1 requires a committed code "
                  "snapshot before the experiment. Commit first, or pass "
                  "--allow-dirty to override explicitly.", file=sys.stderr)
            return 2

    manifest = freeze_samplewise_protocol(n_records=args.n_records)
    print(f"\n=== manifest frozen ===\n  {manifest.path}\n  sha256 {manifest.sha256}")
    print(f"  cells={len(SAMPLEWISE_CELLS)} snr={list(SAMPLEWISE_SNR_DB)} "
          f"n_records={args.n_records} gain_models=[complex, positive_real]")
    if args.freeze_only:
        return 0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    summary = run_samplewise_campaign(
        snr_db=SAMPLEWISE_SNR_DB, n_records=args.n_records,
        progress=not args.quiet)
    dt = time.perf_counter() - t0

    ov = summary["overall"]
    print("\n=== campaign complete ===")
    print(f"  elapsed          : {dt/60:.1f} min")
    print(f"  records          : {ov and summary['n_records_total']}")
    print(f"  k agreement      : {ov['k_agreement_total']}/{summary['n_records_total']}"
          f"  (rate {ov['k_agreement_rate']})")
    print(f"  plain-B1 agree   : {ov['plain_agreement_total']}/{summary['n_records_total']}")
    print(f"  symbol agreement : {ov['symbol_agreement_total']}/{summary['n_records_total']}")
    print(f"  disagreements    : {len(ov['disagreements'])}")
    for d in ov["disagreements"][:10]:
        print("     ", d)
    sv = summary.get("source_verification")
    if sv:
        print(f"  source verification: reproducible={sv['reproducible']} "
              f"changed={sv['n_changed']} missing={sv['n_missing']}")
        for c in sv["changed"]:
            print("     CHANGED:", c["path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
