"""Stage 4B-R1 orchestrator: run all offline analyses and write results.

Deterministically rebuildable from the existing Stage 4B checkpoints.  Does not re-run the
detection experiment or modify any frozen artefact.

    python -m research.joint_w_m_optimization.stage4b_detection_r1.run_r1
"""
from __future__ import annotations

import json
from pathlib import Path

from ..stage4b_detection import protocol as P
from . import audit, comparisons, figures, m320_bottleneck, stratified

OUT = Path(__file__).resolve().parent / "results"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    proto = P.load_frozen_protocol()
    stored = json.loads((P.RESULTS_DIR / "stage4b_analysis.json").read_text(encoding="utf-8"))

    print("[1/5] data & statistical audit ...", flush=True)
    aud = audit.run_audit(write=True)
    print(f"      {aud['overall']}: {aud['n_pass']} pass / {aud['n_fail']} fail / {aud['n_warn']} warn",
          flush=True)

    print("[2/5] geometry x SNR x mode stratification ...", flush=True)
    strat = stratified.stratified_analysis(proto, stored)
    (OUT / "stage4b_r1_stratified.json").write_text(
        json.dumps(strat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      sample conservation all ok: {strat['sample_conservation_all_ok']}", flush=True)

    print("[3/5] paired comparisons + Holm + Newcombe CI ...", flush=True)
    comp = comparisons.build_comparisons(proto, stored, target="0.05")
    (OUT / "stage4b_r1_comparisons.json").write_text(
        json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8")
    for key, fam in comp["families"].items():
        print(f"      {key}: raw sig {fam['n_significant_raw']}/{fam['n_comparisons']}, "
              f"Holm sig {fam['n_significant_holm']}/{fam['n_comparisons']}", flush=True)

    print("[4/5] M=320 bottleneck -> Stage 5 issues ...", flush=True)
    m320 = m320_bottleneck.summarise_m320()
    (OUT / "m320_stage5_issues.json").write_text(
        json.dumps(m320, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      H0 {m320['h0'][0]['glrt_total_min']:.1f} min, pruning "
          f"{m320['h0'][0]['pruning_fraction']*100:.1f}%", flush=True)

    print("[5/5] figures ...", flush=True)
    figs = figures.make_figures(stored, strat, comp)
    (OUT / "figures.json").write_text(json.dumps(figs, indent=2), encoding="utf-8")
    for k, v in figs.items():
        print(f"      {k}: {v}", flush=True)

    summary = {
        "stage": "4B-R1", "protocol_sha256": proto["protocol_sha256"],
        "audit_overall": aud["overall"], "audit_n_fail": aud["n_fail"],
        "sample_conservation_all_ok": strat["sample_conservation_all_ok"],
        "comparisons": {k: {"n_significant_raw": f["n_significant_raw"],
                            "n_significant_holm": f["n_significant_holm"]}
                        for k, f in comp["families"].items()},
        "figures": figs,
    }
    (OUT / "stage4b_r1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())