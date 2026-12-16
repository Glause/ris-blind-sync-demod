"""Diagnose shortlist and scoring failures on the simulated confirmation cohort."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from campaign import make_case
from adaptive import init_grid, mm_bcd, rx
from common import Q, best_phase_acc, build_sliding_matrix, stci_coarse
from recv import noise_var
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SNRS = (-6, -4, -2)
SEEDS = range(3_000_000, 3_000_200)


def diagnose(task):
    snr, seed = task
    y, x, k0, truth = make_case(dict(seed=seed, snr=snr, gain="random_phase"))
    k, state = rx(y, x)
    _, score = stci_coarse(build_sliding_matrix(y, len(x)), x, return_statistic=True)
    covered = k0 in np.argsort(score)[::-1][:64]
    kind = "hit" if k == k0 else "inside" if covered else "outside"
    z = (y[k0:k0+len(x)] * x.conj())[None,:] / np.sqrt(noise_var(y))
    known, _ = mm_bcd(z, init_grid(z, 4.0), rounds=8)
    return snr, seed, kind, bool(covered), best_phase_acc(state, truth)[0], best_phase_acc(Q[known[0]], truth)[0], abs(k-k0)


def table(summary):
    paper, = (ROOT/"manuscript").glob("*/pc_drlu_draft.tex")
    lines = [
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Location of synchronization failures on the random-phase simulation cohort (200 records per SNR). Misses are grouped by whether the true onset was in the initial shortlist. The last two columns use the same missed records.}",
        r"\label{tab:timing_diagnostics}", r"\begin{tabular}{rccccc}", r"\toprule",
        r"SNR & Exact hits & Misses outside & Misses inside & Returned acc. & Supplied-onset acc. \\",
        r"\midrule",
    ]
    for snr in SNRS:
        group=summary[str(snr)]
        v=group["counts"]
        scores=group["miss_accuracy"]
        fmt=[f"{x:.2f}\\%" if x is not None else "---" for x in scores]
        lines.append(" & ".join(["$%d$ dB"%snr, str(v["hit"]), str(v["outside"]), str(v["inside"]), *fmt])+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}",r"\end{table*}"])
    (paper.parent/"tables"/"timing_diagnostics.tex").write_text("\n".join(lines)+"\n")


def main():
    original={}
    with (ROOT/"results/potts_confirmation/records.jsonl").open() as stream:
        for line in stream:
            r=json.loads(line)
            if r["block"]=="main" and r["gain"]=="random_phase" and r["method"]=="prop":
                original[r["snr"],r["seed"]]=r
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows=list(pool.map(diagnose,[(s,k) for s in SNRS for k in SEEDS],chunksize=4))
    subsets=defaultdict(list)
    for snr, seed, kind, covered, accuracy, aligned, mae in rows:
        expected=original[snr,seed]
        assert (kind=="hit",accuracy,mae)==(expected["hit"],expected["acc"],expected["mae"])
        subsets[snr].append((kind,covered,accuracy,aligned))
    summary={}
    for snr,values in sorted(subsets.items()):
        counts=Counter(kind for kind,*_ in values)
        misses=np.array([(a,b) for kind,_,a,b in values if kind!="hit"])
        summary[str(snr)]=dict(counts={m:counts[m] for m in ("hit","inside","outside")},
                               covered=sum(covered for _,covered,_,_ in values),
                               miss_accuracy=misses.mean(axis=0).tolist() if misses.size else [None,None])
    path=ROOT/"results/potts_confirmation/timing_diagnostics.json"
    path.write_text(json.dumps(summary,indent=2)+"\n")
    table(summary)
    print(path.read_text())


if __name__=="__main__":
    main()
