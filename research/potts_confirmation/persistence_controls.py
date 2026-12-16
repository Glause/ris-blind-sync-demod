"""Paired controls for irregular state updates and matched DP initialization."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from campaign import make_case
import numpy as np

from adaptive import mm_bcd, rx
from common import Q, best_phase_acc
from potts import fourth_power_init
from recv import noise_var
from tvdp import tv_bcd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(3_300_100, 3_300_300)
SNR = (-6, -4, -2)
METRICS = ("accuracy", "hit", "mae")


def accuracy(m, truth):
    return best_phase_acc(m, truth)[0]


def receive(y, x, start, truth):
    k, m = rx(y, x)
    return (accuracy(m, truth), 100 * (k == start), abs(k - start))


def per_seed(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 33617]))
    offsets = rng.integers(-8, 9, size=8)
    lengths = 20 + rng.permutation(np.r_[offsets, -offsets])
    phase = np.random.default_rng(seed + 99_999_999).uniform(-np.pi, np.pi)
    result = []
    for snr in SNR:
        y, x, start, truth = make_case(dict(seed=seed, snr=snr, gain="random_phase"))
        changed = np.repeat(truth[::20], lengths)
        assert len(changed) == len(truth)
        irregular_y = y.copy()
        window = slice(start, start + len(x))
        gain = 10 ** (snr / 20) * np.exp(1j * phase)
        irregular_y[window] += gain * x * (changed - truth)
        fixed = receive(y, x, start, truth)
        irregular = receive(irregular_y, x, start, changed)
        z = (y[window] * x.conj())[None, :] / np.sqrt(noise_var(y))
        initial = fourth_power_init(z)
        profiled, _ = mm_bcd(z, initial.copy(), rounds=8)
        quadratic, _ = tv_bcd(z, initial.copy(), alpha=6.0, rounds=8)
        result.append((snr, fixed, irregular, accuracy(Q[profiled[0]], truth), accuracy(Q[quadratic[0]], truth)))
    return result


def summarize(complete):
    output = {}
    rng = np.random.default_rng(87241)
    for i, snr in enumerate(SNR):
        rows = [r[i] for r in complete]
        assert all(r[0] == snr for r in rows)
        idx = rng.integers(0, len(rows), size=(5000, len(rows)))
        def desc(a, b):
            delta = b-a
            ci = np.percentile(delta[idx].mean(axis=1), [2.5,97.5])
            return dict(first=float(np.mean(a)),second=float(np.mean(b)),
                        difference=float(np.mean(delta)),ci95=ci.tolist())
        fixed = np.array([x[1] for x in rows])
        irregular = np.array([x[2] for x in rows])
        a = np.array([x[3] for x in rows])
        b = np.array([x[4] for x in rows])
        output[str(snr)] = dict(irregular_minus_fixed={m:desc(fixed[:, j], irregular[:, j])
                                                      for j,m in enumerate(METRICS)},
                                 profiled_minus_quadratic=desc(b,a))
    return output


def write_table(results):
    paper = next((ROOT / "manuscript").glob("*/pc_drlu_draft.tex")).parent
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Paired controls on 200 separate random-phase seeds per SNR. Differences in hit rate and phase accuracy are in percentage points. Brackets show pointwise 95\% paired seed-bootstrap intervals.}",
        r"\label{tab:persistence_controls}",
        r"\begin{tabular}{rcccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Irregular minus fixed updates (end to end)} & Common initialization \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-5}",
        r"SNR & Delay hit & Phase accuracy & Delay MAE (samples) & Profiled minus quadratic DP \\",
        r"\midrule",
    ]
    def interval(metric):
        low, high = metric["ci95"]
        return f"{metric['difference']:+.2f} [{low:+.2f}, {high:+.2f}]"
    for snr in SNR:
        row = results[str(snr)]
        irregular = row["irregular_minus_fixed"]
        values = [interval(irregular[k]) for k in ("hit", "accuracy", "mae")]
        values.append(interval(row["profiled_minus_quadratic"]))
        lines.append(" & ".join(["$%d$ dB" % snr, *values]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "persistence_controls.tex").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(per_seed, SEEDS, chunksize=4))
    report = dict(seeds=[SEEDS.start, SEEDS.stop-1], per_cell=len(SEEDS),
                  intervals="5000 paired bootstrap resamples of seeds", results=summarize(rows))
    path = ROOT / "results" / "potts_confirmation" / "persistence_controls.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    write_table(report["results"])
    print(json.dumps(report,indent=2))
