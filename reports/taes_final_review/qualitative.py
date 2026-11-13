"""Plot archived predictions only; never synthesize signals or run inference.

Run from the repository root with ``python -m reports.taes_final_review.qualitative``.
The outcome-conditioned median rule selects an illustration, not a configuration.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ris_blind_sync.solver.core import best_phase_acc, hard_quantize

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/taes_final_review"
AUDIT = ROOT / "reports/taes_qualitative_review"
FIGURES = ROOT / "manuscript/IEEE_TAES_regular_template_latex/figures"
NAME = "final_single_record_comparison"
FROZEN = "samplewise__native_expp__raw"
MATH = "samplewise__direct_argmax__regularized"
# Fixed first training initialization, not selected by test accuracy.
CNN = "positive_real__positive_real_init0"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def select_record():
    path = DATA / "test/positive_real.records.jsonl"
    records = read_rows(path)
    methods = [{(r["snr"], r["seed"]): r for r in records if r["method"] == m}
               for m in (FROZEN, MATH)]
    cnn = read_rows(DATA / f"cnn_test/{CNN}.jsonl")
    candidates = []
    for index, c in enumerate(cnn):
        key = c["snr"], c["seed"]
        f, m = (method[key] for method in methods)
        assert f["sample_sha256"] == m["sample_sha256"] == c["sample_sha256"]
        assert f["k_true"] == m["k_true"] == c["k_true"]
        assert c["k_math"] == m["k_est"] and c["acc_math"] == m["accuracy"]
        if c["snr"] not in (-4, -2, 0):
            continue
        errors = [r["k_est"] - r["k_true"] for r in (f, m, c)]
        values = np.array([abs(e) for e in errors] + [r["accuracy"] for r in (f, m, c)])
        eligible = abs(errors[0]) > 0 and (abs(errors[1]) < abs(errors[0]) or abs(errors[2]) < abs(errors[1]))
        candidates.append(dict(index=index, snr=key[0], seed=key[1], rows=(f, m, c),
                               errors=errors, values=values, eligible=eligible))
    assert len(candidates) == 600
    values = np.stack([r["values"] for r in candidates if r["eligible"]])
    median = np.median(values, axis=0)
    q25, q75 = np.quantile(values, [.25, .75], axis=0)
    scale = np.maximum(q75 - q25, [1, 1, 1, .3125, .3125, .3125])
    for r in candidates:
        r["distance"] = float(np.sum(abs(r["values"] - median) / scale))
    chosen = min((r for r in candidates if r["eligible"]),
                 key=lambda r: (r["distance"], r["snr"], r["seed"]))
    selection = dict(
        scope="Illustration only; outcome-conditioned, not a random population example or configuration selection",
        condition="Frozen absolute delay error > 0 and (math improves frozen delay or CNN improves math delay)",
        rule="Minimum L1 distance to eligible-cohort componentwise medians, divided by cohort IQR; ties by SNR then seed",
        metrics=["frozen_abs_error", "math_abs_error", "cnn_abs_error", "frozen_accuracy", "math_accuracy", "cnn_accuracy"],
        scale_floor=[1, 1, 1, .3125, .3125, .3125],
        low_snr_record_count=len(candidates), eligible_count=len(values),
        median=median.tolist(), q25=q25.tolist(), q75=q75.tolist(), scale=scale.tolist(),
        selected_seed=chosen["seed"], selected_snr=chosen["snr"], archive_index=chosen["index"],
        distance=chosen["distance"], cnn_training_initialization=0,
        comparison_top10=[dict(seed=r["seed"], snr=r["snr"], values=r["values"].tolist(), distance=r["distance"])
                          for r in sorted((r for r in candidates if r["eligible"]), key=lambda r: (r["distance"], r["snr"], r["seed"]))[:10]])
    AUDIT.mkdir(exist_ok=True)
    with (AUDIT / "candidate_records.csv").open("w") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["snr", "seed", "archive_index", "eligible", "median_distance",
                         "frozen_signed_error", "math_signed_error", "cnn_signed_error",
                         "frozen_accuracy", "math_accuracy", "cnn_accuracy"])
        for r in candidates:
            writer.writerow([r["snr"], r["seed"], r["index"], r["eligible"], r["distance"],
                             *r["errors"], *r["values"][3:]])
    return chosen, selection


def main():
    chosen, selection = select_record()
    index = chosen["index"]
    inputs = DATA / "test/positive_real.inputs.npz"
    with np.load(inputs) as z:
        y, x, truth = (z[key][index] for key in ("y", "x", "truth"))
    sample_hash = hashlib.sha256(y.tobytes() + x.tobytes() + truth.tobytes()).hexdigest()
    assert sample_hash == chosen["rows"][0]["sample_sha256"]
    paths = [DATA / f"test/positive_real__{name}.npz" for name in (FROZEN, MATH)] + [DATA / f"cnn_test/{CNN}.npz"]
    predictions, details = [], []
    for name, row, path in zip(("Frozen reference", "Confirmed math", "CNN corrected"), chosen["rows"], paths):
        with np.load(path) as z:
            cont = z["m_cont"][index]
        hard = hard_quantize(cont)
        accuracy, aligned = best_phase_acc(hard, truth)
        assert abs(accuracy - row["accuracy"]) < 1e-10
        error_mask = np.abs(aligned - truth) > 1e-3
        assert np.isclose(100 * (1 - error_mask.mean()), accuracy)
        predictions.append((aligned, error_mask))
        details.append(dict(method=name, true_delay=row["k_true"], estimated_delay=row["k_est"],
                            signed_delay_error=row["k_est"] - row["k_true"], accuracy=accuracy,
                            erroneous_samples=int(error_mask.sum()), global_phase_rotation=[float((aligned[0]/hard[0]).real), float((aligned[0]/hard[0]).imag)]))
    selection.update(sample_sha256=sample_hash, methods=details,
                     checkpoint_sha256=chosen["rows"][2]["checkpoint_sha256"],
                     signal_length=len(y), pulse_length=len(x), index_convention="zero-based; support [k,k+M)",
                     alignment="One QPSK global rotation per method, as in reported metric; no temporal shift",
                     second_failure_figure=False)
    plt.rcParams.update({"font.size":8, "axes.labelsize":8, "axes.titlesize":8,
                         "legend.fontsize":6.6, "xtick.labelsize":7, "ytick.labelsize":7,
                         "pdf.fonttype":42, "ps.fonttype":42, "savefig.dpi":300})
    FIGURES.mkdir(exist_ok=True)
    state = lambda m: np.rint(np.angle(m) / (np.pi / 2)).astype(int) % 4
    t = np.arange(len(truth))
    amplitude = np.abs(y)
    k0 = chosen["rows"][0]["k_true"]
    figure_names = {}
    def save_panel(fig, name):
        paths_out = {}
        for ext in ("pdf", "eps", "png"):
            path_out = FIGURES / f"{name}.{ext}"
            kwargs = {"metadata":{"CreationDate":None, "ModDate":None}} if ext=="pdf" else {}
            fig.savefig(path_out, bbox_inches="tight", **kwargs)
            paths_out[ext] = digest(path_out)
        plt.close(fig)
        figure_names[name] = paths_out

    for (recovered, errors), row, tag in zip(
            predictions, details, ("frozen", "math", "cnn")):
        phase_fig, phase_ax = plt.subplots(figsize=(3.45, 2.15), layout="constrained")
        phase_ax.step(t, state(truth), where="post", color="#202020", lw=1.0, label="True")
        phase_ax.step(t, state(recovered), where="post", color="#0072B2", ls="--", lw=.8, label="Recovered")
        phase_ax.scatter(t[errors], state(recovered)[errors], marker="x", color="#C33C23",
                         s=7, linewidths=.6, label="Error", zorder=4)
        phase_ax.set(xlim=(0, len(truth)), ylim=(-.25, 3.6), yticks=[0,1,2,3],
                     ylabel="Phase state", xlabel="Sample within pulse",
                     title=f"{row['method']}: accuracy {row['accuracy']:.3f}%")
        phase_ax.legend(loc="upper right", ncol=3, frameon=False, handlelength=1.5, columnspacing=.8)
        phase_ax.grid(color=".9", lw=.4)
        save_panel(phase_fig, f"single_record_{tag}_phase")

        window_fig, window_ax = plt.subplots(figsize=(3.45, 2.15), layout="constrained")
        window_ax.axvspan(k0, k0+len(x), color="#E5F3FA", zorder=0)
        window_ax.plot(np.arange(len(y)), amplitude, color=".5", lw=.35, zorder=1)
        ymax = float(amplitude.max()) * 1.08
        k = row["estimated_delay"]
        for start, color, style, label in [(k0, "#0072B2", "-", "True window"),
                                           (k, "#D55E00", "--", "Estimated")]:
            window_ax.plot([start, start, start+len(x), start+len(x)],
                           [0, ymax*.88, ymax*.88, 0], color=color, ls=style, lw=1,
                           label=label, zorder=3)
        window_ax.set(xlim=(0,len(y)), ylim=(0,ymax), ylabel=r"$|y[n]|$",
                      xlabel="Record sample n (zero-based)",
                      title=f"True $k_0$={k0}; estimate={k} ({row['signed_delay_error']:+d})")
        window_ax.legend(loc="upper left", frameon=False, fontsize=6.5)
        inset = window_ax.inset_axes([.70,.51,.28,.43])
        lo, hi = k0-7, k0+9
        inset.plot(np.arange(lo,hi+1), amplitude[lo:hi+1], color=".55", lw=.55)
        inset.axvline(k0, color="#0072B2", lw=1)
        inset.axvline(k, color="#D55E00", ls="--", lw=1)
        inset.set(xlim=(lo,hi), xticks=[k0-5,k0,k0+5], xticklabels=["−5","0","5"], yticks=[])
        inset.tick_params(labelsize=6, pad=1)
        inset.set_title("Start offset", fontsize=6, pad=2)
        save_panel(window_fig, f"single_record_{tag}_window")
    sources = [inputs, DATA/"test/positive_real.records.jsonl", DATA/f"cnn_test/{CNN}.jsonl", *paths]
    selection["sources"] = {str(p.relative_to(ROOT)):digest(p) for p in sources}
    selection["figure_sha256"] = figure_names
    (AUDIT/"selection.json").write_text(json.dumps(selection, indent=2)+"\n")
    print(json.dumps({k:selection[k] for k in ("selected_seed","selected_snr","methods")}, indent=2))


if __name__ == "__main__":
    main()
