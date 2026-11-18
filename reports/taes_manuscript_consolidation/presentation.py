"""Render manuscript tables and figures from the frozen campaign and paired summary."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aggregate import OUT, ROOT, SNRS, read

TEX = Path("manuscript/IEEE_TAES_regular_template_latex")
FIGURES = TEX / "figures/consolidated"
MANUSCRIPT = TEX / "pc_drlu_draft.tex"
LABELS = {
    "Proposed": "Proposed", "GA": "GA", "AM-DP": "AM-DP",
    "Full-delay EXPP-I": "Full-delay EXPP-I", "MF": "MF",
    "STCI-only": "STCI", "STCI+LS": "STCI + LS",
    "CNN-mean:positive_real": "Positive-only CNN", "CNN-mean:uniform_phase": "Phase-augmented CNN",
    "penalty:homotopy": "Scheduled", "penalty:none": "None", "penalty:fixed_terminal": "Fixed terminal",
    "delay:native_expp": "Projected", "delay:direct_argmax": "Exact argmax",
    "score:raw": "Raw", "score:profile": "Stabilized", "score:regularized": "Regularized", "score:hard": "Hard QPSK",
}
METRICS = {"Modulation_Accuracy": "Accuracy (%)", "Hit_percent": "Hit (%)", "Delay_MAE": "MAE (samples)"}
MATCHED = ("Proposed", "GA", "AM-DP", "Full-delay EXPP-I")
TEST_METHODS = (*MATCHED, "MF", "STCI-only", "STCI+LS")
FACTORS = [
    ("penalty", "Penalty schedule", ("homotopy", "none", "fixed_terminal")),
    ("topK", "Retained candidates", ("1", "4", "8", "17")),
    ("radius", "Search radius (samples)", ("2", "4", "8", "16")),
]
COLORS = ["#126382", "#a14a13", "#624981", "#28704e", "#91526e", "#535353", "#3976b9"]


def update_manuscript_block(name, contents):
    start = f"% BEGIN GENERATED: {name}\n"
    end = f"% END GENERATED: {name}\n"
    manuscript = MANUSCRIPT.read_text()
    if manuscript.count(start) != 1 or manuscript.count(end) != 1:
        raise ValueError(f"Missing or duplicated generated TeX block: {name}")
    before, rest = manuscript.split(start, 1)
    if end not in rest:
        raise ValueError(f"Invalid generated TeX block boundaries: {name}")
    _, after = rest.split(end, 1)
    updated = before + start + contents.rstrip("\n") + "\n" + end + after
    if manuscript != updated:
        MANUSCRIPT.write_text(updated)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def table(caption, label, columns, headings, rows):
    return "\n".join([
        r"\begin{table*}[!t]", r"\centering\small", rf"\caption{{{caption}}}",
        rf"\label{{{label}}}", rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
        headings + r"\\", r"\midrule", *(row if row == r"\midrule" else row + r"\\" for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\end{table*}", "",
    ])


def format_interval(row, metric, precision):
    point = row[metric]["estimate"]
    low, high = row[metric]["CI95"]
    return f"{point:.{precision}f} [{low:.{precision}f}, {high:.{precision}f}]"


def write_tables(paired):
    main_rows = []
    rows = {method: paired[f"all|{method}|natural|pooled"] for method in TEST_METHODS}
    best_values = {
        key: select(row[key]["estimate"] for row in rows.values())
        for key, select in zip(METRICS, (max, max, min))
    }
    best_cost = min(row["mean_discrete_objective"] for row in rows.values())
    best_time = min(row["Runtime_mean_ms"] for row in rows.values())

    def mark(point, best, formatted):
        return rf"\textbf{{{formatted}}}" if point == best else formatted

    for method, row in rows.items():
        metrics = []
        for key, precision in zip(METRICS, (2, 2, 3)):
            point, interval = format_interval(row, key, precision).split(" ", 1)
            metrics.append(f"{mark(row[key]['estimate'], best_values[key], point)} {interval}")
        cost = row["mean_discrete_objective"]
        time = row["Runtime_mean_ms"]
        main_rows.append(" & ".join([LABELS[method], *metrics, mark(cost, best_cost, f"{cost:.2f}"),
                                    mark(time, best_time, f"{time/1000:.3f}")]))
    main = table(
        r"All 200 seeds (2400 observations) and both gain conditions. "
        r"Brackets give pointwise 95\% intervals. $J$ is evaluated on the returned hard sequence with an exact gain fit. "
        r"Time is the mean per run without a cutoff, per GA seed or AM-DP repeat. Bold marks the best point estimate in each column.",
        "tab:paired_main", "lcccrr",
        r"Method & Mod. accuracy (\%) & Delay hit (\%) & Delay MAE (samples) & Mean $J$ & Time (s)", main_rows)
    update_manuscript_block("main-table", main)
    point = paired["all|Proposed|natural|pooled"]
    update_manuscript_block("numbers",
        "".join(rf"\newcommand{{\Paired{name}}}{{{point[metric]['estimate']:.2f}\%}}" + "\n"
                for name, metric in [("Accuracy", "Modulation_Accuracy"), ("Hit", "Hit_percent")]))

def write_scan_findings(scans):
    rows = {method: scans["groups"][f"{method}|pooled"] for method in MATCHED}
    proposed, ga, am, expp = (rows[m] for m in MATCHED)
    accuracy = lambda row: row["Modulation_Accuracy"]["estimate"]
    delta = scans["paired_differences_ci95"]["Full-delay EXPP-I|pooled"]["Modulation_Accuracy"]
    winner = min(rows, key=lambda method: rows[method]["mean_discrete_objective"])
    expp_hit_delta = expp["Hit_percent"]["estimate"] - proposed["Hit_percent"]["estimate"]
    text = (
        f"Proposed returns {accuracy(proposed):.2f}\\% modulation accuracy in "
        f"{proposed['Runtime_mean_ms']/1000:.3f} s per record. "
        f"GA and AM-DP return {accuracy(ga):.2f}\\% and {accuracy(am):.2f}\\%, respectively. "
        f"Full-delay EXPP-I returns {accuracy(expp):.2f}\\% in {expp['Runtime_mean_ms']/1000:.3f} s "
        f"and its exact-delay hit rate differs from Proposed by {expp_hit_delta:+.2f} percentage points. "
        f"The paired modulation-accuracy difference (Proposed minus full-delay EXPP-I) has a "
        f"pointwise 95\\% interval of [{delta[0]:.2f}, {delta[1]:.2f}] percentage points. "
        f"{winner} attains the lowest mean $J$ among the four optimizers. "
        "Objective value and recovery accuracy should be read separately. "
        "The full-delay EXPP-I comparison reflects both its larger set of fitted windows and its different ranking criterion."
    )
    update_manuscript_block("scan-findings", text)


def plot_curves(axes, methods, metrics, values, *, bands=False):
    handles = []
    for i, method in enumerate(methods):
        rows = [values(method, snr) for snr in SNRS]
        for ax, key in zip(axes, metrics):
            point = [row[key]["estimate"] for row in rows]
            line, = ax.plot(SNRS, point, color=COLORS[i], marker=["o", "s", "^", "D", "v", "P", "X"][i],
                            linestyle=["-", "--", "-.", ":", "-", "--", "-."][i])
            if bands:
                low, high = np.array([row[key]["CI95"] for row in rows]).T
                ax.fill_between(SNRS, low, high, color=COLORS[i], alpha=.12, linewidth=0)
            ax.set(xlabel="SNR (dB)", ylabel=METRICS[key], xticks=SNRS)
        handles.append(line)
    return handles


def curve_label(method):
    if method.startswith("topK:"):
        return rf"$K={method.split(':')[1]}$"
    if method.startswith("radius:"):
        return rf"$H={method.split(':')[1]}$"
    if method.startswith("rounds:"):
        return f"{method.split(':')[1]} rounds" if method != "rounds:1" else "1 round"
    return LABELS.get(method, method)


def write_round_table(paired, recall):
    rows = []
    for counts in recall:
        number, n = counts["round"], counts["n"]
        row = paired[f"all|rounds:{number}|natural|pooled"]
        rates = [f"{100*counts[key]/n:.2f}" for key in ("local", "top8", "selected")]
        rows.append(" & ".join([str(number), *rates, f"{row['mean_discrete_objective']:.2f}",
                    f"{row['Modulation_Accuracy']['estimate']:.2f}", f"{row['Runtime_mean_ms']:.2f}"]))
    rounds = table(
        r"Effect of the stopping round on the proposed search over 2400 observations. "
        r"Local set and Top 8 give true-window retention rates. Delay hit gives the selected-window hit rate. "
        r"$J$ is evaluated after hard decisions and gain refitting.",
        "tab:search_progress", "rrrrrrr",
        r"Rounds & Local set (\%) & Top 8 (\%) & Delay hit (\%) & Mean $J$ & Modulation accuracy (\%) & Time (ms)", rows)
    update_manuscript_block("rounds-table", rounds)


def plot_main(paired, budgets):
    def get(method, snr="pooled", *, budget="natural"):
        return paired[f"all|{method}|{budget}|{snr}"]

    markers = ("o", "s", "^", "D", "v", "P", "o")
    dashes = ("-", "--", "-.", ":", (0, (6, 2)), (0, (4, 4)), (4, (4, 4)))
    for j, metric in enumerate(METRICS):
        fig, ax = plt.subplots(figsize=(3.42, 2.55 if j < 2 else 2.14), layout="constrained")

        handles = []
        for i, method in enumerate(TEST_METHODS):
            rows = [get(method, snr)[metric] for snr in SNRS]
            point = [row["estimate"] for row in rows]
            low, high = np.array([row["CI95"] for row in rows]).T
            color = COLORS[i]
            ax.fill_between(SNRS, low, high, color=color, alpha=.08, linewidth=0, zorder=1)
            open_marker = i in (3, 6)
            line, = ax.plot(SNRS, point, color=color, linestyle=dashes[i], marker=markers[i],
                            markerfacecolor="none" if open_marker else color,
                            markeredgewidth=.85, markersize=6.5 if i == 6 else 5.5 if i == 3 else 3.4,
                            zorder=4 if open_marker else 3)
            handles.append(line)
        ax.set(xlabel="SNR (dB)", ylabel=METRICS[metric], xticks=SNRS)
        if j == 0:
            ax.set_ylim(0, 105)
            ax.legend(handles, [LABELS[m] for m in TEST_METHODS], loc="lower right",
                      ncol=3, fontsize=6.8, columnspacing=.7, handletextpad=.35,
                      labelspacing=.24, borderaxespad=.55)
        elif j == 2:
            ax.set_ylim(bottom=-.55, top=17)
            ax.legend(handles, [LABELS[m] for m in TEST_METHODS], loc="upper right",
                      ncol=3, fontsize=6.8, columnspacing=.65, handletextpad=.32,
                      labelspacing=.22, borderaxespad=.5)
        save(fig, f"performance_{j+1}")

    for factor, _, settings in FACTORS:
        fig, ax = plt.subplots(figsize=(2.45, 2.08), layout="constrained")
        methods = [f"{factor}:{value}" for value in settings]
        handles = plot_curves([ax], methods, ["Modulation_Accuracy"], get)
        ax.legend(handles, [curve_label(m) for m in methods], loc="lower right", fontsize=6.5)
        save(fig, f"optimization_{factor}")

    x = [budgets[key] for key in ("low", "medium", "high")]
    for metric, name, ylabel in [("Modulation_Accuracy", "accuracy", "Accuracy (%)"),
                                 ("mean_scan_coverage", "coverage", "Windows tested (%)")]:
        fig, ax = plt.subplots(figsize=(3.5, 1.98), layout="constrained")
        for i, method in enumerate(MATCHED[1:], start=1):
            if name == "coverage" and method == "GA":
                continue
            rows = [get(method, budget=key) for key in ("low", "medium", "high")]
            values = [r[metric]["estimate"] if name == "accuracy" else 100*r[metric] for r in rows]
            ax.plot(x, values, "o-", color=COLORS[i], label=method)
        if name == "accuracy":
            ax.axhline(get("Proposed")["Modulation_Accuracy"]["estimate"],
                       color=COLORS[0], linestyle="--", label="Proposed")
        ax.set(xlabel="Time budget (s)", ylabel=ylabel, xticks=x, xticklabels=["0.16", "0.48", "1.61"])
        ax.legend(loc="center right" if name == "accuracy" else "upper left", fontsize=7)
        save(fig, f"efficiency_{name}")


def plot_qualitative(lock):
    sources = {}
    for filename in ("qualitative_outputs.npz", "qualitative_CNN.npz"):
        with np.load(ROOT / "validation" / filename) as arrays:
            sources.update({key: arrays[key] for key in arrays.files})
    truth, y, k0 = sources["truth"], sources["y"], int(sources["k_true"])
    assert k0 == 1432 and len(truth) == 320

    def state(array):
        return np.rint(np.angle(array)/(np.pi/2)).astype(int) % 4

    rows = []
    for key, label in [
        ("proposed", "Proposed"), ("GA", "GA, seed 0"),
        ("AMDP", "AM-DP, first repeat"), ("CNN", "Proposed + positive-only CNN, seed 0"),
    ]:
        seq, k = sources[key], int(sources[key + "_k"])
        aligned = max((q*seq for q in [1, 1j, -1, -1j]), key=lambda a: np.mean(abs(a-truth)<1e-3))
        mismatch = np.flatnonzero(abs(aligned-truth)>=1e-3)
        accuracy = 100*(len(truth)-len(mismatch))/len(truth)
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.16, 1.55), layout="constrained")
        for ax in (left, right):
            ax.grid(False)
        left.step(np.arange(len(truth)), state(truth), where="post", color="k", label="True")
        left.step(np.arange(len(truth)), state(aligned), where="post", color="#1f77b4", ls="--", label="Recovered")
        left.scatter(mismatch, state(aligned)[mismatch], marker="x", s=7, c="#c7252c", linewidths=.7, zorder=4)
        left.set(xlabel="Pulse sample", ylabel="Phase state", yticks=[0, 1, 2, 3])
        right.plot(abs(y), color=".6", lw=.4)
        for start, color, ls, name in [(k0, "k", "-", "True"), (k, "#d95f02", "--", "Estimated")]:
            right.axvline(start, color=color, ls=ls, label=name)
            right.axvline(start+len(truth), color=color, ls=ls)
        right.set(xlabel="Received record sample", ylabel="Magnitude")
        if key == "proposed":
            left.legend(loc="lower left", fontsize=7, ncol=2)
            right.legend(loc="upper right", fontsize=7, ncol=2)
        save(fig, f"validation_{key.lower()}")
        rows.append(dict(method=label, delay=k, signed_error=k-k0, accuracy_percent=accuracy))
    checkpoint = next(c for c in lock["checkpoints"] if c["family"]=="positive_real" and c["training_seed"]==0)
    (OUT/"qualitative_identity.json").write_text(json.dumps(dict(
        seed=120000, snr_db=-2, gain="positive_real", true_delay=k0, outputs=rows,
        checkpoint=checkpoint["path"], sha256=checkpoint["sha256"]), indent=2)+"\n")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.8, "pdf.fonttype": 42, "legend.framealpha": .93,
                         "axes.grid": True, "grid.alpha": .18, "lines.linewidth": 1.35,
                         "lines.markersize": 3.25})
    paired = read(OUT/"paired_summary.json")
    scans = read(OUT/"complete_scan_summary.json")
    assert paired["lock_id"] == scans["lock_id"]
    groups = paired["groups"] | {f"all|{method}|natural|{snr}": row
                                for key, row in scans["groups"].items()
                                for method, snr in [key.split("|")]}
    lock = read(ROOT/"locked_config.json")
    write_tables(groups)
    write_scan_findings(scans)
    write_round_table(groups, paired["recall"])
    plot_main(groups, lock["budgets"])
    plot_qualitative(lock)


if __name__ == "__main__":
    main()
