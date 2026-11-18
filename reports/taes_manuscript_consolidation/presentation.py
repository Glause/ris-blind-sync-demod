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
SECTIONS = TEX / "sections"
PHASES = {"positive_real": "Positive real", "uniform_phase": "Random phase"}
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
FULL = ("Proposed", "GA", "MF", "STCI-only", "STCI+LS")
MATCHED = ("Proposed", "GA", "AM-DP", "Full-delay EXPP-I")
FACTORS = [
    ("penalty", "Penalty schedule", ("homotopy", "none", "fixed_terminal")),
    ("topK", "Retained candidates", ("1", "4", "8", "17")),
    ("radius", "Search radius (samples)", ("2", "4", "8", "16")),
    ("rounds", "Outer rounds", ("1", "2", "3")),
]
COLORS = ["#126382", "#a14a13", "#624981", "#28704e", "#91526e", "#535353", "#3976b9"]


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def table(caption, label, columns, headings, rows):
    return "\n".join([
        r"\begin{table*}[!t]", r"\centering\small", rf"\caption{{{caption}}}",
        rf"\label{{{label}}}", rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
        headings + r"\\", r"\midrule", *(row + r"\\" for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\end{table*}", "",
    ])


def format_interval(row, metric, precision):
    point = row[metric]["estimate"]
    low, high = row[metric]["CI95"]
    return f"{point:.{precision}f} [{low:.{precision}f}, {high:.{precision}f}]"


def write_tables(paired, summary):
    main_rows = []
    for scope, caption, methods in [("all", "Full", FULL), ("matched", "Matched", MATCHED)]:
        for method in methods:
            row = paired[f"{scope}|{method}|natural|pooled"]
            metrics = [format_interval(row, key, p) for key, p in zip(METRICS, (2, 2, 3))]
            main_rows.append(" & ".join([caption, LABELS[method], *metrics]))
    main = table(
        r"Gain-averaged natural-completion performance with pointwise 95\% intervals. Full: 2400 observations, 200 seed clusters. Matched: 936 observations, 78 seed clusters.",
        "tab:paired_main", "llccc", r"Cohort & Receiver & Accuracy (\%) & Hit (\%) & MAE (samples)", main_rows)
    (SECTIONS / "consolidated_main_table.tex").write_text(main)
    point = paired["all|Proposed|natural|pooled"]
    (SECTIONS / "consolidated_numbers.tex").write_text(
        "".join(rf"\newcommand{{\Paired{name}}}{{{point[metric]['estimate']:.2f}\%}}" + "\n"
                for name, metric in [("Accuracy", "Modulation_Accuracy"), ("Hit", "Hit_percent")]))
    contrasts = []
    for row in read(ROOT / "analysis/primary_tests.json"):
        low, high = row["CI95"]
        contrasts.append(f"{PHASES[row['phase']]} & {row['baseline']} & {row['endpoint'].capitalize()} & "
                         f"{row['n_clusters']} & {row['Proposed_minus_baseline_pp']:.2f} [{low:.2f}, {high:.2f}] & "
                         rf"\({row['p_Holm'] * 1e4:.2f}\times10^{{-4}}\)")
    primary = table(r"Original gain-specific primary comparisons. Differences are Proposed minus baseline in percentage points, with pointwise 95\% intervals.",
                    "tab:primary_contrasts", "lllrrr",
                    r"Gain & Baseline & Endpoint & Clusters & Difference [95\% CI] & Holm \(p\)", contrasts)
    conditional = []
    conditional_methods = (*FULL, "AM-DP", "Full-delay EXPP-I",
                           "CNN-mean:positive_real", "CNN-mean:uniform_phase", "Oracle")
    for phase, phase_name in PHASES.items():
        for method in conditional_methods:
            row = summary[f"{phase}|{method}|natural|pooled"]
            own, common = row["own_hit_denominator_runs"], row["common_hit_denominator_runs"]
            own_acc = row["Own_hit_accuracy"]["estimate"]
            common_acc = row["Common_hit_accuracy"]["estimate"]
            proposed_acc = row["Common_hit_Proposed_accuracy"]["estimate"]
            conditional.append(f"{phase_name} & {LABELS.get(method, method)} & {own_acc:.2f} ({own}) & "
                               f"{common_acc:.2f} / {proposed_acc:.2f} ({common}) & {row['mean_discrete_objective']:.1f}")
    detail = table(
        r"Conditional phase accuracy (\%) on each method's delay hits and on hits shared with Proposed. Common-hit cells show receiver / Proposed on the same run-weighted subset. Parentheses give run counts. The last column gives the mean common hard-decision objective over feasible returns. Complete scans use the matched cohort.",
        "tab:conditional", "llrrr", "Gain & Receiver & Own hit & Common hit & Mean objective", conditional)
    (SECTIONS / "consolidated_appendix_tables.tex").write_text(primary + detail)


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


def legend(fig, handles, methods, columns):
    fig.legend(handles, [LABELS.get(m, m.split(":")[-1]) for m in methods],
               loc="outside lower center", ncol=columns)


def plot_main(paired, recall, budgets):
    def get(method, snr="pooled", *, scope="all", budget="natural"):
        return paired[f"{scope}|{method}|{budget}|{snr}"]

    fig = plt.figure(figsize=(7.2, 4.75), layout="constrained")
    subfigures = fig.subfigures(2, 1, hspace=.05)
    for i, (scope, methods, title) in enumerate([
        ("all", FULL, "(a) Full cohort"), ("matched", MATCHED, "(b) Matched complete-scan subset"),
    ]):
        panel = subfigures[i]
        axes = panel.subplots(1, 3)
        handles = plot_curves(axes, methods, METRICS,
                              lambda m, snr: get(m, snr, scope=scope), bands=True)
        panel.suptitle(title, fontsize=9)
        panel.legend(handles, [LABELS[m] for m in methods], fontsize=7.2,
                     ncol=len(methods), loc="outside lower center")
    save(fig, "main_performance")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), layout="constrained")
    for i, (ax, (factor, title, settings)) in enumerate(zip(axes.flat, FACTORS)):
        methods = [f"{factor}:{s}" for s in settings]
        handles = plot_curves([ax], methods, ["Modulation_Accuracy"], get)
        ax.set_title(f"({chr(97+i)}) {title}")
        ax.legend(handles, [LABELS.get(m, m.split(":")[-1]) for m in methods], loc="lower right", ncol=2)
    save(fig, "optimization_ablations")

    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.45), layout="constrained")
    for i, (key, label) in enumerate([("local", "Local set"), ("top8", "Top 8"), ("selected", "Selected")]):
        axes[0].plot([r["round"] for r in recall], [100*r[key]/r["n"] for r in recall], "o-",
                     color=COLORS[i], label=label)
    axes[0].set(xlabel="Search round", ylabel="Recall / hit (%)", xticks=[1, 2, 3])
    axes[0].legend(loc="lower right", ncol=3)
    bars = axes[1].bar(["Generation", "Screening", "Ranking"], recall[-1]["failures"], color=COLORS[:3])
    axes[1].bar_label(bars, padding=3)
    axes[1].set(ylabel="Missed observations", ylim=(0, 267))
    save(fig, "candidate_recall")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.42), layout="constrained")
    times = [get(m, scope="matched")["Runtime_mean_ms"]/1000 for m in MATCHED]
    axes[0].barh([LABELS[m] for m in MATCHED], times, color=COLORS[:4])
    axes[0].invert_yaxis()
    axes[0].set_xscale("log")
    axes[0].set(xlabel="Wall time (s)", title="(a) Natural runs")
    x = [budgets[key] for key in ("low", "medium", "high")]
    for i, method in enumerate(MATCHED[1:], start=1):
        rows = [get(method, budget=key) for key in ("low", "medium", "high")]
        axes[1].plot(x, [r["Modulation_Accuracy"]["estimate"] for r in rows], "o-", color=COLORS[i], label=method)
        if method != "GA":
            axes[2].plot(x, [100*r["mean_scan_coverage"] for r in rows], "o-", color=COLORS[i], label=method)
    axes[1].axhline(get("Proposed")["Modulation_Accuracy"]["estimate"], color=COLORS[0], linestyle="--", label="Proposed")
    for ax, key, title in zip(axes[1:], ["Accuracy (%)", "Coverage (%)"], ["(b) Budgeted accuracy", "(c) Scan coverage"]):
        ax.set(xlabel="Budget (s)", ylabel=key, title=title, xticks=x, xticklabels=["0.16", "0.48", "1.61"])
        handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=7.3)
    save(fig, "computational_efficiency")


def plot_qualitative(lock):
    sources = {}
    for filename in ("qualitative_outputs.npz", "qualitative_CNN.npz"):
        with np.load(ROOT / "validation" / filename) as arrays:
            sources.update({key: arrays[key] for key in arrays.files})
    truth, y, k0 = sources["truth"], sources["y"], int(sources["k_true"])
    assert k0 == 1432 and len(truth) == 320
    fig, axes = plt.subplots(4, 2, figsize=(7.0, 5.6), sharex="col", layout="constrained")
    state = lambda array: np.rint(np.angle(array)/(np.pi/2)).astype(int) % 4
    rows = []
    for (left, right), (key, label) in zip(axes, [
        ("proposed", "Proposed"), ("GA", "GA, seed 0"),
        ("AMDP", "AM-DP, first repeat"), ("CNN", "Proposed + positive-only CNN, seed 0"),
    ]):
        seq, k = sources[key], int(sources[key + "_k"])
        aligned = max((q*seq for q in [1, 1j, -1, -1j]), key=lambda a: np.mean(abs(a-truth)<1e-3))
        mismatch = np.flatnonzero(abs(aligned-truth)>=1e-3)
        accuracy = 100*(len(truth)-len(mismatch))/len(truth)
        left.step(np.arange(len(truth)), state(truth), where="post", color="#222222", label="Reference")
        left.step(np.arange(len(truth)), state(aligned), where="post", color=COLORS[0], ls="--", label="Recovered")
        left.scatter(mismatch, state(aligned)[mismatch], marker="x", s=8, c=COLORS[1], linewidths=.7)
        left.set(title=f"{label}  |  {accuracy:.2f}%", ylabel="Phase state", yticks=[0, 1, 2, 3])
        right.plot(abs(y), color="#737373", lw=.38)
        for start, color, ls, name in [(k0, "#222222", "-", "True"), (k, COLORS[1], "--", "Estimated")]:
            right.axvline(start, color=color, ls=ls, label=name)
            right.axvline(start+len(truth), color=color, ls=ls)
        right.set(title=f"Delay {k}  |  error {k-k0:+d} samples", ylabel="Magnitude")
        rows.append(dict(method=label, delay=k, signed_error=k-k0, accuracy_percent=accuracy))
    handles = axes[0, 0].get_legend_handles_labels()[0] + axes[0, 1].get_legend_handles_labels()[0]
    fig.legend(handles, ["Reference phase", "Recovered phase", "True window", "Estimated window"],
               loc="outside upper center", ncol=4)
    axes[-1, 0].set_xlabel("Pulse sample")
    axes[-1, 1].set_xlabel("Received record sample")
    save(fig, "validation_record")
    checkpoint = next(c for c in lock["checkpoints"] if c["family"]=="positive_real" and c["training_seed"]==0)
    (OUT/"qualitative_identity.json").write_text(json.dumps(dict(
        seed=120000, snr_db=-2, gain="positive_real", true_delay=k0, outputs=rows,
        checkpoint=checkpoint["path"], sha256=checkpoint["sha256"]), indent=2)+"\n")


def plot_appendix(summary, matched):
    for phase in PHASES:
        def row(method, snr="pooled", budget="natural"):
            return summary[f"{phase}|{method}|{budget}|{snr}"]

        groups = [
            ("full_cohort", (*FULL, "CNN-mean:positive_real", "CNN-mean:uniform_phase"), row),
            ("matched_natural_scans", MATCHED, lambda m, snr: matched[f"{phase}|{m}|{snr}"]),
            ("ablation_delay", ("delay:native_expp", "delay:direct_argmax"), row),
            ("ablation_score", ("score:raw", "score:profile", "score:hard", "score:regularized"), row),
            *((f"ablation_{factor}", tuple(f"{factor}:{x}" for x in settings), row) for factor, _, settings in FACTORS),
        ]
        for name, methods, values in groups:
            fig, axes = plt.subplots(1, 3, figsize=(5.75, 2.02), layout="constrained")
            handles = plot_curves(axes, methods, METRICS, values)
            legend(fig, handles, methods, min(4, len(methods)))
            save(fig, f"{name}_{phase}")
        for name, panels in [
            ("accuracy_budget", [("Modulation_Accuracy", "Accuracy (%)"), ("Hit_percent", "Hit (%)"), ("Runtime_mean_ms", "Wall time (ms)")]),
            ("coverage_memory", [("mean_scan_coverage", "Scan coverage"), ("sampled_increment_mean_MiB", "RSS increase (MiB)")]),
        ]:
            fig, axes = plt.subplots(1, len(panels), figsize=(5.75, 2.0), layout="constrained")
            for ax, (metric, label) in zip(axes, panels):
                for i, method in enumerate(MATCHED[1:], start=1):
                    values = [row(method, budget=b)[metric] for b in ("low", "medium", "high")]
                    if values[0] is not None:
                        ax.plot([1, 3, 10], [v["estimate"] if isinstance(v, dict) else v for v in values],
                                "o-", color=COLORS[i], label=method)
                ax.set(xlabel="Budget / validation median", ylabel=label, xticks=[1, 3, 10])
            axes[-1].legend(fontsize=6.4)
            save(fig, f"{name}_{phase}")
        rows = read(ROOT/"analysis/candidate_recall_failure.json")
        fig, axes = plt.subplots(1, 2, figsize=(5.75, 2.0), layout="constrained")
        for ax, number in zip(axes, [1, 3]):
            points = [next(r for r in rows if r["phase"]==phase and r["snr"]==s and r["round"]==number) for s in SNRS]
            for i, (key, label) in enumerate(zip(["true_in_local", "top1", "top4", "top8", "selected_hit"],
                                                ["Local set", "Top 1", "Top 4", "Top 8", "Selected"])):
                ax.plot(SNRS, [r[key] for r in points], "o-", color=COLORS[i], label=label)
            ax.set(title=f"Round {number}", xlabel="SNR (dB)", ylabel="Recall / hit (%)")
        axes[-1].legend(fontsize=6.3, ncol=2)
        save(fig, f"recall_{phase}")

        fig, ax = plt.subplots(figsize=(4, 2.32), layout="constrained")
        for name, label in [("LS-EXPP-I fixed window", "Projected gradient"), ("Trust-constr fixed window", "Trust-constr")]:
            ax.plot(SNRS, [row(name, snr)["mean_discrete_objective"] for snr in SNRS], "o-", label=label)
        ax.set(xlabel="SNR (dB)", ylabel="Common discrete objective")
        ax.legend()
        save(fig, f"fixed_window_control_{phase}")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.8, "pdf.fonttype": 42, "legend.framealpha": .93,
                         "axes.grid": True, "grid.alpha": .18, "lines.linewidth": 1.35,
                         "lines.markersize": 3.25})
    paired = read(OUT/"paired_summary.json")
    summary = read(ROOT/"analysis/summary.json")
    lock = read(ROOT/"locked_config.json")
    write_tables(paired["groups"], summary)
    plot_main(paired["groups"], paired["recall"], lock["budgets"])
    plot_qualitative(lock)
    plot_appendix(summary, read(ROOT/"analysis/matched_natural_scan_cohort.json"))


if __name__ == "__main__":
    main()
