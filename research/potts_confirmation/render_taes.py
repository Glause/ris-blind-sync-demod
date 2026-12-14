"""Validate replay records and rebuild the TAES comparison panels and tables."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.transforms import Bbox
import numpy as np

from campaign import make_case
from adaptive import init_grid, mm_bcd, rx
from common import Q, build_sliding_matrix, stci_coarse
from recv import noise_var
from tvdp import tv_rx
from replay_taes import delayed_slicer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reports/taes_manuscript_consolidation"))
from figures_diagnostics import align_phase, band_color, comparison_panel, phase_state, plot_validation
from presentation import experiment_style, save_experiment
from pulse_compression import compression

PAPER = next((ROOT / "manuscript").glob("*/pc_drlu_draft.tex")).parent
METHODS = ("prop", "full", "tv", "stci_dp", "stci_slice", "mf_slice")
LABELS = ("Proposed", "Full-delay DP", "Quadratic DP", "STCI + DP", "STCI + slicer", "MF + slicer")
COMPACT_LABELS = ("Proposed", "Full DP", "QDP", "STCI+DP", "STCI+SL", "MF+SL")
COLORS = ("#006c91", "#29824f", "#744885", "#b34e15", "#68707b", "#8d4c62", "#333333")
MARKERS = ("o", "D", "^", "s", "P", "v", "x")
STYLES = ("-", ":", "-.", "--", (0, (4, 3)), (0, (6, 2)), ":")
SNRS = (-6, -4, -2, 0, 2, 4, 6)


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def indexed(rows, identity):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in identity)
        if key in result:
            raise ValueError(f"Duplicate identity: {key}")
        result[key] = row
    return result


def verify(rows, expected, identity):
    actual = indexed(rows, identity)
    old = indexed(expected, identity)
    if actual.keys() != old.keys():
        raise ValueError(f"Coverage differs: {len(actual)} rerun, {len(old)} archived")
    bad = [k for k in actual if any(actual[k][m] != old[k][m] for m in ("acc", "hit", "mae"))]
    if bad:
        raise ValueError(f"{len(bad)} mismatches, first: {bad[:3]}")


def interval(rows, metric):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["seed"]].append(float(r[metric]))
    assert len({len(v) for v in grouped.values()}) == 1
    values = np.array([np.mean(grouped[k]) for k in sorted(grouped)])
    rng = np.random.default_rng(42)
    samples = rng.choice(values, size=(2000, len(values))).mean(axis=1)
    return values.mean(), *np.percentile(samples, [2.5, 97.5])


def scenario():
    y, x, k0, m0 = make_case(dict(seed=3000000, snr=-4, gain="random_phase"))
    stci = stci_coarse(build_sliding_matrix(y, len(x)), x)
    z = (y[stci:stci+len(x)] * x.conj())[None, :] / np.sqrt(noise_var(y))
    states, _ = mm_bcd(z, init_grid(z, 4.0), rounds=8)
    pairs = [rx(y, x), rx(y, x, P=10**9), tv_rx(y, x), (stci, Q[states[0]]),
             delayed_slicer(y,x,"stci_slice"), delayed_slicer(y,x,"mf_slice")]
    return dict(y=y, x=x, k_true=k0, truth=m0, methods=LABELS,
                delays=[k for k, _ in pairs], sequences=[m for _, m in pairs])


def overview(data, *, clock=False, save=save_experiment):
    """Echo, joint receiver, and output arrangement from the EXPP draft."""
    fig, page = plt.subplots(figsize=(7.28, 2.95))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    page.set(xlim=(0, 100), ylim=(0, 42))
    page.axis("off")
    ink, teal, muted, orange = "#183749", "#00756d", "#596b77", "#a9532e"

    def label(x, y, content, size=8, color=ink):
        page.text(x, y, content, ha="center", va="center", fontsize=size, color=color)

    def arrow(x, y, xx, yy):
        page.annotate("", xy=(xx, yy), xytext=(x, y),
                      arrowprops=dict(arrowstyle="-|>", linewidth=.85, color=teal))

    heading = "Blind delay estimation" if clock else "Joint delay and phase recovery"
    for left, right, title in [(1, 23, "Modulated echo"), (26, 74, heading),
                               (77, 99, "Receiver output")]:
        page.plot([left, right], [40.5, 40.5], color=teal, lw=1.15)
        label((left+right)/2, 38.4, title, 10)
    along, across = np.array([.81, .59]), np.array([-.59, .81])
    vertex = np.array([5.3, 27.8])
    t = np.linspace(-3, 3, 51)
    rim = vertex + t[:, None]*across + .18*t[:, None]**2*along
    page.add_patch(Polygon(np.vstack([rim, vertex-.62*along]), fc="#c7d7de", ec=ink, lw=.8))
    focus = vertex + 2.8*along
    for point in (rim[0], rim[-1]):
        page.plot([point[0], focus[0]], [point[1], focus[1]], color=ink, lw=.65)
    page.plot([5.3, 4.1, 6.1], [27.3, 23.8, 23.8], color=ink, lw=.8)
    for i in range(4):
        for j in range(3):
            page.add_patch(Rectangle((16+i*1.3+j*.24, 26+j*1.6+i*.48), 1.25, 1.4,
                                     facecolor=("#448d8a", "#bddad6", "#dc995b")[(i+j)%3],
                                     edgecolor="white", linewidth=.35))
    label(5, 22.2, "Radar")
    label(19, 35.2, "RIS")
    arrow(9, 32.2, 16, 33.7)
    arrow(16, 27.8, 9, 28.2)
    label(12.6, 35.2, "LFM")
    label(12.6, 25.8, r"$g\,x\,m$", color=orange)
    ranking = ("Rank by clock evidence", "Sum over periods, offsets and phases") if clock else (
        "Rank and recheck", "Profiled residual + persistence penalty")
    for y, heading, detail in [
            (25, "Screen delay windows", "Short-time coherence · Top-$P$ starts"),
            (13, "Fit each window", "Four-state Viterbi + least-squares gain"),
            (1, *ranking)]:
        page.add_patch(Rectangle((27, y), 45, 10, fc="#f0f6f5", ec="#afc6c5", lw=.6))
        label(54.5, y+6.5, heading, 9, teal)
        label(54.5, y+2.7, detail, 7.6)
    for x0, y0 in [(30.1, 27.7), (31.0, 28.9), (31.8, 30.1)]:
        page.add_patch(Rectangle((x0,y0),9,2.0,fc="none",ec=teal,lw=.6))
    for i in range(2):
        for a in range(4):
            for b in range(4):
                page.plot([30+4*i,34+4*i],[15.5+1.55*a,15.5+1.55*b],color="#9bb9b6",lw=.35)
    page.plot([30,34,38],[17.05,17.05,18.60],"o-",color=teal,lw=.9,ms=2.2)
    page.bar([31,34.4,37.8],[4,1.4,3],bottom=3,width=1.8,color=[muted,teal,muted])
    arrow(22.2, 28.5, 26.8, 29.5)
    arrow(54.5, 25, 54.5, 22.9)
    arrow(54.5, 13, 54.5, 10.9)
    arrow(72, 6, 77, 9.5)

    y, x, k0, truth = (data[k] for k in ("y", "x", "k_true", "truth"))
    m = align_phase(data["sequences"][0], truth)
    bare, fit = compression(y, x, 1), compression(y, x, m)
    normalizer = compression(y, x, truth)[k0]
    lag = np.arange(len(bare))-k0
    for left, values, name, color in [(0.04, bare, "Bare pulse compression", orange),
                                       (.78, fit, "Recovered pulse compression", teal)]:
        ax = fig.add_axes([left, .10, .19, .30])
        ax.plot(lag, values/normalizer, color=color, lw=.9)
        ax.axvline(0, color=muted, linestyle=":", lw=.65)
        ax.set(xlim=(-32, 32), ylim=(0, 1.2), xticks=[0], xticklabels=[r"$k_0$"], yticks=[])
        label(100*(left+.095), 18.4, name, 7.5, color)
    ax = fig.add_axes([.78, .56, .19, .22])
    for seq, col, ls in [(truth, muted, "-"), (m, teal, "--")]:
        ax.step(np.arange(len(seq)), phase_state(seq), where="post", color=col, ls=ls, lw=.8)
    ax.set(xlim=(0, len(m)-1), ylim=(-.25, 3.25), xticks=[], yticks=[])
    label(87.5, 34.6, "Recovered RIS states", 8, teal)
    save(fig, "receiver_overview", bbox_inches=None)


def trellis():
    fig, ax = plt.subplots(figsize=(3.1, 1.55))
    fig.subplots_adjust(left=.13, right=.98, bottom=.23, top=.97)
    for i in range(3):
        for a in range(4):
            for b in range(4):
                ax.plot([i, i+1], [a, b], lw=.45, color="#d0dadc", zorder=1)
    ax.plot(range(4), [1, 1, 2, 2], "o-", lw=1.4, color=COLORS[0], zorder=3)
    ax.text(.49, 1.13, "0", ha="center", va="bottom", color=COLORS[0])
    ax.text(1.52, 1.7, r"$\beta$", ha="center", va="bottom", color=COLORS[0])
    for i in range(4):
        ax.scatter([i]*4, range(4), s=8, facecolor="white", edgecolor="#68848d", zorder=2)
    ax.set(xlabel="Within-window sample", ylabel="State", xlim=(-.15, 3.15), ylim=(-.3, 3.3),
           xticks=range(4), xticklabels=[r"$i-1$", r"$i$", r"$i+1$", r"$i+2$"],
           yticks=range(4), yticklabels=["1", "$j$", "$-1$", "$-j$"])
    ax.grid(False)
    save_experiment(fig, "potts_trellis", bbox_inches=None)


def trace(ax, index, x, y, label):
    color=COLORS[index]
    ax.plot(x, y, marker=MARKERS[index], linestyle=STYLES[index], color=color,
            markerfacecolor="none" if index==1 else color, label=label)


def inset_legend(ax, *, columns=1, upper=False, fontsize=6.2):
    """Place a compact legend in a region free of the plotted center lines."""
    legend = ax.legend(loc="center", fontsize=fontsize, ncol=columns, labelspacing=.15,
                       borderpad=.29, handlelength=1.2, handletextpad=.35, columnspacing=.6)
    ax.figure.canvas.draw()
    extent = legend.get_window_extent()
    half_w, half_h = extent.width/2 + 3, extent.height/2 + 3
    box = ax.bbox
    paths = [line.get_path().transformed(ax.transData) for line in ax.lines]
    positions = [(x, y) for x in np.linspace(box.x0+half_w, box.x1-half_w, 22)
                 for y in np.linspace(box.y0+half_h, box.y1-half_h, 28)]
    if positions and box.width>2*half_w and box.height>2*half_h:
        def score(point):
            x, y = point
            area = Bbox.from_extents(x-half_w, y-half_h, x+half_w, y+half_h)
            overlaps = sum(path.intersects_bbox(area, filled=False) for path in paths)
            return (overlaps, (box.x1-x)**2 + ((box.y1 if upper else box.y0)-y)**2)
        best = min(positions, key=score)
        legend.set_bbox_to_anchor(ax.transAxes.inverted().transform(best))
    else:
        legend.set_loc("best")
    return legend


def curves(main, diag, extra, segment):
    for index, metric in enumerate(("acc", "hit", "mae")):
        wide = index < 2
        fig, ax = comparison_panel(wide=wide, landscape=not wide)
        for j, (method, label) in enumerate(zip(METHODS, LABELS)):
            data = [interval([r for r in main if r["method"] == method and r["snr"] == snr], metric)
                    for snr in SNRS]
            values, low, high = np.array(data).T * (100 if metric == "hit" else 1)
            trace(ax, j, SNRS, values, label if wide else COMPACT_LABELS[j])
            ax.fill_between(SNRS, low, high, color=band_color(COLORS[j]), linewidth=0)
        ax.set(xlabel="SNR (dB)", ylabel={"acc":"Accuracy (%)", "hit":"Delay hit (%)", "mae":"MAE (samples)"}[metric], xticks=SNRS)
        if metric != "mae":
            ax.set(ylim=(0, 105))
        inset_legend(ax, columns=2 if wide else 3, upper=metric=="mae")
        save_experiment(fig, f"performance_{index+1}", bbox_inches=None)

    for metric, filename, ylabel in [("db", "compression_level_snr", "True-onset level (dB)"),
                                     ("hit", "compression_peak_hit_snr", "Compression peak hit (%)")]:
        fig, ax = comparison_panel(landscape=True)
        for j, (method, label) in enumerate(zip((*METHODS,"bare"),(*COMPACT_LABELS,"Bare LFM"))):
            data = [[r for r in diag if r["method"] == method and r["snr"] == snr] for snr in SNRS]
            y = [np.median([r["db"] for r in rows]) if metric == "db" else
                 100*np.mean([r["peak"] == r["k0"] for r in rows]) for rows in data]
            trace(ax, j, SNRS, y, label)
        ax.set(xlabel="SNR (dB)", ylabel=ylabel, xticks=SNRS)
        if metric == "hit": ax.set(ylim=(0,105))
        inset_legend(ax, columns=2, upper=metric=="hit", fontsize=5.7)
        save_experiment(fig, filename, bbox_inches=None)

    subset = [r for r in main if r["gain"] == "random_phase" and r["seed"] < 3000100]
    controls = subset + [r for r in extra if r["block"] in ("abl_align", "abl_search")]
    for filename, specs, snrs in [
            ("optimization_penalty", [("align_prop","Profiled DP"),("align_tv","Quadratic DP")], (-6,-4,-2,0)),
            ("optimization_topK", [("P1H2","$P=1$"),("P16H2","$P=16$"),("prop","$P=64$"),("P256H2","$P=256$")], (-4,-2)),
            ("optimization_radius", [("P64H0","$H=0$"),("prop","$H=2$")], (-4,-2))]:
        fig, ax = comparison_panel(landscape=True)
        for j,(method,label) in enumerate(specs):
            values=[np.mean([r["acc"] for r in controls if r["method"]==method and r["snr"]==snr]) for snr in snrs]
            trace(ax, j, snrs, values, label)
        ax.set(xlabel="SNR (dB)", ylabel="Accuracy (%)", xticks=snrs, ylim=(0,105))
        ax.legend(loc="lower right", fontsize=6.5)
        save_experiment(fig, filename, bbox_inches=None)

    for filename, mode, field, xlabel in [
            ("efficiency_accuracy","dwell","D","Samples per state"),
            ("efficiency_coverage","fs","fs",r"Sampling rate $f_s/B$")]:
        fig, ax = comparison_panel(wide=True, landscape=True)
        rows=[r for r in segment if r["mode"]==mode and r["method"]=="prop"]
        x=sorted({r[field] for r in rows})
        for j,snr in enumerate((-4,-2,0)):
            y=[np.mean([r["acc"] for r in rows if r["snr"]==snr and r[field]==v]) for v in x]
            trace(ax, j, x, y, f"{snr} dB")
        ax.set(xlabel=xlabel,ylabel="Accuracy (%)",xticks=[v for v in x if mode!="dwell" or v!=10],ylim=(0,105))
        ax.legend(loc="lower right",fontsize=7)
        save_experiment(fig, filename, bbox_inches=None)


def write_tables(main, panels, diag, extra, timing):
    tables = PAPER/"tables"
    def fmt(rows, metric):
        a, low, high = interval(rows, metric)
        scale = 100 if metric == "hit" else 1
        return f"{scale*a:.2f} [{scale*low:.2f}, {scale*high:.2f}]"

    lines = [
        r"\begin{table*}[!t]",r"\centering",
        r"\caption{Pooled performance on 200 seed clusters, seven SNRs, and both gain conditions. Brackets are 95\% seed-bootstrap intervals. Times are means from a separate serial comparison on 24 matched records.}",
        r"\label{tab:main}",r"\begin{tabular}{lcccc}",r"\toprule",
        r"Method & Accuracy (\%) & Delay hit (\%) & MAE (samples) & Time (ms) \\",r"\midrule",
    ]
    for method,label in zip(METHODS,LABELS):
        rows=[r for r in main if r["method"]==method]
        acc=fmt(rows,"acc")
        time=np.mean([r["time_ms"] for r in timing if r["method"]==method])
        lines.append(f"{label} & {acc} & {fmt(rows,'hit')} & {fmt(rows,'mae')} & {time:.0f} \\\\")
    lines.extend([r"\bottomrule",r"\end{tabular}",r"\end{table*}"])
    (tables/"main_results.tex").write_text("\n".join(lines)+"\n")

    metrics={}
    for snr,name in [(-4,"Four"),(-2,"Two")]:
        rows=[r for r in main if r["method"]=="prop" and r["gain"]=="random_phase" and r["snr"]==snr]
        metrics["HitProp"+name]=f"{100*np.mean([r['hit'] for r in rows]):.1f}"
        metrics["AccProp"+name]=f"{np.mean([r['acc'] for r in rows]):.1f}"
    for model,label in [("align_prop","Prop"),("align_tv","TV")]:
        values=[r["acc"] for r in extra if r["method"]==model and r["snr"]==-4]
        metrics["Align"+label+"Four"]=f"{np.mean(values):.1f}"
    for model,label in [("bare","Bare"),("prop","Prop")]:
        values=[r["db"] for r in diag if r["method"]==model and r["snr"]==-4]
        metrics["Pulse"+label+"Four"]=f"{np.median(values):.2f}"
    identity=("seed","gain","snr")
    proposed=indexed([r for r in main if r["method"]=="prop"],identity)
    full=indexed([r for r in main if r["method"]=="full"],identity)
    for metric,title in [("acc","Acc"),("hit","Hit")]:
        factor=100 if metric=="hit" else 1
        rows=[dict(seed=r["seed"], acc=factor*(r[metric]-full[key][metric])) for key,r in proposed.items()]
        mean,low,high=interval(rows,"acc")
        def printable(value):
            return "0.000" if abs(value)<0.0005 else f"{value:+.3f}"
        metrics["FullDiff"+title] = rf"\mbox{{${printable(mean)}$}} (95\% CI ${printable(low)}$ to ${printable(high)}$)"
    (tables/"replay_metrics.tex").write_text("\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k,v in metrics.items())+"\n")

    lines=[]
    for i,panel in enumerate(panels,1):
        accuracy=panel["accuracy_percent"]
        value="" if accuracy is None else f", {accuracy:.2f}\\% accuracy"
        start,peak=panel["receiver_delay"],panel["compression_peak"]
        lines.append(rf"\subfloat[{panel['method']}{value}, $\widehat k={start}$, peak at {peak}.]{{%"
                     "\n"+rf"  \includegraphics[width=.94\textwidth]{{consolidated/validation_receiver_{i}.pdf}}}}")
    (tables/"validation_panels.tex").write_text("\n\\par\n".join(lines)+"\n")
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay",type=Path)
    parser.add_argument("--font-dir",type=Path)
    args=parser.parse_args()
    old=ROOT/"results"/"potts_confirmation"
    main_rows=load_lines(args.replay/"main.jsonl")
    diag=[r for r in main_rows if r["block"]=="compression"]
    main_rows=[r for r in main_rows if r["block"]=="main"]
    extra=load_lines(args.replay/"extra.jsonl")
    segment=load_lines(args.replay/"segments.jsonl")
    verify(main_rows+extra,load_lines(old/"records.jsonl"),("block","seed","gain","snr","hold","fs","method"))
    verify(segment,json.loads((old/"segment_sweep.json").read_text()),("mode","seed","snr","D","fs","method"))
    assert len(diag)==14000
    slicers=load_lines(args.replay/"slicers.jsonl")
    assert len(slicers)==11200
    diag.extend(r for r in slicers if r["block"]=="compression")
    main_rows.extend(r for r in slicers if r["block"]=="slicers")
    indexed(diag,("seed","gain","snr","method"))
    indexed(main_rows,("seed","gain","snr","method"))
    plt.rcParams.update(experiment_style(args.font_dir))
    data=scenario()
    overview(data)
    trellis()
    panels=plot_validation(data,save_experiment,COLORS)
    curves(main_rows,diag,extra,segment)
    timing=json.loads((args.replay/"timing.json").read_text())
    assert len(timing)==144 and len(indexed(timing,("seed","gain","snr","method")))==144
    metrics=write_tables(main_rows,panels,diag,extra,timing)
    export=dict(main_records=len(main_rows),extra_records=len(extra),segment_records=len(segment),
                compression_rows=len(diag),validation_seed=3000000, true_delay=data["k_true"],
                validation_panels=panels, paper_metrics=metrics,
                runtime_ms={method:float(np.mean([r["time_ms"] for r in timing if r["method"]==method])) for method in METHODS})
    audit=args.replay/"audit.json"
    if audit.exists():
        export["replay_audit"]=json.loads(audit.read_text())
    (old/"taes_replay_summary.json").write_text(json.dumps(export,indent=2)+"\n")
    print(json.dumps(export,indent=2))

if __name__=="__main__":
    main()
