"""Paper figures for the validation record and pulse-compression diagnostic."""
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb

from pulse_compression import compression


def align_phase(sequence, truth):
    return max((rotation * sequence for rotation in (1, 1j, -1, -1j)),
               key=lambda candidate: np.count_nonzero(np.abs(candidate - truth) < 1e-3))


def phase_state(values):
    return np.rint(np.angle(values) / (np.pi / 2)).astype(int) % 4


def db_level(values, reference):
    return 20 * np.log10(np.maximum(values / reference, 1e-6))


def plot_validation(data, save, colors):
    y, x, truth, k0 = data["y"], data["x"], data["truth"], int(data["k_true"])
    oracle = compression(y, x, truth)
    reference = oracle[k0]
    oracle_db = db_level(oracle, reference)
    methods = data["methods"]
    outputs = []
    for index, (method, sequence, delay) in enumerate(zip(methods, data["sequences"], data["delays"])):
        phase = align_phase(sequence, truth)
        accuracy = 100 * np.mean(np.abs(phase - truth) < 1e-3)
        curve = compression(y, x, sequence)
        peak = int(curve.argmax())
        curve_db = db_level(curve, reference)
        outputs.append(dict(method=str(method), receiver_delay=int(delay),
                            compression_peak=peak, accuracy_percent=float(accuracy)))
        color = colors[index]
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.12, 1.0 if index == len(methods) - 1 else .66),
                                          gridspec_kw={"width_ratios": [1, 1.05]})
        last = index == len(methods) - 1
        fig.subplots_adjust(left=.069, right=.984, wspace=.21, top=.94, bottom=.38 if last else .09)
        m = np.arange(len(truth))
        left.step(m, phase_state(truth), where="post", color="0.3", lw=1.15, zorder=3)
        left.step(m, phase_state(phase), where="post", color=color, lw=.95, ls="--", zorder=4)
        left.set(xlim=(0, len(m)-1), ylim=(-.3, 3.4), yticks=[0, 1, 2, 3],
                 yticklabels=["1", "$j$", "$-1$", "$-j$"], xticks=[0, 80, 160, 240, 319])
        n = np.arange(curve.size)
        right.plot(n, oracle_db, color=".4", lw=.8)
        right.plot(n, curve_db, color=color, lw=1.05, ls="--")
        right.axvline(k0, color=".38", ls=":", lw=.9)
        right.plot(delay, curve_db[delay], marker="o", mfc="white", mec=color, ms=6.4, linestyle="none", zorder=5)
        right.plot(peak, curve_db[peak], marker="^", color=color, ms=3.6, linestyle="none", zorder=6)
        right.set(xlim=(k0-32, k0+32), ylim=(-28, 8), yticks=[-20, 0],
                  xticks=[k0-32, k0-16, k0, k0+16, k0+32])
        for ax in (left, right):
            ax.tick_params(labelsize=7., pad=1.4, length=2)
        if last:
            left.set(xlabel="Within-pulse sample", ylabel="State")
            right.set(xlabel="Trial delay (samples)", ylabel="Level (dB)")
        else:
            left.tick_params(labelbottom=False)
            right.tick_params(labelbottom=False)
        save(fig, f"validation_receiver_{index+1}", bbox_inches=None)
    return outputs


def _homotopy_snapshots(window, reference, expected_states):
    """Replay the last fixed-gain pass at the selected delay for the EXPP inset."""
    from research.taes_baseline_redesign.fmincon_math import control_path, objective_gradient
    from ris_blind_sync.solver.candidate_search import TAES_FINAL_PRESET
    from ris_blind_sync.solver.core import hard_quantize

    outer = TAES_FINAL_PRESET["ls_outer"]
    inner = TAES_FINAL_PRESET["ls_inner"]
    alpha = TAES_FINAL_PRESET["alpha_tv"]
    path = control_path(window, reference, outer, inner)
    state = path["initial"].copy()
    snapshots = []
    rotate = np.exp(1j*np.pi/4)
    bound = 1/np.sqrt(2)
    for i, (gain, penalties) in enumerate(zip(path["pass_gains"], path["lambda_path"])):
        curvature = abs(gain)**2 * np.max(abs(reference)**2) + 4*alpha + 1e-8
        for j, penalty in enumerate(penalties):
            _, grad = objective_gradient(np.r_[state.real, state.imag], window, reference,
                                         gain, penalty, alpha)
            real, imag = np.split(grad, 2)
            trial = rotate*(state - (real+1j*imag)/(curvature+abs(penalty)+1e-8))
            state = rotate.conjugate()*(np.clip(trial.real,-bound,bound)
                                        + 1j*np.clip(trial.imag,-bound,bound))
            if i == outer-1 and j in (inner//6-1, inner//3-1, inner-1):
                snapshots.append(state.copy())
    np.testing.assert_allclose(state, path["continuous"], atol=1e-10)
    np.testing.assert_array_equal(hard_quantize(state), expected_states)
    return snapshots


def plot_overview(data, save, colors):
    """Illustrate the observation, joint receiver, and readout without case-specific labels."""
    y, x, truth = data["y"], data["x"], data["truth"]
    k0, k = int(data["k_true"]), int(data["delays"][0])
    states = align_phase(data["sequences"][0], truth)
    bare = compression(y, x, 1)
    fitted = compression(y, x, states)
    reference = compression(y, x, truth)[k0]
    ink, muted, teal, orange = "#183749", "#596b77", "#00756d", "#a9532e"
    fig = plt.figure(figsize=(7.28, 3.90))
    page = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(-13, 46))
    page.axis("off")

    def label(xp, yp, text, size=7.8, color=ink, bold=False, ha="left"):
        page.text(xp, yp, text, ha=ha, va="center", fontsize=size, color=color,
                  fontweight="bold" if bold else "normal")

    def arrow(start, end, color=muted):
        page.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>",
                      mutation_scale=8, color=color, linewidth=.85, shrinkA=0, shrinkB=0))

    def tile(points, fill, edge, width=.7):
        page.add_patch(plt.Polygon(points, closed=True, facecolor=fill, edgecolor=edge, lw=width))

    def axes(left, bottom, width, height):
        ax = fig.add_axes([left/100, (bottom+13)/59, width/100, height/59], facecolor="none")
        ax.grid(False)
        ax.tick_params(length=1.6, pad=1, labelsize=7)
        return ax

    for left, right, name in [(1, 22.4, "Modulated echo"), (25, 75, "Joint delay and phase recovery"),
                              (78, 99, "Receiver output")]:
        page.plot([left, right], [45.2, 45.2], color=teal, lw=1.15)
        label(left, 43.2, name, 10.3, bold=True)

    # Parabolic reflector, struts, feed, pedestal and base form the radar symbol.
    axis = np.array([.81, .59])
    span = np.array([-.59, .81])
    vertex = np.array([4.3, 31.8])
    t = np.linspace(-3.5, 3.5, 65)
    rim = vertex + t[:, None]*span + (.15*t**2)[:, None]*axis
    tile(np.vstack([rim, vertex-.62*axis]), "#c7d7de", ink, 1)
    focus = vertex+3.2*axis
    for point in (rim[0], rim[-1]):
        page.plot([point[0],focus[0]], [point[1],focus[1]], color=ink, lw=.7)
    page.plot(*focus, "o", color=teal, ms=2.5)
    tile([(3,27),(4.2,31.4),(4.9,31.1),(5.6,27)],"#a1b8c2",ink)
    page.plot([2,6.8],[26.8,26.8],color=ink,lw=1.5)
    label(4.4,25,"Radar",8.2,bold=True,ha="center")

    u,v=np.array([1.24,.46]),np.array([.13,1.32])
    origin=np.array([17.6,31.1])
    for i in range(5):
        for j in range(4):
            pt=origin+i*u+j*v
            tile([pt,pt+.94*u,pt+.94*u+.94*v,pt+.94*v],
                 ("#bddad6","#448d8a","#276474","#dc995b")[(i+2*j)%4],"white",.3)
    label(20.8,39.8,"RIS",8.5,bold=True,ha="center")
    arrow((8.5,35.1),(17.1,36.4),teal)
    arrow((17.1,32.8),(8.1,32),orange)
    label(12.5,37.6,"LFM",7.2,teal,ha="center")
    label(12.7,29.7,r"$g\,x\,m$",8.1,orange,ha="center")

    label(1.2,21.5,"Bare pulse compression",8.4,orange,bold=True)
    def response(left, bottom, width, height, show_recovered):
        ax=axes(left,bottom,width,height)
        lag=np.arange(bare.size)-k0
        ax.plot(lag,bare/reference,color=orange,lw=.95,ls="--" if show_recovered else "-")
        if show_recovered:
            ax.plot(lag,fitted/reference,color=teal,lw=1.15)
        ax.axvline(0,color=muted,lw=.6,ls=":")
        ax.set(xlim=(-32,32),ylim=(0,1.25),xticks=[0],xticklabels=[r"$k_0$"],yticks=[])
    response(1.9,8.8,19.6,9.9,False)
    label(23.4,29.0,r"$y[n]$",7.2,ink,ha="center")
    arrow((22.0,30.5),(24.7,30.5),ink)

    page.add_patch(Rectangle((25,8.3),50,32.4,fc="#f0f6f5",ec="none"))
    label(26.1,38.3,"Window search",9.5,teal,True)
    win=axes(26.2,28.7,14.4,6.8)
    win.plot(np.arange(len(y)),abs(y),color=muted,lw=.45)
    win.set(xlim=(k-len(x)/2,k+1.5*len(x)),ylim=(0,max(abs(y))*1.12))
    for idx,offset in enumerate([-.27,0,.27]):
        win.add_patch(Rectangle((k+offset*len(x),.05+idx*.18),len(x),
                                max(abs(y))*.84,fc="none",ec=teal,lw=.65))
    win.axis("off")
    label(26.1,25.5,"STCI → gated peak",8)
    label(26.1,21.6,r"Top-$K$ windows",8)
    arrow((40.6,32.2),(43.2,32.2),teal)
    page.plot([42.3,42.3],[17.0,37.8],color="#a9c4bf",lw=.55)
    label(44.1,38.3,"Homotopy EXPP",9.7,teal,True)
    snapshots = _homotopy_snapshots(y[k:k+len(x)], x, data["sequences"][0])
    for i, state in enumerate(snapshots):
        left = 44.2 + 10.2*i
        hull = axes(left, 23.7, 8.6, 12)
        hull.set_aspect("equal")
        hull.fill([1,0,-1,0], [0,1,0,-1], fc="white", ec="#6a9592", lw=.85)
        hull.scatter(state.real, state.imag, s=3 if i < 2 else 14,
                     color=teal, alpha=.55 if i < 2 else 1, linewidths=0, zorder=3)
        hull.set(xlim=(-1.13,1.13), ylim=(-1.13,1.13))
        hull.axis("off")
        if i < 2:
            arrow((left+8.6,29.7),(left+10.05,29.7),orange)
    label(58.5,22.4,r"Increasing $\lambda$ at fixed $g$",8.2,teal,ha="center")
    page.plot([73.1,73.1,45.1],[21.1,18.0,18.0],color=teal,lw=.75)
    arrow((45.1,18.0),(45.1,21.2),teal)
    label(58.5,18.0,"  Refit gain  ",7.8,teal,ha="center")
    page.texts[-1].set_bbox(dict(fc="#f0f6f5",ec="none",pad=.4))
    page.plot([26.2,73.9],[15.4,15.4],color="#a3c1ba",lw=.65)
    label(26.2,12.2,r"Select $\arg\max_k S_{\rm reg}(k)$",8.1,bold=True)
    label(73.8,12.2,r"$\mathcal{O}(KI_O I_L M)$ per round",7.7,teal,ha="right")
    page.plot([72.5,72.5,24.6,24.6],[8.3,5.3,5.3,23.3],color=teal,lw=.8)
    arrow((24.6,23.3),(26,23.3),teal)
    label(52,5.3,r"  Update $(k,\mathbf{m})$  ",7.8,teal,ha="center")
    page.texts[-1].set_bbox(dict(fc="white",ec="none",pad=.4))

    page.add_patch(Rectangle((1,-12.5),98,13.5,fc="#fbf3e8",ec="none"))
    page.plot([74.2,74.2,7],[8.3,2.3,2.3],color=orange,lw=.65)
    arrow((7,2.3),(7,.9),orange)
    label(2.1,-1,"Optional timing CNN",9,orange,True)
    label(6,-10.7,"Dechirped I/Q",7.9,ha="center")
    z=y[k:k+len(x)]*x.conj()
    iq=axes(2.3,-8,7.2,4.8)
    iq.plot(z.real[:45],color=teal,lw=.55)
    iq.plot(z.imag[:45],color=orange,lw=.55)
    iq.axis("off")
    arrow((10.2,-6.2),(13.3,-6.2),orange)
    # Feature-map width decreases with pooling, stack depth increases with channels.
    for i,(cx,w,layers,channels,kernel,pooling) in enumerate([
        (20.7,8.0,2,32,9,"Max pool"),(35.3,6.6,3,64,7,"Max pool"),
        (50.0,5.4,4,128,5,"Adaptive pool")]):
        for layer in range(layers-1,-1,-1):
            xp,yp=cx-w/2+.42*layer,-7.6+.5*layer
            tile([(xp,yp),(xp+w,yp),(xp+w+.45,yp+2.25),(xp+.45,yp+2.25)],
                 "#f3d9b7" if layer else "#fff9ee",orange,.65)
        for dx in np.linspace(.8,w-.55,6):
            page.plot([cx-w/2+dx,cx-w/2+dx+.32],[-7.4,-5.6],color="#b98858",lw=.48)
        label(cx,-2.6,f"Conv {kernel}",7.7,ha="center")
        label(cx,-10.7,f"{channels} ch · {pooling}",7.4,ha="center")
        arrow((cx+w/2+2.2,-6.2),(cx+9.2,-6.2),orange)
    label(65.0,-4.1,"Dense",8.1,bold=True,ha="center")
    label(65.0,-8.4,"Dropout",7.6,ha="center")
    arrow((71.1,-6.2),(74.1,-6.2),orange)
    label(79.9,-4.1,"Offset",8.1,bold=True,ha="center")
    label(79.9,-8.4,r"$\arg\max\ \to\ \widehat{\Delta k}$",7.8,ha="center")
    arrow((85.9,-6.2),(88,-6.2),orange)
    label(93.1,-4.1,"Clip + refit",8.1,bold=True,ha="center")
    label(93.1,-8.4,"LS-EXPP-I",7.6,ha="center")
    page.plot([98.3,99.3,99.3],[-6.2,-6.2,39.1],color=orange,lw=.65)
    arrow((99.3,39.1),(97.7,39.1),orange)

    page.plot([74,76.6,76.6],[11.0,11.0,32.5],color=teal,lw=.8)
    arrow((76.6,32.5),(78.6,32.5),teal)
    label(78.2,38.7,"RIS states · QPSK",8.4,teal,True)
    out=axes(79,29.1,18.9,7.4)
    n=np.arange(len(x))
    out.step(n,phase_state(truth),where="post",lw=.95,color=muted)
    out.step(n,phase_state(states),where="post",lw=.9,ls="--",color=teal)
    out.set(xlim=(0,len(x)-1),ylim=(-.25,3.25),yticks=[],xticks=[])
    label(79,26.9,"True",7.2,muted)
    page.plot([82.7,84.8],[26.9,26.9],color=muted,lw=.85)
    label(86.0,26.9,"Recovered",7.2,teal)
    page.plot([94,97],[26.9,26.9],color=teal,ls="--",lw=.9)
    label(78.0,21.5,"Pulse compression",8.7,teal,True)
    response(79,8.8,18.9,9.9,True)
    page.plot([78.9,81.2],[3.7,3.7],color=teal,lw=1.)
    label(82.0,3.7,"Recovered",7.2)
    page.plot([90.4,92.7],[3.7,3.7],color=orange,ls="--",lw=.9)
    label(93.5,3.7,"Bare",7.2)
    save(fig,"receiver_overview")


def band_color(color):
    # Opaque pale fills keep uncertainty bands vector-based in EPS as well as PDF.
    return .86 + .14 * np.asarray(to_rgb(color))


def comparison_panel(wide=False, *, landscape=False):
    # Companion panels have equal plotting dimensions.
    size = (3.45, 2.25) if wide else (2.65, 1.85)
    margins = dict(left=.18 if wide else .23, right=.975, bottom=.23, top=.96)
    if not landscape:
        size = (3.45, 3.23) if wide else (2.45, 2.26)
        margins = dict(left=.19 if wide else .24, right=.975, bottom=.165, top=.96)
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(**margins)
    return fig, ax


def panel_legend(ax, handles, labels, columns, anchor, fontsize=6.8):
    return ax.legend(handles, labels, loc="lower left", bbox_to_anchor=anchor,
                     ncol=columns, fontsize=fontsize, handlelength=1.15, handletextpad=.25,
                     columnspacing=.42, labelspacing=.12, borderpad=.35, borderaxespad=0,
                     frameon=True, framealpha=1, facecolor="white", edgecolor="#bcbcbc")


def plot_population(save, colors):
    summaries = {}
    with Path("results/tables/pulse_compression_summary.csv").open() as stream:
        for row in csv.DictReader(stream):
            summaries.setdefault(row["method"], {})[int(row["snr_db"])] = row
    styles = {
        "Unmodulated LFM": (".38", "s", ":"),
        "STCI": (colors[5], "P", "--"),
        "STCI + LS": (colors[6], "o", "-."),
        "Proposed": (colors[0], "o", "-"),
        "True sequence": (".26", "x", (0, (6, 2))),
    }
    snr = sorted(summaries["Proposed"])
    for name, metric, ylabel in [
        ("compression_level_snr", "median_db", "True-onset level (dB)"),
        ("compression_peak_hit_snr", "peak_hit_percent", "Compression peak hit (%)"),
    ]:
        fig, ax = comparison_panel()
        for method, (color, marker, line) in styles.items():
            rows = [summaries[method][s] for s in snr]
            vals = [float(row[metric]) for row in rows]
            if metric == "median_db" and method == "Proposed":
                ax.fill_between(snr, [float(row["q25_db"]) for row in rows],
                                [float(row["q75_db"]) for row in rows], color=band_color(color), linewidth=0)
            ax.plot(snr, vals, color=color, marker=marker, linestyle=line,
                    markerfacecolor="none" if method == "STCI + LS" else color,
                    markersize=5.1 if method == "STCI + LS" else 3.4, label=method)
        ax.set(xlabel="SNR (dB)", ylabel=ylabel, xticks=snr)
        handles, labels = ax.get_legend_handles_labels()
        labels = [{"Unmodulated LFM": "Bare LFM", "True sequence": "True states"}.get(label, label)
                  for label in labels]
        anchor = (.643, .213) if metric == "median_db" else (.479, .556)
        panel_legend(ax, handles, labels, 1, anchor, fontsize=6.5)
        save(fig, name, bbox_inches=None)
