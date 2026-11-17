"""Stage 3A figures: every curve is read from ``stage3a_results.json``.

Run from the repository root::

    python research/joint_w_m_optimization/stage3a_figures.py
    python research/joint_w_m_optimization/stage3a_figures.py --only recall_at_k

Nothing here re-simulates a record or re-runs a solver.  Section 8 asks for real
experimental figures embedded in the report, and the only way a figure can be
guaranteed to agree with the tables in ``STAGE3A_REPORT.md`` is for both to be
projections of the same artefact written by one run of ``stage3a_benchmark``.
A figure that quietly recomputed its own numbers could drift from the report and
nobody would notice, because the two would never be diffed against each other.

Two conventions follow from that and are enforced throughout:

* **Missing data stays visibly missing.**  A method that is absent from a cell,
  or a metric the aggregation deliberately omitted, yields ``None`` and is
  skipped -- never plotted as zero.  Zero and absent mean different things: for
  a hit rate, zero is the worst possible result, whereas absent means the run
  did not produce one.
* **Uncertainty is drawn, not captioned.**  Section 6 requires intervals for
  important metrics, so every curve over records carries its bootstrap interval
  as a shaded band.  A mean without its band invites reading noise as an
  ordering between methods.

Each figure is named after the question it answers rather than after the metric
it draws, because several figures combine metrics (cost against accuracy, for
instance) and the section of the task they serve is what a reader looks for.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless: figures are files, never windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "stage3a_results.json"
DEFAULT_FIGURES = HERE / "figures"

#: The exact full-window ML scan is the reference of section 2, not a competitor
#: to be beaten, so it is drawn last and in a neutral colour: the eye should read
#: every other curve *relative* to it.
REFERENCE = "exact_ml_full_window"

#: Plot order for the four section 4.1 baselines plus the two auxiliary
#: production solvers.  Ordered from the reference downwards so the legend reads
#: as a ranking by construction rather than by outcome.
BASELINE_ORDER = (
    REFERENCE,
    "topk_candidate_search",
    "expp_1d",
    "stci_ls_expp",
    "stci_direct",
    "direct_search",
)

#: Short legend labels.  The full method names are the keys of the results file
#: and are too long for a legend; the mapping is kept here, in one place, so a
#: label cannot disagree between two figures.
LABELS = {
    REFERENCE: "Exact full-window ML (reference)",
    "topk_candidate_search": "Top-K candidate search",
    "expp_1d": "1D-EXPP",
    "stci_ls_expp": "STCI + LS-EXPP-I",
    "stci_direct": "STCI + direct demod",
    "direct_search": "Direct correlation search",
    "mh_B1_branch_and_bound": "B1 branch-and-bound (proved bound)",
}

#: The three coarse scores of strategy A, in the order they are introduced in
#: section 5.  ``matched_filter`` is the naive one, ``block_energy`` is the one
#: that turns out to be exactly proportional to a proved upper bound.
COARSE_MODES = ("matched_filter", "stci", "block_energy")

#: Strategies compared in the Recall@K figures, as (legend label, name template).
#: ``{K}`` is substituted; B1 has no K because it prunes to whatever the bound
#: leaves, which is the point of drawing it as a horizontal line.
MH_SERIES = (
    ("A / matched filter", "mh_A_matched_filter_K{K}"),
    ("A / STCI", "mh_A_stci_K{K}"),
    ("A / block energy", "mh_A_block_energy_K{K}"),
    ("B / subset bound", "mh_B_subset_bound_K{K}"),
    ("C / sequential", "mh_C_sequential_K{K}"),
)

GAIN_MODELS = ("complex", "positive_real")
GAIN_LABELS = {"complex": "complex gain", "positive_real": "positive-real gain"}


# ----------------------------------------------------------------------
# Reading the results artefact
# ----------------------------------------------------------------------
class Results:
    """Read-only view over the benchmark JSON, indexed the way figures need.

    Cells are looked up by their four physical coordinates rather than by
    enumeration order, so adding a configuration to a later run cannot silently
    change which cell a figure draws.
    """

    def __init__(self, payload: dict):
        self.payload = payload
        self.cells: list[dict] = list(payload.get("cells", []))
        self.configs: dict = dict(payload.get("configs", {}))
        self.protocol: dict = dict(payload.get("protocol", {}))
        self.catalogue: dict = dict(payload.get("method_catalogue", {}))
        self.complexity: dict = dict(payload.get("complexity_families", {}))
        self.peak_memory: dict = dict(payload.get("peak_memory", {}))
        self.by_key: dict[tuple, dict] = {
            (c["config"], c["delay_mode"], c["gain_model"], float(c["snr_db"])): c
            for c in self.cells
        }
        if not self.cells:
            raise ValueError("results file contains no cells; nothing to plot")

    # -- coordinates ---------------------------------------------------
    @property
    def snrs(self) -> list[float]:
        """SNR grid actually present, ascending (never the protocol's wish list)."""
        return sorted({float(c["snr_db"]) for c in self.cells})

    @property
    def config_names(self) -> list[str]:
        """Configuration names in results order, deduplicated."""
        seen: list[str] = []
        for cell in self.cells:
            if cell["config"] not in seen:
                seen.append(cell["config"])
        return seen

    def delay_modes(self, config: str) -> list[str]:
        return sorted({c["delay_mode"] for c in self.cells if c["config"] == config})

    def cell(self, config: str, delay_mode: str, gain_model: str,
             snr_db: float) -> Optional[dict]:
        return self.by_key.get((config, delay_mode, gain_model, float(snr_db)))

    # -- metrics -------------------------------------------------------
    @staticmethod
    def method_agg(cell: Optional[dict], method: str) -> Optional[dict]:
        """Aggregate block for one method, from either of the two sections."""
        if cell is None:
            return None
        for section in ("baselines", "multihypothesis"):
            block = cell.get(section) or {}
            if method in block:
                return block[method]
        return None

    @classmethod
    def metric(cls, cell: Optional[dict], method: str, name: str,
               field: str = "mean") -> Optional[float]:
        """One number, or ``None`` when the run genuinely did not produce it.

        Mean-only metrics are stored as bare floats and counters/CI metrics as
        dicts; a figure should not have to know which, and asking for a
        percentile of a mean-only metric is a caller error worth surfacing.
        """
        agg = cls.method_agg(cell, method)
        if agg is None:
            return None
        value = agg.get(name)
        if value is None:
            return None
        if isinstance(value, dict):
            out = value.get(field)
            return None if out is None else float(out)
        return float(value) if field == "mean" else None

    def series(self, config: str, delay_mode: str, gain_model: str, method: str,
               metric: str, field: str = "mean",
               snrs: Optional[Sequence[float]] = None) -> tuple[np.ndarray, ...]:
        """``(snr, value, lo, hi)`` over the SNR grid, gaps left as NaN.

        NaN rather than deletion: a line plot connects across a NaN gap only if
        the caller asks, so a missing SNR shows up as a visible break instead of
        implying a trend through data that does not exist.  Bounds are NaN when
        the metric carries no bootstrap interval (mean-only metrics), and the
        caller is expected not to shade in that case.
        """
        grid = [float(s) for s in (snrs if snrs is not None else self.snrs)]
        vals, los, his = [], [], []
        for snr in grid:
            cell = self.cell(config, delay_mode, gain_model, snr)
            v = self.metric(cell, method, metric, field)
            lo = self.metric(cell, method, metric, "ci_lo")
            hi = self.metric(cell, method, metric, "ci_hi")
            vals.append(np.nan if v is None else v)
            los.append(np.nan if lo is None else lo)
            his.append(np.nan if hi is None else hi)
        return (np.asarray(grid), np.asarray(vals, dtype=float),
                np.asarray(los, dtype=float), np.asarray(his, dtype=float))

    def methods_in(self, cell: Optional[dict]) -> list[str]:
        if cell is None:
            return []
        return list((cell.get("baselines") or {})) + list((cell.get("multihypothesis") or {}))


def load_results(path: Path) -> Results:
    if not path.is_file():
        raise SystemExit(
            f"no results at {path}\n"
            "Figures are projections of a completed run; generate it first with\n"
            "  python -m research.joint_w_m_optimization.stage3a_benchmark")
    with path.open("r", encoding="utf-8") as handle:
        return Results(json.load(handle))


def _geometry_label(res: Results, name: str) -> str:
    """``B=.., M=.., L=..`` for one configuration's x-axis category.

    Uses the same ``--`` marker as :data:`stage3a_report.MISSING`: an absent
    geometry has to read as "not recorded", never as a literal ``None`` that a
    reader could mistake for a measured value.  A mid-run checkpoint carries
    cells but no configuration metadata, so this path is reachable in practice.
    """
    derived = (res.configs.get(name) or {}).get("derived", {})
    return ", ".join(f"${k}$={'--' if derived.get(k) is None else derived.get(k)}"
                     for k in ("B", "M", "L"))


def describe_config(res: Results, name: str) -> str:
    """One-line physical description used in figure titles."""
    derived = (res.configs.get(name) or {}).get("derived", {})
    inputs = (res.configs.get(name) or {}).get("inputs", {})
    if not derived:
        return name
    tp_us = float(inputs.get("pulse_duration_s", 0.0)) * 1e6
    fs_mhz = float(inputs.get("fs_hz", 0.0)) / 1e6
    bw_mhz = float(inputs.get("bandwidth_hz", 0.0)) / 1e6
    return (f"{name}: $T_p$={tp_us:g} us, $B$={bw_mhz:g} MHz, $f_s$={fs_mhz:g} MHz, "
            f"M={derived.get('M')}, L={derived.get('L')}, {derived.get('B')} blocks")


# ----------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------
def apply_style() -> None:
    """Compact, greyscale-legible defaults shared by every figure."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.3,
        "lines.markersize": 4.0,
        "legend.fontsize": 7.5,
        "legend.framealpha": 0.85,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


#: Distinct colours cycled per method.  The reference is drawn black and last so
#: that it is identifiable without a colour key.
PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
           "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22")


def _colour(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def _band(ax, x: np.ndarray, lo: np.ndarray, hi: np.ndarray, colour: str) -> None:
    """Shade a bootstrap interval when one exists; do nothing when it does not."""
    if not np.any(np.isfinite(lo)) or not np.any(np.isfinite(hi)):
        return
    ax.fill_between(x, np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0),
                    color=colour, alpha=0.14, linewidth=0.0)


def _clip01(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 1.0)


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# Section 4.2: accuracy against SNR
# ----------------------------------------------------------------------
def fig_hit_rate_vs_snr(res: Results, out: Path, config: str = "production",
                        delay_mode: str = "range") -> Optional[Path]:
    """Delay exact hit rate against SNR, the two gain models kept apart.

    Section 4.2 requires the hit rate *and* section 6 requires the gain models
    to be reported separately, so they are two panels rather than two colours:
    a positive-real gain removes a degree of freedom the estimator has to fit,
    and mixing the two would make every method look better than it is under the
    model that actually matters for the production solver.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    drawn = False
    for ax, gain_model in zip(axes, GAIN_MODELS):
        methods = [m for m in BASELINE_ORDER
                   if res.method_agg(res.cell(config, delay_mode, gain_model,
                                              res.snrs[0]), m)]
        for i, method in enumerate(methods):
            x, y, lo, hi = res.series(config, delay_mode, gain_model, method,
                                      "delay_hit")
            if not np.any(np.isfinite(y)):
                continue
            drawn = True
            colour = "black" if method == REFERENCE else _colour(i)
            if method != REFERENCE:
                _band(ax, x, lo, hi, colour)
            ax.plot(x, _clip01(y), color=colour, marker="o", markersize=3.2,
                    linestyle="-" if method == REFERENCE else "--",
                    linewidth=1.8 if method == REFERENCE else 1.2,
                    label=LABELS.get(method, method), zorder=5 if
                    method == REFERENCE else 3)
        b1 = res.cell(config, delay_mode, gain_model, 4.0)
        if res.method_agg(b1, "mh_B1_branch_and_bound"):
            x, y, lo, hi = res.series(config, delay_mode, gain_model,
                                      "mh_B1_branch_and_bound", "delay_hit")
            ax.plot(x, _clip01(y), color="#2ca02c", marker="^", markersize=4.0,
                    linestyle=":", linewidth=1.4,
                    label=LABELS["mh_B1_branch_and_bound"])
            drawn = True
        ax.set_title(f"{GAIN_LABELS[gain_model]}", fontsize=9.0)
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks(res.snrs)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Delay exact hit rate")
    if not drawn:
        plt.close(fig)
        return None
    axes[0].legend(loc="lower right", ncol=1)
    fig.suptitle(describe_config(res, config) + f"   [{delay_mode} delay]",
                 fontsize=8.5, y=1.06)
    return _save(fig, out, "hit_rate_vs_snr")


def fig_joint_success_vs_snr(res: Results, out: Path, config: str = "production",
                             delay_mode: str = "range") -> Optional[Path]:
    """Joint success (delay *and* every block symbol) against SNR.

    This is the strictest of the section 4.2 rates: a method can hit the delay
    and still lose on symbols, so the gap between this figure and the hit-rate
    figure is exactly the demodulation cost of each method, and it differs
    sharply between the fourth-power phase trick and an exact QPSK solve.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    drawn = False
    for ax, gain_model in zip(axes, GAIN_MODELS):
        for i, method in enumerate(BASELINE_ORDER):
            x, y, lo, hi = res.series(config, delay_mode, gain_model, method,
                                      "joint_success")
            if not np.any(np.isfinite(y)):
                continue
            drawn = True
            colour = "black" if method == REFERENCE else _colour(i)
            if method != REFERENCE:
                _band(ax, x, lo, hi, colour)
            ax.plot(x, _clip01(y), color=colour, marker="o", markersize=3.2,
                    linestyle="-" if method == REFERENCE else "--",
                    linewidth=1.8 if method == REFERENCE else 1.2,
                    label=LABELS.get(method, method),
                    zorder=5 if method == REFERENCE else 3)
        ax.set_title(GAIN_LABELS[gain_model], fontsize=9.0)
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks(res.snrs)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Joint success rate")
    if not drawn:
        plt.close(fig)
        return None
    axes[0].legend(loc="lower right")
    fig.suptitle(describe_config(res, config) + f"   [{delay_mode} delay]",
                 fontsize=8.5, y=1.06)
    return _save(fig, out, "joint_success_vs_snr")


def fig_gain_nmse_vs_snr(res: Results, out: Path, config: str = "production",
                         delay_mode: str = "range") -> Optional[Path]:
    """Gain NMSE against SNR, with the theoretical ``1/SNR`` slope for scale.

    The reference line is not a fit: with ``sigma = 1`` fixed by the protocol and
    the signal energy fixed by the configuration, the gain error of a correct
    window estimate scales as ``sigma^2 / (E_x |g|^2)``, i.e. one decade down per
    decade of SNR.  It is anchored at the highest SNR of the reference method and
    drawn backwards, so a method that tracks it is noise-limited and a method
    that flattens out has hit a bias -- which is what a wrong window does.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    snrs = np.asarray(res.snrs, dtype=float)
    drawn = False
    for ax, gain_model in zip(axes, GAIN_MODELS):
        anchor = res.metric(res.cell(config, delay_mode, gain_model, snrs.max()),
                            REFERENCE, "gain_nmse")
        if anchor:
            ref_line = anchor * 10.0 ** (-(snrs - snrs.max()) / 10.0)
            ax.semilogy(snrs, ref_line, color="0.55", linestyle="-.", linewidth=1.0,
                        label=r"$\propto \sigma^2/(E_x|g|^2)$ (slope only)")
        for i, method in enumerate(BASELINE_ORDER):
            x, y, _, _ = res.series(config, delay_mode, gain_model, method,
                                    "gain_nmse")
            finite = np.isfinite(y) & (y > 0)
            if not np.any(finite):
                continue
            drawn = True
            colour = "black" if method == REFERENCE else _colour(i)
            ax.semilogy(x[finite], y[finite], color=colour, marker="o",
                        markersize=3.2,
                        linestyle="-" if method == REFERENCE else "--",
                        linewidth=1.8 if method == REFERENCE else 1.2,
                        label=LABELS.get(method, method),
                        zorder=5 if method == REFERENCE else 3)
        ax.set_title(GAIN_LABELS[gain_model], fontsize=9.0)
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks(snrs)
    axes[0].set_ylabel("Gain NMSE")
    if not drawn:
        plt.close(fig)
        return None
    axes[1].legend(loc="upper right", ncol=1)
    fig.suptitle(describe_config(res, config) + f"   [{delay_mode} delay]",
                 fontsize=8.5, y=1.06)
    return _save(fig, out, "gain_nmse_vs_snr")


def fig_delay_error_distribution(res: Results, out: Path, config: str = "production",
                                 gain_model: str = "complex",
                                 snr_db: float = 0.0) -> Optional[Path]:
    """Delay error histograms: the distribution section 4.2 asks for, not its mean.

    Drawn at a low SNR on purpose.  At 20 dB every competent method collapses
    onto zero error and the histograms carry no information; the interesting
    structure -- how far a method lands when it misses, and whether it misses
    symmetrically -- only appears where methods actually fail.
    """
    delay_mode = "range" if res.cell(config, "range", gain_model, snr_db) else "uniform"
    cell = res.cell(config, delay_mode, gain_model, snr_db)
    if cell is None:
        return None
    methods = [m for m in (REFERENCE, "topk_candidate_search", "expp_1d",
                           "direct_search", "mh_B1_branch_and_bound")
               if res.method_agg(cell, m)]
    if len(methods) < 2:
        return None
    # Bin edges shared by every method, so a taller bar really means more mass
    # and not a wider bin.
    limits = []
    hists = {}
    for method in methods:
        agg = res.method_agg(cell, method) or {}
        hist = {int(k): float(v) for k, v in (agg.get("delay_error_histogram") or {}).items()}
        if not hist:
            continue
        hists[method] = hist
        limits.extend(hist)
    if len(hists) < 2:
        return None
    lo, hi = min(limits) - 1, max(limits) + 1
    edges = np.arange(lo, hi + 1) - 0.5
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    total = max(sum(h.values()) for h in hists.values())
    for i, (method, hist) in enumerate(hists.items()):
        keys = np.asarray(sorted(hist), dtype=float)
        counts = np.asarray([hist[k] for k in sorted(hist)], dtype=float) / total
        colour = "black" if method == REFERENCE else _colour(i)
        ax.step(keys, counts, where="mid", color=colour, linewidth=1.4,
                label=LABELS.get(method, method),
                alpha=1.0 if method == REFERENCE else 0.85)
        ax.vlines(keys, 0, counts, color=colour, linewidth=2.6,
                  alpha=0.55 if method == REFERENCE else 0.35)
    ax.set_yscale("log")
    ax.set_ylim(0.4 / total, 2.0)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel("Delay error $\\hat{k} - k_{\\mathrm{true}}$ (samples)")
    ax.set_ylabel("Fraction of records (log)")
    ax.set_title(f"{describe_config(res, config)}   [{delay_mode} delay, "
                 f"{GAIN_LABELS[gain_model]}, {snr_db:g} dB, "
                 f"{cell.get('n_records')} records]")
    ax.legend(loc="upper right", ncol=2)
    ax.grid(which="minor", visible=False)
    return _save(fig, out, "delay_error_distribution")


# ----------------------------------------------------------------------
# Section 5.1: Recall@K and what the bounds buy
# ----------------------------------------------------------------------
def fig_recall_at_k(res: Results, out: Path, config: str = "production",
                    delay_mode: str = "range",
                    snr_subset: Sequence[float] = (-4.0, 4.0, 20.0)) -> Optional[Path]:
    """Candidate Recall@K against K, per gain model and per SNR.

    Recall is measured against the *global optimum of the exact scan*, not
    against the true delay, because section 5 asks how closely a cheap candidate
    set can approach the exact algorithm; the recall against the true delay is in
    the results file and differs from this one exactly where the exact algorithm
    itself is wrong.  The B1 branch-and-bound has no K -- it solves whatever the
    proved bound leaves -- so it is the horizontal line the others have to reach.
    """
    ks = [int(k) for k in res.protocol.get("candidate_K_actual", [])]
    snrs = [float(s) for s in snr_subset
            if float(s) in {float(c["snr_db"]) for c in res.cells}]
    if not ks or not snrs:
        return None
    fig, axes = plt.subplots(len(GAIN_MODELS), len(snrs),
                             figsize=(3.05 * len(snrs), 2.5 * len(GAIN_MODELS)),
                             sharex=True, squeeze=False)
    drawn = False
    for row, gain_model in enumerate(GAIN_MODELS):
        for col, snr in enumerate(snrs):
            ax = axes[row][col]
            cell = res.cell(config, delay_mode, gain_model, snr)
            for i, (label, template) in enumerate(MH_SERIES):
                xs, ys, los, his = [], [], [], []
                for K in ks:
                    name = template.format(K=K)
                    v = res.metric(cell, name, "recalled_global_optimum")
                    lo = res.metric(cell, name, "recalled_global_optimum", "ci_lo")
                    hi = res.metric(cell, name, "recalled_global_optimum", "ci_hi")
                    if v is None:
                        continue
                    xs.append(K)
                    ys.append(v)
                    los.append(np.nan if lo is None else lo)
                    his.append(np.nan if hi is None else hi)
                if not xs:
                    continue
                drawn = True
                xs_a = np.asarray(xs, dtype=float)
                ys_a = np.asarray(ys, dtype=float)
                _band(ax, xs_a, np.asarray(los, dtype=float),
                      np.asarray(his, dtype=float), _colour(i))
                ax.plot(xs_a, _clip01(ys_a), color=_colour(i), marker="o",
                        markersize=3.2, linewidth=1.2, label=label)
            b1 = res.metric(cell, "mh_B1_branch_and_bound", "recalled_global_optimum")
            if b1 is not None:
                ax.axhline(b1, color="#2ca02c", linestyle=":", linewidth=1.5,
                           label="B1 branch-and-bound")
                drawn = True
            exact = res.metric(cell, REFERENCE, "delay_hit")
            if exact is not None:
                ax.axhline(1.0, color="black", linestyle="-", linewidth=0.7, alpha=0.35)
            ax.set_xscale("log", base=2)
            ax.set_xticks(ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.set_ylim(-0.03, 1.06)
            ax.set_title(f"{GAIN_LABELS[gain_model]}, {snr:g} dB", fontsize=8.5)
            if col == 0:
                ax.set_ylabel("Recall@K of the exact global optimum")
            if row == len(GAIN_MODELS) - 1:
                ax.set_xlabel("candidate budget $K$")
    if not drawn:
        plt.close(fig)
        return None
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(handles)),
               bbox_to_anchor=(0.5, -0.045))
    fig.suptitle(describe_config(res, config) + f"   [{delay_mode} delay]",
                 fontsize=8.5, y=1.03)
    fig.tight_layout()
    return _save(fig, out, "recall_at_k")


def fig_pruning_and_recall(res: Results, out: Path) -> Optional[Path]:
    """What the proved bound actually buys, per configuration and gain model.

    Two quantities that must be read together: the fraction of windows B1 still
    had to solve exactly, and whether the answer survived the pruning.  A tiny
    solve fraction is only interesting because recall stays at 1 -- pruning that
    lost the optimum would be cheap and wrong, and section 7 asks for the
    distinction between a global optimum and a candidate-set optimum to be kept
    visible rather than asserted.
    """
    # Configuration list taken from the protocol, intersected with what ran, so
    # a figure cannot silently drop a configuration that the run did cover.
    wanted = list(res.protocol.get("multihypothesis_configs", []))
    configs = [c for c in wanted if c in res.config_names] or res.config_names
    rows = []
    for config in configs:
        for delay_mode in res.delay_modes(config):
            for gain_model in GAIN_MODELS:
                for snr in res.snrs:
                    cell = res.cell(config, delay_mode, gain_model, snr)
                    frac = res.metric(cell, "mh_B1_branch_and_bound",
                                      "exact_solve_fraction")
                    recall = res.metric(cell, "mh_B1_branch_and_bound",
                                        "recalled_global_optimum")
                    if frac is None or recall is None:
                        continue
                    rows.append((config, gain_model, snr, frac, recall))
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    markers = {"complex": "o", "positive_real": "s"}
    for ax, (index, label, logscale) in zip(axes, (
            (3, "Fraction of the $L$ windows solved exactly", True),
            (4, "Recall@pruned-set of the exact global optimum", False))):
        for i, config in enumerate(configs):
            for gain_model in GAIN_MODELS:
                sel = [r for r in rows if r[0] == config and r[1] == gain_model]
                if not sel:
                    continue
                snrs = np.asarray([r[2] for r in sel], dtype=float)
                vals = np.asarray([r[index] for r in sel], dtype=float)
                colour = _colour(i)
                ax.plot(snrs, vals, color=colour, marker=markers[gain_model],
                        markersize=3.6, linewidth=1.1,
                        linestyle="-" if gain_model == "complex" else "--",
                        label=f"{config}, {GAIN_LABELS[gain_model]}")
        if logscale:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0.9, 1.005)
            ax.axhline(1.0, color="black", linewidth=0.7, alpha=0.35)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(label)
        ax.set_title("exact solve fraction" if logscale else "recall after pruning",
                     fontsize=9.0)
    axes[0].legend(loc="upper right", ncol=1, fontsize=6.5)
    fig.suptitle("B1 branch-and-bound: cost saved and answer kept "
                 "(bound B1, $U_1 = (\\sum_r |c_{k,r}|)^2/E_x$)", fontsize=8.5, y=1.06)
    fig.tight_layout()
    return _save(fig, out, "pruning_and_recall")


# ----------------------------------------------------------------------
# Section 7: cost, window budgets, memory
# ----------------------------------------------------------------------
def _methods_of_cell(res: Results, cell: Optional[dict]) -> list[str]:
    """Every method present in a cell, reference first then families in order."""
    if cell is None:
        return []
    names = list((cell.get("baselines") or {})) + list((cell.get("multihypothesis") or {}))
    ordered = [m for m in BASELINE_ORDER if m in names]
    ordered += ["mh_B1_branch_and_bound"] if "mh_B1_branch_and_bound" in names else []
    ordered += [m for m in names if m not in ordered]
    return ordered


def fig_cost_vs_accuracy(res: Results, out: Path, config: str = "production",
                         delay_mode: str = "range", gain_model: str = "complex",
                         snr_db: float = 4.0) -> Optional[Path]:
    """Cost against accuracy in one picture: the question of section 2.

    Marker area encodes the number of windows solved *exactly* (an expensive
    QPSK solve each), while the horizontal axis is measured wall-clock time, so
    a point low-left with a small marker is a genuinely cheaper answer rather
    than one that moved its work into a shared precomputation.  The reference is
    drawn as a crosshair: section 2 forbids treating it as a competitor to beat,
    and the figure is about which methods sit close to it for less.
    """
    cell = res.cell(config, delay_mode, gain_model, snr_db)
    methods = _methods_of_cell(res, cell)
    if not methods:
        return None
    pts = []
    for method in methods:
        t = res.metric(cell, method, "runtime_s")
        acc = res.metric(cell, method, "joint_success")
        if t is None or acc is None or t <= 0:
            continue
        solved = res.metric(cell, method, "n_windows_exact_solved") or 0.0
        pts.append((method, float(t), float(acc), float(solved)))
    if len(pts) < 3:
        return None
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for method, t, acc, solved in pts:
        if method == REFERENCE:
            continue
        is_mh = method.startswith("mh_")
        colour = "#2ca02c" if is_mh else "#1f77b4"
        size = 14.0 + 26.0 * np.log1p(max(solved, 0.0))
        ax.scatter([t], [acc], s=size, color=colour, alpha=0.62,
                   edgecolors="0.25", linewidths=0.4, zorder=3)
    ref = next((p for p in pts if p[0] == REFERENCE), None)
    if ref is not None:
        ax.axvline(ref[1], color="black", linestyle="-", linewidth=1.0, alpha=0.55)
        ax.axhline(ref[2], color="black", linestyle="-", linewidth=1.0, alpha=0.55)
        ax.scatter([ref[1]], [ref[2]], s=95, marker="s", facecolors="none",
                   edgecolors="black", linewidths=1.6, zorder=6,
                   label="Exact full-window ML (reference)")
        ax.annotate("reference", (ref[1], ref[2]), textcoords="offset points",
                    xytext=(6, -11), fontsize=7.0)
    for method, t, acc, _ in pts:
        if method in (REFERENCE, "topk_candidate_search", "direct_search",
                      "mh_B1_branch_and_bound", "mh_A_block_energy_K1",
                      "mh_A_block_energy_K16", "mh_C_sequential_K1"):
            ax.annotate(method, (t, acc), textcoords="offset points",
                        xytext=(5, 4), fontsize=6.2, color="0.25")
    ax.set_xscale("log")
    ax.set_xlabel("Runtime per record (s, log scale)")
    ax.set_ylabel("Joint success rate")
    ax.set_ylim(-0.04, 1.06)
    ax.set_title(f"{describe_config(res, config)}\n[{delay_mode} delay, "
                 f"{GAIN_LABELS[gain_model]}, {snr_db:g} dB]; marker area "
                 r"$\propto \log(1 +$ windows solved exactly$)$", fontsize=8.5)
    ax.legend(loc="lower left")
    return _save(fig, out, "cost_vs_accuracy")


def fig_window_budget(res: Results, out: Path, config: str = "production",
                      delay_mode: str = "range", gain_model: str = "complex",
                      snr_db: float = 4.0) -> Optional[Path]:
    """Windows scored against windows solved exactly, per method.

    Section 7 requires the actual number of window hypotheses evaluated, and the
    two counts answer different questions: scoring a window is an ``O(M)``
    correlation, solving one exactly is a QPSK optimisation.  A method can score
    all ``L`` windows and still be cheap, so reporting either count alone would
    misstate its cost.  ``L`` is drawn as the vertical line no method may exceed.
    """
    cell = res.cell(config, delay_mode, gain_model, snr_db)
    methods = _methods_of_cell(res, cell)
    rows = []
    for method in methods:
        scored = res.metric(cell, method, "n_windows_scored")
        solved = res.metric(cell, method, "n_windows_exact_solved")
        demod = res.metric(cell, method, "n_windows_demodulated")
        if scored is None and solved is None:
            continue
        rows.append((method, scored or 0.0, solved or 0.0, demod))
    if not rows:
        return None
    L = float(cell.get("L", 0) or 0)
    fig, ax = plt.subplots(figsize=(7.2, 0.30 * len(rows) + 1.9))
    ypos = np.arange(len(rows))[::-1]
    height = 0.36
    ax.barh(ypos + height / 2, [r[1] for r in rows], height=height,
            color="#1f77b4", alpha=0.8, label="windows scored (cheap)")
    ax.barh(ypos - height / 2, [max(r[2], 0.5) for r in rows], height=height,
            color="#d62728", alpha=0.85, label="windows solved exactly (QPSK)")
    if L > 0:
        ax.axvline(L, color="black", linestyle="--", linewidth=1.1,
                   label=f"$L = {int(L)}$ legal windows")
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.6)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("Number of windows (symlog)")
    ax.set_title(f"{describe_config(res, config)}   [{delay_mode} delay, "
                 f"{GAIN_LABELS[gain_model]}, {snr_db:g} dB]", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=7.0)
    ax.grid(axis="y", visible=False)
    return _save(fig, out, "window_budget")


def fig_runtime_percentiles(res: Results, out: Path, config: str = "production",
                            delay_mode: str = "range") -> Optional[Path]:
    """Runtime mean with P50/P95, the percentiles section 4.2 names explicitly.

    A mean alone would hide the difference between a method with a fixed budget
    and one whose cost depends on the data -- the sequential strategy refines
    around whatever it found, so its tail is where that shows up.  Bars are the
    mean, the whisker-like markers are P50 and P95 of the same records.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    drawn = False
    for ax, gain_model in zip(axes, GAIN_MODELS):
        cell = res.cell(config, delay_mode, gain_model, 4.0)
        methods = [m for m in _methods_of_cell(res, cell)
                   if res.metric(cell, m, "runtime_s", "p95") is not None]
        if not methods:
            continue
        drawn = True
        ypos = np.arange(len(methods))[::-1]
        means = np.asarray([res.metric(cell, m, "runtime_s") or np.nan for m in methods])
        p50 = np.asarray([res.metric(cell, m, "runtime_s", "p50") or np.nan
                          for m in methods])
        p95 = np.asarray([res.metric(cell, m, "runtime_s", "p95") or np.nan
                          for m in methods])
        colours = ["black" if m == REFERENCE else
                   ("#2ca02c" if m.startswith("mh_") else "#1f77b4") for m in methods]
        ax.barh(ypos, means, color=colours, alpha=0.55, height=0.62, label="mean")
        ax.scatter(p50, ypos, marker="|", s=42, color="0.15", zorder=4, label="P50")
        ax.scatter(p95, ypos, marker="|", s=78, color="#d62728", zorder=4, label="P95")
        ax.set_yticks(ypos)
        ax.set_yticklabels(methods, fontsize=6.0)
        ax.set_xscale("log")
        ax.set_xlabel("Runtime per record (s, log)")
        ax.set_title(GAIN_LABELS[gain_model], fontsize=9.0)
        ax.grid(axis="y", visible=False)
    if not drawn:
        plt.close(fig)
        return None
    axes[0].legend(loc="lower right", fontsize=7.0)
    fig.suptitle(describe_config(res, config) + f"   [{delay_mode} delay, 4 dB]",
                 fontsize=8.5, y=1.05)
    fig.tight_layout()
    return _save(fig, out, "runtime_percentiles")


def fig_peak_memory(res: Results, out: Path) -> Optional[Path]:
    """Peak memory attributable to the algorithm, per phase and configuration.

    Each bar is measured in its own fresh subprocess and the interpreter-plus-
    imports floor is subtracted, so what is drawn is the memory the algorithm
    allocates rather than the memory Python happens to occupy.  The
    ``L * M * itemsize`` sliding-window matrix is drawn alongside because it is
    the term that decides the scaling, and it is shared by every method that
    scans all windows.
    """
    probe = res.peak_memory or {}
    cells = probe.get("cells") or {}
    if not cells:
        return None
    keys = sorted(cells)
    phases = ("baselines", "multihypothesis")
    rows = []
    for key in keys:
        entry = cells[key]
        for phase in phases:
            item = entry.get(phase) or {}
            if not item.get("available"):
                continue
            rows.append((key, phase, float(item.get("attributable_mib") or 0.0),
                         float(item.get("windows_matrix_mib") or 0.0)))
    if not rows:
        return None
    labels, heights, matrices, colours = [], [], [], []
    for key, phase, attrib, matrix in rows:
        labels.append(f"{key}\n{phase}")
        heights.append(attrib)
        matrices.append(matrix)
        colours.append("#1f77b4" if phase == "baselines" else "#2ca02c")
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    xpos = np.arange(len(rows))
    ax.bar(xpos, heights, color=colours, alpha=0.78, width=0.62,
           label="measured peak, interpreter floor subtracted")
    ax.scatter(xpos, matrices, marker="_", s=210, color="#d62728", linewidths=1.8,
               zorder=4, label=r"$L \cdot M \cdot$ itemsize(complex128) matrix")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, fontsize=6.0)
    ax.set_ylabel("MiB")
    ax.set_title("Peak memory per phase (one fresh subprocess each)\n"
                 f"source: {probe.get('source', 'n/a')}; interpreter floor "
                 f"{probe.get('interpreter_and_imports_mib', float('nan')):.1f} MiB",
                 fontsize=8.0)
    ax.legend(loc="upper left", fontsize=7.0)
    return _save(fig, out, "peak_memory")


def fig_bound_tightness(res: Results, out: Path, config: str = "production",
                        delay_mode: str = "range") -> Optional[Path]:
    """How loose the proved upper bound is at the optimum, and where it ranks.

    An upper bound is only useful for pruning if it is tight *at the window that
    matters*; a valid bound that is 50x too large prunes nothing.  The left panel
    draws ``U/score`` at the global optimum against SNR, and the right panel draws
    the rank the bound assigns to that optimum, which is the quantity that
    decides whether a K-window candidate set can contain it.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    variants = ("mh_B_subset_bound_K1", "mh_B_subset_bound_K16",
                "mh_A_block_energy_K1")
    drawn = False
    for ax, metric, label, logscale in (
            (axes[0], "bound_looseness_at_global_optimum",
             "bound / exact score at the optimum", True),
            (axes[1], "bound_rank_of_global_optimum",
             "rank of the optimum under the bound (1 = best)", False)):
        for i, variant in enumerate(variants):
            xs, ys = [], []
            for gain_model in GAIN_MODELS:
                for snr in res.snrs:
                    v = res.metric(res.cell(config, delay_mode, gain_model, snr),
                                   variant, metric)
                    if v is None:
                        continue
                    xs.append(snr)
                    ys.append(v)
                    drawn = True
            if not xs:
                continue
            ax.plot(xs, ys, marker="o", markersize=3.2, color=_colour(i),
                    linewidth=1.1, linestyle="-" if i % 2 == 0 else "--",
                    label=f"{variant}")
        if logscale:
            ax.set_yscale("log")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(label)
        ax.set_xticks(res.snrs)
    if not drawn:
        plt.close(fig)
        return None
    axes[0].legend(loc="best", fontsize=6.8)
    fig.suptitle(describe_config(res, config) + f"   [{delay_mode} delay]",
                 fontsize=8.5, y=1.06)
    fig.tight_layout()
    return _save(fig, out, "bound_tightness")


# ----------------------------------------------------------------------
# Section 4: the configuration sweep, and the harder blind delay mode
# ----------------------------------------------------------------------
def fig_config_sweep(res: Results, out: Path, gain_model: str = "complex",
                     snr_db: float = 8.0) -> Optional[Path]:
    """Joint success across every configuration, at one SNR.

    Section 4 requires the sweep to vary segment duration, sampling rate, block
    count, uniform and non-uniform block lengths and a short final segment, and
    forbids fixing the block count at 16 with 20 samples each.  A single SNR
    slice is used so the horizontal axis can be the configuration: this figure
    answers "does the conclusion survive a different physical geometry", which
    an SNR sweep on one configuration cannot.
    """
    configs = res.config_names
    methods = [m for m in BASELINE_ORDER
               if res.method_agg(res.cell(configs[0], "range", gain_model, snr_db), m)]
    width = 0.8 / max(1, len(methods))
    fig, ax = plt.subplots(figsize=(8.2, 3.1))
    xticks, xlabels = [], []
    slot = 0
    for config in configs:
        delay_mode = "range"
        base = slot
        drew_any = False
        for i, method in enumerate(methods):
            value = res.metric(res.cell(config, delay_mode, gain_model, snr_db),
                               method, "joint_success")
            if value is None:
                continue
            drew_any = True
            pos = base + i * width
            ax.bar(pos, value, width=width * 0.94,
                   color="black" if method == REFERENCE else _colour(i),
                   alpha=1.0 if method == REFERENCE else 0.85,
                   label=LABELS.get(method, method) if slot == 0 else None)
        b1 = res.metric(res.cell(config, delay_mode, gain_model, snr_db),
                        "mh_B1_branch_and_bound", "joint_success")
        if b1 is not None:
            drew_any = True
            ax.bar(base + len(methods) * width, b1, width=width * 0.94,
                   color="#2ca02c", alpha=0.9, hatch="//", edgecolor="0.3",
                   linewidth=0.4,
                   label=LABELS["mh_B1_branch_and_bound"] if slot == 0 else None)
        if not drew_any:
            # Reserve no slot for a configuration nothing was drawn for: an
            # empty category would read as "this geometry scored zero" rather
            # than "this geometry has no data", and it leaves the legend with
            # no labelled artist at all.
            continue
        xticks.append(base + (len(methods) + (1 if b1 is not None else 0)) * width / 2)
        xlabels.append(f"{config}\n{_geometry_label(res, config)}")
        slot += len(methods) + 2
    if not xticks:
        plt.close(fig)
        return None
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=6.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Joint success rate")
    ax.set_title(f"Configuration sweep at {snr_db:g} dB, {GAIN_LABELS[gain_model]}, "
                 "range-gated delay\n(uniform segmentation except where the label "
                 "says otherwise; mixed_lengths and short_tail are not)", fontsize=8.2)
    handles, labels = ax.get_legend_handles_labels()
    if handles:  # never call legend() with nothing labelled
        ax.legend(handles, labels, loc="lower left", ncol=3, fontsize=6.8)
    ax.grid(axis="x", visible=False)
    return _save(fig, out, "config_sweep")


def fig_uniform_vs_range(res: Results, out: Path, config: str = "production",
                         snr_db: float = 4.0) -> Optional[Path]:
    """Range-gated delay against a delay drawn over all ``L`` windows.

    The production gate restricts the delay to a few kilometres, which is a real
    prior and not an algorithmic advantage; the uniform mode removes it and is
    the honest worst case for a blind search.  Drawn side by side at one SNR so
    the width of each interval -- not just its centre -- is comparable, because
    the uniform mode has far more windows in which to fail.
    """
    modes = [m for m in res.delay_modes(config) if m in ("range", "uniform")]
    if len(modes) < 2:
        return None
    methods = [m for m in BASELINE_ORDER
               if res.method_agg(res.cell(config, "range", "complex", snr_db), m)]
    fig, axes = plt.subplots(1, len(GAIN_MODELS), figsize=(7.6, 3.0), sharey=True)
    axes_list = list(np.atleast_1d(axes))
    drawn = False
    for gi, (ax, gain_model) in enumerate(zip(axes_list, GAIN_MODELS)):
        width = 0.8 / max(1, len(methods))
        for i, method in enumerate(methods):
            for j, mode in enumerate(modes):
                agg = res.method_agg(res.cell(config, mode, gain_model, snr_db), method)
                if not agg:
                    continue
                stat = agg.get("joint_success") or {}
                mean = stat.get("mean")
                if mean is None:
                    continue
                drawn = True
                # The two bars of a method straddle its tick symmetrically, so
                # the tick labels below stay aligned with what they name.
                pos = i + (j - 0.5) * width
                colour = "black" if method == REFERENCE else _colour(i)
                ax.bar(pos, float(np.clip(mean, 0.0, 1.0)), width=width * 0.9,
                       color=colour, alpha=0.9 if mode == "range" else 0.42,
                       edgecolor="0.2" if mode == "uniform" else "none",
                       linewidth=0.4,
                       label=(LABELS.get(method, method)
                              if mode == "range" and gi == 0 else None))
                lo, hi = stat.get("ci_lo"), stat.get("ci_hi")
                if lo is not None and hi is not None:
                    ax.plot([pos, pos],
                            [float(np.clip(lo, 0.0, 1.0)), float(np.clip(hi, 0.0, 1.0))],
                            color="0.15", linewidth=0.9, zorder=4)
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=5.8)
        ax.set_ylim(-0.03, 1.06)
        ax.set_title(GAIN_LABELS[gain_model], fontsize=9.0)
    if not drawn:
        plt.close(fig)
        return None
    axes_list[0].set_ylabel("Joint success rate")
    # ``facecolor``, not ``color``: the latter also sets ``edgecolor`` and would
    # silently drop the dark border that distinguishes the uniform-delay series
    # from the range-gated one in this legend.
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="0.45", alpha=0.9),
               plt.Rectangle((0, 0), 1, 1, facecolor="0.45", alpha=0.42,
                             edgecolor="0.2")]
    fig.legend(handles, ["range-gated delay (production prior)",
                         f"uniform delay over all $L$ windows"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.09), fontsize=7.5)
    fig.suptitle(f"{describe_config(res, config)}   [{snr_db:g} dB]",
                 fontsize=8.5, y=1.05)
    fig.tight_layout()
    return _save(fig, out, "uniform_vs_range")


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
#: Figure name -> (function, keyword arguments beyond results/out).  Kept as data
#: so ``--only`` and the report's figure list cannot drift apart.
FIGURES: dict = {
    "hit_rate_vs_snr": (fig_hit_rate_vs_snr, {}),
    "joint_success_vs_snr": (fig_joint_success_vs_snr, {}),
    "gain_nmse_vs_snr": (fig_gain_nmse_vs_snr, {}),
    "delay_error_distribution": (fig_delay_error_distribution, {}),
    "recall_at_k": (fig_recall_at_k, {}),
    "pruning_and_recall": (fig_pruning_and_recall, {}),
    "cost_vs_accuracy": (fig_cost_vs_accuracy, {}),
    "window_budget": (fig_window_budget, {}),
    "runtime_percentiles": (fig_runtime_percentiles, {}),
    "peak_memory": (fig_peak_memory, {}),
    "bound_tightness": (fig_bound_tightness, {}),
    "config_sweep": (fig_config_sweep, {}),
    "uniform_vs_range": (fig_uniform_vs_range, {}),
}


def render_all(res: Results, out_dir: Path,
               only: Optional[Iterable[str]] = None) -> dict[str, Optional[str]]:
    """Render every requested figure, returning ``{name: path or reason}``.

    A figure that cannot be drawn -- because the run did not cover that
    configuration, or a metric is absent -- is reported with the reason rather
    than raising, so one missing panel does not abort the rest of the report's
    artwork.  The distinction is preserved in the return value for the same
    reason it is preserved on the plot: absent is not zero.
    """
    produced: dict[str, Optional[str]] = {}
    for name, (func, kwargs) in FIGURES.items():
        if only is not None and name not in only:
            continue
        try:
            path = func(res, out_dir, **kwargs)
        except Exception as exc:  # noqa: BLE001 - report, do not abort the rest
            produced[name] = f"FAILED: {type(exc).__name__}: {exc}"
            print(f"[figures] {name}: FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        if path is None:
            produced[name] = "skipped: the run produced no data for this figure"
            print(f"[figures] {name}: skipped (no data)", flush=True)
        else:
            produced[name] = str(path)
            print(f"[figures] {name} -> {path}", flush=True)
    return produced


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--out", default=str(DEFAULT_FIGURES))
    parser.add_argument("--only", default="",
                        help="comma-separated figure names (default: all)")
    parser.add_argument("--list", action="store_true",
                        help="print the known figure names and exit")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.list:
        for name in FIGURES:
            print(name)
        return 0
    apply_style()
    res = load_results(Path(args.results))
    only = {n.strip() for n in args.only.split(",") if n.strip()} or None
    if only:
        unknown = sorted(only - set(FIGURES))
        if unknown:
            raise SystemExit(f"unknown figure(s): {', '.join(unknown)}; "
                             f"known: {', '.join(FIGURES)}")
    produced = render_all(res, Path(args.out), only)
    wrote = [p for p in produced.values() if p and not p.startswith(("skipped", "FAILED"))]
    print(f"[figures] {len(wrote)}/{len(produced)} figures written to {args.out}",
          flush=True)
    return 0 if wrote else 1


if __name__ == "__main__":
    raise SystemExit(main())
