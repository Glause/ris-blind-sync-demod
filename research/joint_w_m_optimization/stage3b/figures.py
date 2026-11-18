"""Phase 3-6 figures for Stage 3B, drawn from the real results payload.

Discipline carried over from the Stage 3A figure module because it proved its
worth there: **a missing series refuses to draw rather than being plotted as
zero**.  A zero bar and an absent measurement look identical on a chart, and a
reader cannot tell a method that scored nothing from one that was never run.  Each
renderer therefore raises ``MissingData`` and ``render_all`` collects those
failures instead of letting one bad panel abort the rest.

The ten panels required by task book section 14:

1. ``samplewise_pruning_ratio``      pruning ratio vs SNR, per cell and gain model
2. ``samplewise_solved_windows``     exact-solve count vs L
3. ``upper_bound_gap``               Delta_k = U_upper/J* against SNR
4. ``runtime_comparison``            reference vs certified vs Stage 3A plain
5. ``runtime_breakdown``             correlation / bound / sort / exact-solve
6. ``peak_memory``                   attributable peak per cell and method
7. ``cost_vs_geometry``              cost against B, M and L
8. ``joint_success``                 per-method success with binomial intervals
9. ``confidence_intervals``          Wilson vs Clopper-Pearson vs degenerate bootstrap
10. ``per_record_agreement``         B1-vs-reference agreement, record by record
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .protocol import FIGURES_DIR, RESULTS_DIR
from .statistics import binomial_intervals

__all__ = ["MissingData", "render_all"]

SUMMARY = "stage3b_samplewise_summary.json"
RECORDS = "stage3b_samplewise_records.jsonl"


class MissingData(Exception):
    """Raised when a series the figure needs is absent from the payload."""


def _require(value, what: str):
    if value is None:
        raise MissingData(what)
    if isinstance(value, (list, tuple, dict, np.ndarray)) and len(value) == 0:
        raise MissingData(f"{what} is empty")
    return value


def _load_summary() -> dict:
    p = RESULTS_DIR / SUMMARY
    if not p.exists():
        raise MissingData(f"{p} does not exist; run the campaign first")
    return json.loads(p.read_text(encoding="utf-8"))


def _load_records() -> list[dict]:
    p = RESULTS_DIR / RECORDS
    if not p.exists():
        raise MissingData(f"{p} does not exist; run the campaign first")
    out = []
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return _require(out, RECORDS)


def _cells(summary: dict, gain_model: Optional[str] = None) -> list[dict]:
    rows = _require(summary.get("per_cell"), "summary.per_cell")
    if gain_model:
        rows = [r for r in rows if r["gain_model"] == gain_model]
    return _require(rows, f"per_cell rows for gain_model={gain_model}")


def _group(rows: Sequence[dict]) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault(r["cell"], {})[r["snr_db"]] = r
    return out


def _save(fig, name: str) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _snrs(rows: Sequence[dict]) -> list[float]:
    return sorted({float(r["snr_db"]) for r in rows})


# ---------------------------------------------------------------- 1
def samplewise_pruning_ratio(summary: dict, records: list[dict]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, gm, title in zip(axes, ("complex", "positive_real"),
                             ("COMPLEX gain", "POSITIVE-REAL gain")):
        rows = _cells(summary, gm)
        g = _group(rows)
        for cell in sorted(g):
            snrs = sorted(g[cell])
            vals = [g[cell][s]["mean_pruning_ratio"] for s in snrs]
            ax.plot(snrs, vals, marker="o", label=cell.replace("samplewise_", ""))
        ax.set_xlabel("SNR (dB)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("pruning ratio  1 - solved/L")
    axes[0].legend(fontsize=7)
    fig.suptitle("Samplewise (S = I_M, B = M): fraction of windows B1 never solves",
                 fontsize=11)
    return _save(fig, "samplewise_pruning_ratio")


# ---------------------------------------------------------------- 2
def samplewise_solved_windows(summary: dict, records: list[dict]) -> str:
    rows = _cells(summary)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels, means, maxima, Ls = [], [], [], []
    for r in sorted(rows, key=lambda z: (z["cell"], z["gain_model"], z["snr_db"])):
        labels.append(f"{r['cell'].replace('samplewise_','')}\n{r['gain_model'][:3]} "
                      f"{r['snr_db']:+.0f}dB")
        means.append(r["mean_exact_solved"])
        maxima.append(r["max_exact_solved"])
        Ls.append(r["L"])
    _require(labels, "no cells to plot")
    xs = np.arange(len(labels))
    ax.bar(xs - 0.2, means, 0.4, label="mean exact solves", color="#2b6cb0")
    ax.bar(xs + 0.2, maxima, 0.4, label="max exact solves", color="#90cdf4")
    ax.plot(xs, Ls, "k--", lw=1, label="L (all legal windows)")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=5.5, rotation=90)
    ax.set_ylabel("windows exactly solved (symlog)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("Exact Phase-Sweep calls: what B1 actually saves", fontsize=11)
    return _save(fig, "samplewise_solved_windows")


# ---------------------------------------------------------------- 3
def upper_bound_gap(summary: dict, records: list[dict]) -> str:
    """Delta = max_k U_upper / J* per record, against SNR and gain model."""
    pts: dict = {}
    for r in records:
        m = r["methods"]["certified"]
        j = m["explained"]
        u = m["max_u_upper"]
        if not j or j <= 0:
            continue
        key = (r["gain_model"], r["cell"])
        pts.setdefault(key, {}).setdefault(r["snr_db"], []).append(u / j)
    _require(pts, "no records carried a usable max_u_upper/explained pair")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, gm, title in zip(axes, ("complex", "positive_real"),
                             ("COMPLEX gain", "POSITIVE-REAL gain")):
        drew = False
        for (g, cell), bysnr in sorted(pts.items()):
            if g != gm:
                continue
            snrs = sorted(bysnr)
            med = [float(np.median(bysnr[s])) for s in snrs]
            p95 = [float(np.percentile(bysnr[s], 95)) for s in snrs]
            ax.plot(snrs, med, marker="o", label=cell.replace("samplewise_", ""))
            ax.fill_between(snrs, med, p95, alpha=0.15)
            drew = True
        if not drew:
            raise MissingData(f"no upper-bound gaps for gain_model={gm}")
        ax.set_yscale("log")
        ax.set_xlabel("SNR (dB)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("max_k U_upper / J*   (median, band to p95)")
    fig.suptitle("Bound looseness: how much headroom the triangle bound leaves",
                 fontsize=11)
    return _save(fig, "upper_bound_gap")


# ---------------------------------------------------------------- 4
def runtime_comparison(summary: dict, records: list[dict]) -> str:
    rows = [r for r in _cells(summary) if r["gain_model"] == "complex"]
    _require(rows, "no complex-gain cells")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, metric, label in (
            (axes[0], "reference_total_ms_mean", "full-window Exact-ML (reference)"),
            (axes[1], "certified_total_ms_mean", "certified B1")):
        g = _group(rows)
        for cell in sorted(g):
            snrs = sorted(g[cell])
            ax.plot(snrs, [g[cell][s][metric] for s in snrs], marker="o",
                    label=cell.replace("samplewise_", ""))
        ax.set_yscale("log")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("ms per record (log)")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.suptitle("Complex gain: certified B1 against the full-window reference",
                 fontsize=11)
    return _save(fig, "runtime_comparison")


# ---------------------------------------------------------------- 5
def runtime_breakdown(summary: dict, records: list[dict]) -> str:
    """Stacked timing so that 'fewer exact solves' is never read as 'less work'."""
    rows = [r for r in _cells(summary) if r["gain_model"] == "complex"]
    _require(rows, "no complex-gain cells")
    keys = [("mean_correlation_ms", "correlation (all L windows)", "#2b6cb0"),
            ("mean_bound_ms", "B1 bound (all L windows)", "#4299e1"),
            ("mean_sort_ms", "sort", "#90cdf4"),
            ("mean_exact_solve_ms", "exact Phase Sweeps (pruned)", "#dd6b20")]
    labels = [f"{r['cell'].replace('samplewise_','')} {r['snr_db']:+.0f}dB"
              for r in rows]
    bottom = np.zeros(len(rows))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for key, label, color in keys:
        vals = np.array([float(r[key]) for r in rows])
        ax.bar(labels, vals, bottom=bottom, label=label, color=color)
        bottom += vals
    ax.set_yscale("log")
    ax.set_ylabel("ms per record (log, stacked)")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=6.5, rotation=45, ha="right")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("Where certified B1 spends its time: the first three bars are "
                 "never saved by pruning", fontsize=10.5)
    return _save(fig, "runtime_breakdown")


# ---------------------------------------------------------------- 6
def peak_memory(summary: dict, records: list[dict]) -> str:
    probes = summary.get("peak_memory")
    _require(probes, "summary.peak_memory (subprocess probes did not run)")
    ok = [p for p in probes if "peak_mib_attributable" in p]
    failed = [p for p in probes if "error" in p]
    _require(ok, "every peak-memory probe failed")
    methods = ("reference", "certified", "stage3a_plain")
    cells = sorted({p["cell"] for p in ok})
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        vals = []
        for c in cells:
            v = [p["peak_mib_attributable"] for p in ok
                 if p["cell"] == c and p["method"] == m]
            vals.append(max(v) if v else np.nan)
        xs = np.arange(len(cells)) + (i - 1) * w
        ax.bar(xs, vals, w, label=m)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(cells)))
    ax.set_xticklabels([c.replace("samplewise_", "") for c in cells], fontsize=8)
    ax.set_ylabel("attributable peak (MiB, log)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    src = next((p.get("peak_source") for p in ok if p.get("peak_source")), "?")
    title = "Peak working set above the interpreter floor"
    if failed:
        title += f"  ({len(failed)} probe(s) failed and are omitted, not drawn as zero)"
    ax.set_title(f"{title}\nsource: {src}", fontsize=10)
    return _save(fig, "peak_memory")


# ---------------------------------------------------------------- 7
def cost_vs_geometry(summary: dict, records: list[dict]) -> str:
    """Cost against the three geometric quantities that drive it.

    ``B`` and ``M`` are not carried in the per-cell summary rows (they are a
    property of the cell, not of the measurement), so they are parsed from the
    cell name, which is frozen in the manifest.  Deriving them silently as 0 --
    as the first version did -- produced a log axis with no positive values and a
    figure that looked plausible while plotting nothing.
    """
    import re
    rows = [r for r in _cells(summary) if r["gain_model"] == "complex"]
    _require(rows, "no complex-gain cells")

    def geom(cell: str) -> tuple[int, int]:
        m = re.search(r"M(\d+)_N(\d+)", cell)
        if not m:
            raise MissingData(f"cannot parse M and N from cell name {cell!r}")
        M = int(m.group(1))
        return M, M          # samplewise: B = M by construction

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, (xlabel, pick) in zip(axes, (
            ("B (= M, samplewise)", lambda r: geom(r["cell"])[1]),
            ("M", lambda r: geom(r["cell"])[0]),
            ("L = N - M + 1", lambda r: r["L"]))):
        for cell in sorted({r["cell"] for r in rows}):
            sub = sorted([r for r in rows if r["cell"] == cell], key=lambda z: z["snr_db"])
            xs = [pick(r) for r in sub]
            if min(xs) <= 0:
                raise MissingData(f"non-positive abscissa for {cell}: {xs}")
            tag = cell.replace("samplewise_", "")
            ax.plot(xs, [r["reference_total_ms_mean"] for r in sub], "o-", label=f"{tag} ref")
            ax.plot(xs, [r["certified_total_ms_mean"] for r in sub], "s--", label=f"{tag} cert")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ms (log)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6)
    axes[0].set_title("Cost vs B", fontsize=10)
    axes[1].set_title("Cost vs M", fontsize=10)
    axes[2].set_title("Cost vs L", fontsize=10)
    fig.suptitle("Geometry scaling, complex gain (solid = reference, dashed = certified B1)",
                 fontsize=11)
    return _save(fig, "cost_vs_geometry")


# ---------------------------------------------------------------- 8
def joint_success(summary: dict, records: list[dict]) -> str:
    """Delay exact-hit rate per method with Wilson intervals."""
    agg: dict = {}
    for r in records:
        key = (r["cell"], r["gain_model"], r["snr_db"])
        a = agg.setdefault(key, {"ref_hit": 0, "cert_hit": 0, "n": 0})
        a["n"] += 1
        a["ref_hit"] += int(bool(r["agreement"]["reference_delay_exact_hit"]))
        a["cert_hit"] += int(bool(r["agreement"]["certified_delay_exact_hit"]))
    _require(agg, "no records")

    keys = sorted(agg)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    xs = np.arange(len(keys))
    for off, field, color, label in (
            (-0.2, "ref_hit", "#718096", "full-window Exact-ML"),
            (+0.2, "cert_hit", "#2b6cb0", "certified B1")):
        rates, los, his = [], [], []
        for k in keys:
            a = agg[k]
            iv = binomial_intervals(a[field], a["n"])
            rates.append(iv["rate"]); los.append(iv["wilson_lo"]); his.append(iv["wilson_hi"])
        ax.errorbar(xs + off, rates,
                    yerr=[np.array(rates) - np.array(los), np.array(his) - np.array(rates)],
                    fmt="o", ms=4, capsize=2.5, color=color, label=label)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k[0].replace('samplewise_','')}\n{k[1][:3]} {k[2]:+.0f}dB"
                        for k in keys], fontsize=6, rotation=90)
    ax.set_ylabel("delay exact-hit rate")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("Delay exact-hit rate with 95% Wilson intervals "
                 "(not bootstrap: a 100% rate still has uncertainty)", fontsize=10)
    return _save(fig, "joint_success")


# ---------------------------------------------------------------- 9
def confidence_intervals(summary: dict, records: list[dict]) -> str:
    """Show why the bootstrap interval must not be used for a 100/100 rate."""
    agree = sum(1 for r in records if r["agreement"]["certified_k_equals_reference"])
    n = len(records)
    _require(n, "no records")
    iv = binomial_intervals(agree, n)

    # The degenerate bootstrap a naive pipeline would report.
    rng = np.random.default_rng(1729)
    sample = np.ones(n) if agree == n else np.concatenate(
        [np.ones(agree), np.zeros(n - agree)])
    boots = sample[rng.integers(0, n, size=(2000, n))].mean(axis=1)
    b_lo, b_hi = np.percentile(boots, [2.5, 97.5])

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    rows = [("percentile bootstrap (WRONG here)", b_lo, b_hi),
            ("Wilson score", iv["wilson_lo"], iv["wilson_hi"]),
            ("Clopper-Pearson (exact)", iv["clopper_pearson_lo"],
             iv["clopper_pearson_hi"])]
    for i, (label, lo, hi) in enumerate(rows):
        ax.plot([lo, hi], [i, i], lw=6, alpha=0.75,
                color="#e53e3e" if hi - lo < 1e-12 else "#2b6cb0")
        ax.plot([iv["rate"]], [i], "k|", ms=14)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlim(-0.02, 1.03)
    ax.set_xlabel("B1-vs-reference per-record agreement rate")
    ax.grid(alpha=0.3, axis="x")
    ax.set_title(f"{agree}/{n} records agree.  The bootstrap interval has zero width "
                 f"[{b_lo:.3f}, {b_hi:.3f}]\nand falsely implies the rate is known "
                 f"exactly; Wilson gives [{iv['wilson_lo']:.4f}, {iv['wilson_hi']:.4f}]",
                 fontsize=9.5)
    return _save(fig, "confidence_intervals")


# ---------------------------------------------------------------- 10
def per_record_agreement(summary: dict, records: list[dict]) -> str:
    """Every record, in run order: agreement, solves, and the tie situation."""
    _require(records, "no records")
    n = len(records)
    agree = np.array([bool(r["agreement"]["certified_k_equals_reference"]) for r in records])
    sym = np.array([bool(r["agreement"]["certified_symbols_gauge_fixed_match"]) for r in records])
    solved = np.array([r["methods"]["certified"]["n_windows_exact_solved"] for r in records])
    Ls = np.array([r["L"] for r in records], dtype=float)
    tied = np.array([int(r["agreement"]["reference_n_tied_windows"]) for r in records])

    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2]})
    axes[0].step(np.arange(n), agree.astype(int), where="mid", color="#2b6cb0",
                 label="k agrees with reference")
    axes[0].step(np.arange(n), sym.astype(int), where="mid", color="#38a169",
                 alpha=0.7, label="gauge-fixed symbols agree")
    n_tied_records = int((tied > 1).sum())
    if n_tied_records:
        idx = np.flatnonzero(tied > 1)
        axes[0].plot(idx, np.ones_like(idx), "rv", ms=5,
                     label=f"reference had a tied optimum ({n_tied_records} records)")
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["differ", "agree"], fontsize=8)
    axes[0].set_ylim(-0.2, 1.4)
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[0].grid(alpha=0.3)
    axes[0].set_title(f"Per-record agreement, all {n} records in run order "
                      f"({int(agree.sum())}/{n} agree on k)", fontsize=10)

    axes[1].semilogy(np.arange(n), np.maximum(solved, 0.5), ".", ms=4, color="#dd6b20",
                     label="exact solves by certified B1")
    axes[1].semilogy(np.arange(n), Ls, "k-", lw=0.8, alpha=0.6, label="L (all windows)")
    axes[1].set_xlabel("record index (grouped by cell, then gain model, then SNR)")
    axes[1].set_ylabel("windows (log)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    return _save(fig, "per_record_agreement")


RENDERERS: tuple[tuple[str, Callable], ...] = (
    ("samplewise_pruning_ratio", samplewise_pruning_ratio),
    ("samplewise_solved_windows", samplewise_solved_windows),
    ("upper_bound_gap", upper_bound_gap),
    ("runtime_comparison", runtime_comparison),
    ("runtime_breakdown", runtime_breakdown),
    ("peak_memory", peak_memory),
    ("cost_vs_geometry", cost_vs_geometry),
    ("joint_success", joint_success),
    ("confidence_intervals", confidence_intervals),
    ("per_record_agreement", per_record_agreement),
)


def render_all(summary: Optional[dict] = None,
               records: Optional[list] = None) -> dict:
    """Render every figure, isolating failures so one bad panel cannot hide the rest."""
    summary = summary if summary is not None else _load_summary()
    records = records if records is not None else _load_records()
    made, failed = {}, {}
    for name, fn in RENDERERS:
        try:
            made[name] = fn(summary, records)
        except Exception as exc:
            failed[name] = f"{type(exc).__name__}: {exc}"
    return {"rendered": made, "failed": failed,
            "n_rendered": len(made), "n_failed": len(failed)}
