"""Stage 3A report tables: numbers injected into ``STAGE3A_REPORT.md`` from JSON.

Run from the repository root::

    python research/joint_w_m_optimization/stage3a_report.py            # rewrite tables
    python research/joint_w_m_optimization/stage3a_report.py --stdout   # print only

The report contains a hundred-odd cells times forty-odd methods of numbers, and
every one of them has to agree with ``stage3a_results.json`` and with the
figures.  Copying results by hand into Markdown is how a report comes to
contradict its own data: nothing checks the copy, and the discrepancy survives
review because both numbers look plausible.  So the tables here are generated,
and the prose is written by hand around them.

Injection uses paired HTML comments::

    <!-- TABLE:exact_ml -->
    ...generated markdown...
    <!-- /TABLE:exact_ml -->

The markers are kept in the file, which makes the operation idempotent: rerunning
after a rerun of the benchmark replaces the old block instead of appending a
second one, and a table whose marker is missing from the report is reported as
unused rather than silently dropped.

Everything reads the same artefact :mod:`stage3a_figures` reads, so a table and
the curve beside it cannot disagree.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research.joint_w_m_optimization.stage3a_figures import (  # noqa: E402
    BASELINE_ORDER, GAIN_MODELS, REFERENCE, Results, load_results,
)

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "stage3a_results.json"
DEFAULT_REPORT = HERE / "STAGE3A_REPORT.md"

#: Shown wherever a run produced nothing.  Distinct from ``0`` on purpose: a hit
#: rate of zero is the worst possible outcome, an absent metric is no outcome.
MISSING = "--"


# ----------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------
def _num(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return MISSING
    if value != value:  # NaN, without importing numpy just for this
        return MISSING
    if digits <= 0:
        # Counts of windows and records are integers; ``%g`` with zero precision
        # would render 2881 as "3e+03", which reads like a measurement error.
        return f"{value:.0f}"
    if abs(value) >= 1000 or (value != 0 and abs(value) < 1e-3):
        return f"{value:.{digits}g}"
    return f"{value:.{digits}f}"


def _stat(res: Results, cell, method: str, metric: str, field: str = "mean",
          digits: int = 3) -> str:
    return _num(res.metric(cell, method, metric, field), digits)


def _with_ci(res: Results, cell, method: str, metric: str, digits: int = 3) -> str:
    """``mean [lo, hi]`` -- section 6 requires the interval to be visible."""
    mean = res.metric(cell, method, metric)
    if mean is None:
        return MISSING
    lo = res.metric(cell, method, metric, "ci_lo")
    hi = res.metric(cell, method, metric, "ci_hi")
    if lo is None or hi is None:
        return _num(mean, digits)
    return f"{_num(mean, digits)} [{_num(lo, digits)}, {_num(hi, digits)}]"


def _pct(value: Optional[float]) -> str:
    return MISSING if value is None else f"{100.0 * value:.1f}%"


def _cell(value: object) -> str:
    """One table cell, made safe for Markdown.

    A literal ``|`` terminates a cell, so any value containing one -- the
    ``config|delay|gain|snr`` labels in section 9 are the case in point --
    would split into extra columns and shift every later value under the wrong
    heading.  Doing this in one place keeps it impossible to forget at a call
    site, which is how the section-9 table shipped broken in the first place.
    """
    return str(value).replace("|", "\\|")


def _table(header: Sequence[str], rows: Iterable[Sequence[str]],
           align: Optional[Sequence[str]] = None) -> str:
    """A Markdown table; empty input yields an explicit note, not a bare header."""
    rows = [list(r) for r in rows]
    if not rows:
        return "_The run produced no data for this table._\n"
    align = list(align) if align else ["---"] * len(header)
    out = ["| " + " | ".join(_cell(h) for h in header) + " |",
           "| " + " | ".join(align) + " |"]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def _si(seconds: Optional[float]) -> str:
    """Runtime in a unit a reader can compare at a glance."""
    if seconds is None:
        return MISSING
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds:.2f} s"


def _mib(nbytes: Optional[float]) -> str:
    return MISSING if nbytes is None else f"{nbytes / 1024.0 ** 2:.1f} MiB"


def _method_label(name: str) -> str:
    return name.replace("_", "\\_")


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------
def table_run_summary(res: Results) -> str:
    """Provenance: what ran, when, from which sources, on how many records."""
    p = res.payload
    prov = p.get("provenance") or {}
    git = prov.get("git") or {}
    boot = p.get("protocol", {}).get("bootstrap_actual") or {}
    peak = res.peak_memory or {}
    rows = [
        ["results artefact", str(p.get("records_file", "?")).replace(".jsonl.gz", "")
         + " / " + "stage3a_results.json"],
        ["generated (UTC)", str(p.get("generated_utc", MISSING))],
        ["git HEAD", f"`{git.get('head', MISSING)}`"],
        ["git branch", str(git.get("branch", MISSING))],
        ["git dirty at run time", str(git.get("dirty", MISSING))],
        ["records per cell", str(p.get("n_records_total", MISSING))
         + f" total over {len(res.cells)} cells"
         + f" ({res.protocol.get('n_records_actual', '?')} per cell)"],
        ["record rows written", str(p.get("n_record_rows", MISSING))],
        ["records stream sha256", f"`{str(p.get('records_sha256', MISSING))[:16]}...`"],
        ["SNR grid (dB)", ", ".join(f"{s:g}" for s in res.snrs)],
        ["gain models", ", ".join(res.protocol.get("gain_models_actual", []))],
        ["delay modes", ", ".join(sorted({c["delay_mode"] for c in res.cells}))],
        ["candidate K", ", ".join(str(k) for k in res.protocol.get("candidate_K_actual", []))],
        ["bootstrap", f"{boot.get('n_boot', '?')} resamples, seed {boot.get('seed', '?')}, "
                      f"{100 * float(boot.get('confidence', 0.95)):.0f}% percentile CI"],
        ["wall-clock of the run", f"{float(p.get('elapsed_s', 0)) / 60:.1f} min"],
        ["worst peak memory", _mib(peak.get("worst_peak_bytes"))],
        # The protocol key is negated ("no ... tuning"), so the label has to be
        # negated as well: printing the raw value under a positive label would
        # read as a section-6 violation when it is in fact the guarantee that
        # section 6 demands.
        ["no hyper-parameter tuning on reported cells",
         str(res.protocol.get("no_hyperparameter_tuning_on_reported_cells", MISSING))],
    ]
    return _table(["item", "value"], rows, ["---", "---"])


def table_source_hashes(res: Results) -> str:
    """The sha256 of every source file the run used, for reproducibility."""
    hashes = (res.payload.get("provenance") or {}).get("source_files_sha256") or {}
    if not hashes:
        return "_No source hashes were recorded._\n"
    return _table(["source file", "sha256 (first 16 hex)"],
                  [[f"`{name}`", f"`{str(digest)[:16]}`"]
                   for name, digest in sorted(hashes.items())],
                  ["---", "---"])


def table_configs(res: Results) -> str:
    """Section 4: the geometry of every configuration, with its consistency checks."""
    rows = []
    for name in res.config_names:
        spec = res.configs.get(name) or {}
        derived, inputs = spec.get("derived") or {}, spec.get("inputs") or {}
        lengths = derived.get("block_lengths") or []
        # An absent block-length list must not read as "uniform": ``len(set([]))
        # <= 1`` is true, and indexing it would raise.  A checkpoint file written
        # mid-run carries the cells but none of the top-level metadata, so this
        # path is reachable in practice rather than hypothetical.
        uniform = bool(lengths) and len(set(lengths)) == 1
        if uniform:
            length_text = f"{lengths[0]} x {len(lengths)} (uniform)"
        elif lengths:
            length_text = ", ".join(str(v) for v in lengths)
        else:
            length_text = MISSING
        checks = spec.get("checks") or {}
        failed = [k for k, v in checks.items() if v is False]
        rows.append([
            f"`{name}`",
            _num(float(inputs.get("pulse_duration_s", 0)) * 1e6, 4),
            _num(float(inputs.get("bandwidth_hz", 0)) / 1e6, 4),
            _num(float(inputs.get("prt_s", 0)) * 1e6, 4),
            _num(float(inputs.get("fs_hz", 0)) / 1e6, 4),
            _num(float(inputs.get("segment_duration_s", 0)) * 1e6, 4),
            str(derived.get("M", MISSING)), str(derived.get("N", MISSING)),
            str(derived.get("L", MISSING)), str(derived.get("B", MISSING)),
            length_text,
            ("all passed" if not failed else "FAILED: " + ", ".join(failed))
            if checks else MISSING,
        ])
    return _table(
        ["config", "$T_p$ (us)", "$B_w$ (MHz)", "PRT (us)", "$f_s$ (MHz)",
         "$T_s$ (us)", "M", "N", "L", "B", "block lengths", "consistency checks"],
        rows, ["---"] + ["---:"] * 10 + ["---"])


def table_exact_ml(res: Results) -> str:
    """Section 4.2 / report section 2: the reference algorithm on every cell."""
    rows = []
    for config in res.config_names:
        for delay_mode in res.delay_modes(config):
            for gain_model in GAIN_MODELS:
                cells = [res.cell(config, delay_mode, gain_model, s) for s in res.snrs]
                if not any(res.method_agg(c, REFERENCE) for c in cells):
                    continue
                rows.append([
                    f"`{config}`", delay_mode, gain_model.replace("_", "-"),
                    str(cells[0].get("L") if cells[0] else MISSING),
                    *[_pct(res.metric(c, REFERENCE, "delay_hit")) for c in cells],
                ])
    header = (["config", "delay", "gain", "L"]
              + [f"{s:g} dB" for s in res.snrs])
    return _table(header, rows, ["---", "---", "---", "---:"] + ["---:"] * len(res.snrs))


def table_exact_ml_detail(res: Results, config: str = "production",
                          delay_mode: str = "range") -> str:
    """Every metric of section 4.2 for the reference algorithm on one configuration."""
    rows = []
    for gain_model in GAIN_MODELS:
        for snr in res.snrs:
            cell = res.cell(config, delay_mode, gain_model, snr)
            if res.method_agg(cell, REFERENCE) is None:
                continue
            rows.append([
                gain_model.replace("_", "-"), f"{snr:g}",
                _with_ci(res, cell, REFERENCE, "delay_hit"),
                _stat(res, cell, REFERENCE, "delay_abs_error", digits=3),
                _with_ci(res, cell, REFERENCE, "ser"),
                _with_ci(res, cell, REFERENCE, "frame_correct"),
                _with_ci(res, cell, REFERENCE, "joint_success"),
                _stat(res, cell, REFERENCE, "gain_nmse", digits=3),
                _stat(res, cell, REFERENCE, "explained", digits=4),
                _si(res.metric(cell, REFERENCE, "runtime_s")),
            ])
    return _table(
        ["gain", "SNR (dB)", "delay hit [95% CI]", "delay MAE", "block SER [CI]",
         "frame acc [CI]", "joint [CI]", "gain NMSE", "explained energy",
         "runtime/record"],
        rows, ["---", "---:", "---", "---:", "---", "---", "---", "---:", "---:", "---:"])


def table_baselines(res: Results, config: str = "production",
                    delay_mode: str = "range", snr_db: float = 4.0) -> str:
    """Report section 3: the four required competitors under identical conditions."""
    blocks = []
    for gain_model in GAIN_MODELS:
        cell = res.cell(config, delay_mode, gain_model, snr_db)
        rows = []
        for method in BASELINE_ORDER:
            if res.method_agg(cell, method) is None:
                continue
            mismatch = (res.catalogue.get(method) or {}).get("gain_model_capability", "")
            rows.append([
                _method_label(method),
                _with_ci(res, cell, method, "delay_hit"),
                _stat(res, cell, method, "delay_abs_error", digits=3),
                _with_ci(res, cell, method, "ser"),
                _with_ci(res, cell, method, "joint_success"),
                _stat(res, cell, method, "gain_nmse", digits=3),
                _stat(res, cell, method, "profile_likelihood", digits=4),
                _si(res.metric(cell, method, "runtime_s")),
                _num(res.metric(cell, method, "n_windows_scored"), 0),
                _num(res.metric(cell, method, "n_windows_exact_solved"), 0),
                (mismatch[:44] + "...") if len(mismatch) > 47 else (mismatch or "on-model"),
            ])
        blocks.append(f"**{gain_model.replace('_', '-')} gain, {snr_db:g} dB**\n\n"
                      + _table(
                          ["method", "delay hit [CI]", "MAE", "SER [CI]", "joint [CI]",
                           "gain NMSE", "profile LL", "runtime", "windows scored",
                           "solved exactly", "gain-model capability"],
                          rows, ["---", "---", "---:", "---", "---", "---:", "---:",
                                 "---:", "---:", "---:", "---"]))
    return "\n".join(blocks)


def table_baselines_vs_snr(res: Results, config: str = "production",
                           delay_mode: str = "range", metric: str = "joint_success",
                           label: str = "Joint success rate (%)") -> str:
    """Report section 7: one metric for every baseline across the whole SNR grid."""
    blocks = []
    for gain_model in GAIN_MODELS:
        rows = []
        for method in BASELINE_ORDER:
            values = [res.metric(res.cell(config, delay_mode, gain_model, s),
                                 method, metric) for s in res.snrs]
            if not any(v is not None for v in values):
                continue
            rows.append([_method_label(method), *[_pct(v) for v in values]])
        blocks.append(f"**{gain_model.replace('_', '-')} gain**\n\n"
                      + _table(["method"] + [f"{s:g} dB" for s in res.snrs], rows,
                               ["---"] + ["---:"] * len(res.snrs)))
    return f"_{label}_\n\n" + "\n".join(blocks)


def table_recall_at_k(res: Results, config: str = "production",
                      delay_mode: str = "range",
                      metric: str = "recalled_global_optimum") -> str:
    """Report section 5: Candidate Recall@K against the exact global optimum."""
    ks = [int(k) for k in res.protocol.get("candidate_K_actual", [])]
    if not ks:
        return "_The protocol recorded no candidate K values._\n"
    families = [(f"A / {mode}", f"mh_A_{mode}_K{{K}}")
                for mode in ("matched_filter", "stci", "block_energy")]
    families += [("B / subset bound", "mh_B_subset_bound_K{K}"),
                 ("C / sequential", "mh_C_sequential_K{K}")]
    blocks = []
    for gain_model in GAIN_MODELS:
        for snr in res.snrs:
            cell = res.cell(config, delay_mode, gain_model, snr)
            rows = []
            for label, template in families:
                values = [res.metric(cell, template.format(K=K), metric) for K in ks]
                if not any(v is not None for v in values):
                    continue
                rows.append([label, *[_pct(v) for v in values]])
            b1 = res.metric(cell, "mh_B1_branch_and_bound", metric)
            if b1 is not None:
                rows.append(["**B1 branch-and-bound** (no K; bound decides)",
                             *[_pct(b1)] * len(ks)])
            if not rows:
                continue
            blocks.append(f"**{gain_model.replace('_', '-')} gain, {snr:g} dB**\n\n"
                          + _table(["strategy"] + [f"K={k}" for k in ks], rows,
                                   ["---"] + ["---:"] * len(ks)))
    return "\n".join(blocks) if blocks else "_No multi-hypothesis results recorded._\n"


def table_cost(res: Results, config: str = "production", delay_mode: str = "range",
               gain_model: str = "complex", snr_db: float = 4.0) -> str:
    """Report section 6: measured cost next to the asymptotic cost of section 7."""
    cell = res.cell(config, delay_mode, gain_model, snr_db)
    from research.joint_w_m_optimization.stage3a_figures import _methods_of_cell
    rows = []
    for method in _methods_of_cell(res, cell):
        family = (res.catalogue.get(method) or {}).get("complexity_family", method)
        spec = res.complexity.get(family) or {}
        runtime = res.metric(cell, method, "runtime_s")
        rows.append([
            _method_label(method),
            str(spec.get("time", MISSING)),
            str(spec.get("memory", MISSING)),
            str(spec.get("windows_scored", MISSING)),
            str(spec.get("windows_exact_solved", MISSING)),
            _num(res.metric(cell, method, "n_windows_scored"), 0),
            _num(res.metric(cell, method, "n_windows_exact_solved"), 0),
            _si(runtime),
            _si(res.metric(cell, method, "runtime_s", "p50")),
            _si(res.metric(cell, method, "runtime_s", "p95")),
        ])
    return _table(
        ["method", "asymptotic time", "asymptotic memory", "windows scored (theory)",
         "solved exactly (theory)", "scored (measured)", "solved (measured)",
         "runtime mean", "P50", "P95"],
        rows, ["---", "---", "---", "---", "---", "---:", "---:", "---:", "---:", "---:"])


def table_memory(res: Results) -> str:
    """Report section 8: peak memory, per phase, with the interpreter floor removed."""
    probe = res.peak_memory or {}
    cells = probe.get("cells") or {}
    if not cells:
        return ("_Peak memory was not measured in this run "
                "(`--skip-memory-probe` or platform unavailable)._\n")
    rows = []
    for key in sorted(cells):
        for phase in ("baselines", "multihypothesis"):
            item = (cells[key] or {}).get(phase) or {}
            if not item.get("available"):
                rows.append([f"`{key}`", phase, "unavailable", MISSING, MISSING, MISSING])
                continue
            rows.append([
                f"`{key}`", phase,
                _mib(item.get("peak_bytes")), _mib(item.get("attributable_bytes")),
                _mib(item.get("windows_matrix_bytes")),
                f"L={item.get('L')}, M={item.get('M')}, B={item.get('B')}",
            ])
    head = (f"_Measured as: {probe.get('source', MISSING)}; "
            f"interpreter + imports floor {probe.get('interpreter_and_imports_mib', 0):.1f} MiB "
            f"subtracted from the attributable column; "
            f"isolation: {probe.get('isolation', MISSING)}._\n\n")
    return head + _table(
        ["config \\| gain", "phase", "process peak", "attributable to the algorithm",
         "$L \\cdot M \\cdot$ itemsize(complex128)", "geometry"],
        rows, ["---", "---", "---:", "---:", "---:", "---"])


def table_paired(res: Results, config: str = "production", delay_mode: str = "range",
                 gain_model: str = "complex", snr_db: float = 4.0) -> str:
    """Report section 9: paired differences against the reference, with intervals."""
    cell = res.cell(config, delay_mode, gain_model, snr_db)
    paired = (cell or {}).get("paired_vs_exact_ml") or {}
    if not paired:
        return "_No paired differences were recorded for this cell._\n"
    rows = []
    for method in sorted(paired):
        entry = paired[method]
        for field in ("joint_success", "delay_hit", "ser"):
            stat = entry.get(field)
            if not stat:
                continue
            lo, hi = stat.get("ci_lo"), stat.get("ci_hi")
            excludes_zero = (lo is not None and hi is not None
                             and (lo > 0 or hi < 0))
            rows.append([
                _method_label(method), field.replace("_", " "),
                _num(stat.get("mean_difference"), 4),
                _num(lo, 4), _num(hi, 4), str(stat.get("n", MISSING)),
                "**yes**" if excludes_zero else "no",
            ])
    return _table(
        ["method", "metric", "mean difference vs exact ML", "CI lo", "CI hi", "n",
         "interval excludes 0"],
        rows, ["---", "---", "---:", "---:", "---:", "---:", "---"])


def table_failures(res: Results) -> str:
    """Report section 9: where things actually went wrong, found not curated.

    Three failure modes are surfaced automatically, because a report that only
    lists failures the author remembered is not evidence:

    * cells where the *reference* algorithm itself fails to reach joint success,
      which bounds what any cheaper method could have achieved;
    * methods whose modal delay error is non-zero, i.e. a systematic bias rather
      than occasional misses;
    * methods whose gain NMSE stays above 0.2 at the highest SNR, where a correct
      window is noise-limited and should be far below that.
    """
    rows = []
    for cell in res.cells:
        joint = res.metric(cell, REFERENCE, "joint_success")
        if joint is not None and joint < 0.999:
            rows.append(["reference not perfect", cell["cell"], _method_label(REFERENCE),
                         f"joint success {_pct(joint)}",
                         _with_ci(res, cell, REFERENCE, "joint_success")])
    for cell in res.cells:
        if cell["gain_model"] != "complex" or cell["snr_db"] != max(res.snrs):
            continue
        for method in res.methods_in(cell):
            agg = res.method_agg(cell, method) or {}
            mode = agg.get("delay_error_mode")
            if isinstance(mode, int) and mode != 0:
                rows.append(["systematic delay bias", cell["cell"], _method_label(method),
                             f"modal delay error {mode} samples",
                             f"within +-1: {_pct(agg.get('delay_error_within_1'))}"])
            nmse = res.metric(cell, method, "gain_nmse")
            if nmse is not None and nmse > 0.2:
                rows.append(["gain not recovered", cell["cell"], _method_label(method),
                             f"gain NMSE {_num(nmse)} at {max(res.snrs):g} dB",
                             f"delay hit {_pct(res.metric(cell, method, 'delay_hit'))}"])
    if not rows:
        return "_No failure of these three kinds was found in this run._\n"
    seen, unique = set(), []
    for row in rows:
        key = tuple(row[:3])
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return _table(["failure mode", "cell", "method", "observation", "detail"],
                  unique[:80], ["---", "---", "---", "---", "---"])


def table_multihypothesis_cost(res: Results, config: str = "production",
                               delay_mode: str = "range",
                               gain_model: str = "complex") -> str:
    """What the proved bound buys: solve fraction, recall and runtime per SNR."""
    rows = []
    for snr in res.snrs:
        cell = res.cell(config, delay_mode, gain_model, snr)
        frac = res.metric(cell, "mh_B1_branch_and_bound", "exact_solve_fraction")
        recall = res.metric(cell, "mh_B1_branch_and_bound", "recalled_global_optimum")
        solved = res.metric(cell, "mh_B1_branch_and_bound", "n_windows_exact_solved")
        if frac is None and recall is None:
            continue
        rows.append([
            f"{snr:g}", str(cell.get("L") if cell else MISSING),
            _num(solved, 1), _num(frac, 6), _pct(recall),
            _pct(res.metric(cell, "mh_B1_branch_and_bound", "joint_success")),
            _si(res.metric(cell, "mh_B1_branch_and_bound", "runtime_s")),
            _si(res.metric(cell, REFERENCE, "runtime_s")),
            _num(res.metric(cell, "mh_B1_branch_and_bound",
                            "bound_looseness_at_global_optimum"), 3),
            _num(res.metric(cell, "mh_B1_branch_and_bound",
                            "bound_rank_of_global_optimum"), 1),
        ])
    return _table(
        ["SNR (dB)", "L", "windows solved exactly", "solve fraction",
         "recall of the global optimum", "joint success", "B1 runtime",
         "exact ML runtime", "bound looseness at the optimum", "bound rank"],
        rows, ["---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:",
               "---:", "---:"])


TABLES: dict[str, Callable[[Results], str]] = {
    "run_summary": table_run_summary,
    "source_hashes": table_source_hashes,
    "configs": table_configs,
    "exact_ml": table_exact_ml,
    "exact_ml_detail": table_exact_ml_detail,
    "baselines": table_baselines,
    "baselines_joint_vs_snr": lambda r: table_baselines_vs_snr(
        r, metric="joint_success", label="Joint success rate (%)"),
    "baselines_hit_vs_snr": lambda r: table_baselines_vs_snr(
        r, metric="delay_hit", label="Delay exact hit rate (%)"),
    "recall_at_k": table_recall_at_k,
    "cost": table_cost,
    "memory": table_memory,
    "paired": table_paired,
    "failures": table_failures,
    "multihypothesis_cost": table_multihypothesis_cost,
}

_MARKER = re.compile(
    r"<!--\s*TABLE:([a-z_0-9]+)\s*-->(.*?)<!--\s*/TABLE:\1\s*-->", re.DOTALL)


def render_tables(res: Results, names: Optional[Iterable[str]] = None) -> dict[str, str]:
    wanted = list(names) if names else list(TABLES)
    unknown = [n for n in wanted if n not in TABLES]
    if unknown:
        raise SystemExit(f"unknown table(s): {', '.join(unknown)}; "
                         f"known: {', '.join(TABLES)}")
    return {name: TABLES[name](res) for name in wanted}


def inject(report_text: str, tables: dict[str, str]) -> tuple[str, dict[str, str]]:
    """Replace every marked block, keeping the markers so this stays idempotent."""
    used: set[str] = set()

    def replace(match: re.Match) -> str:
        name = match.group(1)
        if name not in tables:
            return match.group(0)
        used.add(name)
        return (f"<!-- TABLE:{name} -->\n\n{tables[name].rstrip()}\n\n"
                f"<!-- /TABLE:{name} -->")

    updated = _MARKER.sub(replace, report_text)
    unused = {name: body for name, body in tables.items() if name not in used}
    return updated, unused


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--only", default="", help="comma-separated table names")
    parser.add_argument("--stdout", action="store_true",
                        help="print the tables instead of rewriting the report")
    parser.add_argument("--list", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.list:
        for name in TABLES:
            print(name)
        return 0
    res = load_results(Path(args.results))
    only = [n.strip() for n in args.only.split(",") if n.strip()] or None
    tables = render_tables(res, only)
    if args.stdout:
        for name, body in tables.items():
            print(f"\n### {name}\n\n{body}")
        return 0
    report_path = Path(args.report)
    if not report_path.is_file():
        raise SystemExit(f"no report at {report_path}; write its prose first, "
                         "with the <!-- TABLE:name --> markers in place")
    original = report_path.read_text(encoding="utf-8")
    updated, unused = inject(original, tables)
    if unused:
        print("[report] markers not found for: " + ", ".join(sorted(unused)),
              flush=True)
    if updated != original:
        report_path.write_text(updated, encoding="utf-8")
        print(f"[report] injected {len(tables) - len(unused)} table(s) into "
              f"{report_path}", flush=True)
    else:
        print(f"[report] no change ({len(tables) - len(unused)} table(s) already current)",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
