"""Tests for :mod:`research.joint_w_m_optimization.stage3a_figures`.

The figures are built from a *synthetic* payload whose structure is copied from
what ``stage3a_benchmark`` actually writes, rather than from a real results
file.  That is deliberate and buys two things a real file could not:

* the tests run in seconds instead of after a three-hour benchmark, so the
  plotting code is covered before the artefact it will read exists; and
* the payload can be *damaged on purpose* -- a method removed from a cell, an
  interval dropped, a whole configuration absent -- which is how the "missing
  data must stay visibly missing" rule of section 8 gets enforced rather than
  merely documented.

What these tests cannot check is whether a curve is drawn at the right height on
real data; that is what reading the produced figures against
``STAGE3A_REPORT.md`` is for.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from research.joint_w_m_optimization import stage3a_figures as fg

#: Chosen to include the SNR values the figure defaults query (0 dB for the
#: delay-error histogram, 4 dB for the cost and budget figures, 8 dB for the
#: configuration sweep), so that every registered figure is genuinely rendered
#: rather than skipped for want of a coordinate.
SNRS = (-4.0, 0.0, 4.0, 8.0)
CONFIGS = ("production", "long_pulse")
GEOMETRY = {
    "production": {"M": 320, "N": 3200, "L": 2881, "B": 16,
                   "Tp": 8e-6, "fs": 40e6, "Bw": 10e6},
    "long_pulse": {"M": 640, "N": 3200, "L": 2561, "B": 32,
                   "Tp": 16e-6, "fs": 40e6, "Bw": 10e6},
}
KS = (1, 4, 16)


def _ci(mean: float, half: float = 0.02, percentiles: bool = False) -> dict:
    stat = {"mean": mean, "ci_lo": max(0.0, mean - half),
            "ci_hi": min(1.0, mean + half), "n": 100}
    if percentiles:
        stat.update({"p50": mean * 0.94, "p95": mean * 1.31})
    return stat


def _agg(seed: float, *, with_percentiles: bool = True, mh: bool = False) -> dict:
    """One method's aggregate block, shaped exactly like ``aggregate_rows``."""
    base = float(np.clip(0.25 + 0.11 * seed, 0.0, 1.0))
    out = {
        "n_records": 100,
        "delay_hit": _ci(base),
        "delay_abs_error": _ci(3.0 - seed, 0.5, with_percentiles),
        "ser": _ci(1.0 - base, 0.03),
        "frame_correct": _ci(base * 0.9, 0.03),
        "joint_success": _ci(base * 0.8, 0.03),
        "gain_nmse": _ci(0.4 - 0.05 * seed, 0.02, with_percentiles),
        "explained": _ci(0.5 + 0.05 * seed, 0.01, with_percentiles),
        "profile_likelihood": _ci(0.6 + 0.05 * seed, 0.01, with_percentiles),
        "runtime_s": _ci(0.02 + 0.004 * seed, 0.002, with_percentiles),
        "recalled_global_optimum": _ci(1.0 if mh else base, 0.01),
        "recalled_true_delay": _ci(base, 0.01),
        # Mean-only metrics are bare floats, not dicts -- a figure that assumed
        # otherwise would raise on every one of them.
        "ser_raw": 1.0 - base,
        "gain_nmse_product": 0.4 - 0.05 * seed,
        "pruning_ratio": 0.9997,
        "exact_solve_fraction": 0.0003,
        "bound_looseness_at_global_optimum": 1.7 + 0.2 * seed,
        "bound_rank_of_global_optimum": 1.0,
        "n_candidates": float(KS[-1]) if mh else 1.0,
        "n_windows_scored": {"mean": 2881.0, "min": 2881.0, "max": 2881.0},
        "n_windows_demodulated": {"mean": 1.0, "min": 1.0, "max": 1.0},
        "n_windows_exact_solved": {"mean": 16.0 if mh else 2881.0,
                                   "min": 1.0, "max": 2881.0},
        "delay_error_histogram": {"-1": 12, "0": 76, "1": 9, "7": 3},
        "delay_error_within_1": 0.97,
        "delay_error_within_2": 0.97,
        "delay_error_mode": 0,
    }
    return out


def _cell(config: str, gain_model: str, snr: float, *, delay_mode: str = "range",
          baselines=True, multihypothesis=True) -> dict:
    geo = GEOMETRY[config]
    seed = float(snr)
    entry = {
        "cell": f"{config}|{delay_mode}|{gain_model}|{snr:g}",
        "config": config, "delay_mode": delay_mode, "gain_model": gain_model,
        "snr_db": snr, "n_records": 100, "seed_base": 20261117000,
        "L": geo["L"], "M": geo["M"], "B": geo["B"],
        "k_true_min": 660, "k_true_max": 795, "k_true_distinct": 12,
        "cell_elapsed_s": 118.0,
        "baselines": {name: _agg(seed) for name in fg.BASELINE_ORDER} if baselines else {},
        "paired_vs_exact_ml": {
            "topk_candidate_search": {"joint_success": {"mean_difference": -0.1,
                                                        "ci_lo": -0.2, "ci_hi": 0.0,
                                                        "n": 100}},
        },
    }
    if multihypothesis:
        mh = {}
        for mode in fg.COARSE_MODES:
            for K in KS:
                mh[f"mh_A_{mode}_K{K}"] = _agg(seed, mh=True)
        for K in KS:
            mh[f"mh_B_subset_bound_K{K}"] = _agg(seed, mh=True)
            mh[f"mh_C_sequential_K{K}"] = _agg(seed, mh=True)
        mh["mh_B1_branch_and_bound"] = _agg(seed, mh=True)
        entry["multihypothesis"] = mh
    return entry


def synthetic_payload(**overrides) -> dict:
    """A complete results artefact, shaped exactly like the real one.

    Shared with ``test_stage3a_report.py`` on purpose: the figures and the report
    tables are two consumers of one file, and if each test invented its own idea
    of that file's shape, both could pass while disagreeing with what
    ``stage3a_benchmark`` actually writes.
    """
    cells = [_cell(c, g, s) for c in CONFIGS for g in fg.GAIN_MODELS for s in SNRS]
    # Both configurations also ran the fully blind uniform delay mode, as the
    # real protocol does; ``fig_uniform_vs_range`` compares the two.
    cells += [_cell(c, g, s, delay_mode="uniform")
              for c in CONFIGS for g in fg.GAIN_MODELS for s in SNRS]
    payload = {
        "schema_version": "stage3a-1.0",
        "generated_utc": "2026-11-17T13:00:00+00:00",
        "provenance": {"git": {"head": "0" * 40}},
        "protocol": {"candidate_K_actual": list(KS),
                     "multihypothesis_configs": list(CONFIGS),
                     "n_records_actual": 100},
        "configs": {
            name: {"name": name, "description": name,
                   "inputs": {"pulse_duration_s": geo["Tp"], "fs_hz": geo["fs"],
                              "bandwidth_hz": geo["Bw"], "segment_duration_s": 0.5e-6},
                   "derived": {"M": geo["M"], "N": geo["N"], "L": geo["L"],
                               "B": geo["B"], "ts_s": 0.5e-6,
                               "block_lengths": [geo["M"] // geo["B"]] * geo["B"]}}
            for name, geo in GEOMETRY.items()
        },
        "method_catalogue": {m: {"complexity_family": m} for m in fg.BASELINE_ORDER},
        "complexity_families": {},
        "cells": cells,
        "peak_memory": {
            "available": True, "source": "psutil peak_wset (synthetic)",
            "interpreter_and_imports_mib": 42.0, "worst_peak_mib": 310.0,
            "cells": {
                f"{c}|{g}": {
                    phase: {"available": True, "peak_bytes": 300 << 20,
                            "peak_mib": 300.0, "attributable_bytes": 258 << 20,
                            "attributable_mib": 258.0, "L": GEOMETRY[c]["L"],
                            "M": GEOMETRY[c]["M"], "B": GEOMETRY[c]["B"],
                            "windows_matrix_bytes": 184 << 20,
                            "windows_matrix_mib": 184.0}
                    for phase in ("baselines", "multihypothesis")
                } for c in CONFIGS for g in fg.GAIN_MODELS
            },
        },
    }
    payload.update(overrides)
    return payload


@pytest.fixture(scope="module")
def res() -> fg.Results:
    return fg.Results(synthetic_payload())


# ----------------------------------------------------------------------
# Indexing and metric extraction
# ----------------------------------------------------------------------
def test_cells_are_indexed_by_physical_coordinates_not_order(res):
    cell = res.cell("long_pulse", "range", "positive_real", 4.0)
    assert cell is not None and cell["config"] == "long_pulse"
    assert res.cell("long_pulse", "range", "positive_real", 4.0) is cell
    # A coordinate the run never covered is absent, not silently substituted.
    assert res.cell("long_pulse", "uniform", "complex", 12.0) is None
    assert res.cell("nyquist_fs", "range", "complex", 4.0) is None


def test_snr_grid_is_ascending_and_config_names_are_deduplicated(res):
    assert res.snrs == sorted(res.snrs) == list(SNRS)
    assert res.config_names == list(CONFIGS)
    # range and uniform cells for the same coordinates are distinct entries.
    assert len(res.cells) == len(CONFIGS) * 2 * len(SNRS) * 2
    assert res.delay_modes("production") == ["range", "uniform"]


def test_metric_reads_ci_mean_only_and_counter_shapes_uniformly(res):
    cell = res.cell("production", "range", "complex", 4.0)
    assert res.metric(cell, "exact_ml_full_window", "delay_hit") == pytest.approx(
        cell["baselines"]["exact_ml_full_window"]["delay_hit"]["mean"])
    assert res.metric(cell, "exact_ml_full_window", "delay_hit", "ci_lo") < \
        res.metric(cell, "exact_ml_full_window", "delay_hit", "ci_hi")
    assert res.metric(cell, "exact_ml_full_window", "runtime_s", "p95") > 0.0
    # Mean-only metrics are bare floats ...
    assert isinstance(cell["baselines"]["exact_ml_full_window"]["ser_raw"], float)
    assert res.metric(cell, "exact_ml_full_window", "ser_raw") > 0.0
    # ... and asking one for a percentile is a caller error that returns None
    # rather than raising or inventing a number.
    assert res.metric(cell, "exact_ml_full_window", "ser_raw", "p95") is None
    assert res.metric(cell, "exact_ml_full_window", "n_windows_scored") == 2881.0
    assert res.metric(cell, "exact_ml_full_window", "n_windows_scored", "max") == 2881.0


def test_metric_returns_none_for_absent_methods_cells_and_fields(res):
    cell = res.cell("production", "range", "complex", 4.0)
    assert res.metric(cell, "no_such_method", "delay_hit") is None
    assert res.metric(cell, "exact_ml_full_window", "no_such_metric") is None
    assert res.metric(None, "exact_ml_full_window", "delay_hit") is None


def test_method_agg_finds_multihypothesis_variants_in_their_own_section(res):
    cell = res.cell("production", "range", "complex", 4.0)
    assert res.method_agg(cell, "exact_ml_full_window") is cell["baselines"]["exact_ml_full_window"]
    assert res.method_agg(cell, "mh_B1_branch_and_bound") is \
        cell["multihypothesis"]["mh_B1_branch_and_bound"]


def test_series_leaves_a_visible_gap_where_data_is_missing(res):
    """Section 8: absent must not be plotted as zero."""
    payload = synthetic_payload()
    # Remove the reference method from the highest-SNR cell only.
    for cell in payload["cells"]:
        if cell["config"] == "production" and cell["gain_model"] == "complex" \
                and cell["delay_mode"] == "range" and cell["snr_db"] == 8.0:
            cell["baselines"].pop("exact_ml_full_window")
    broken = fg.Results(payload)
    x, y, lo, hi = broken.series("production", "range", "complex",
                                 "exact_ml_full_window", "delay_hit")
    assert x.tolist() == list(SNRS)
    assert np.all(np.isfinite(y[:-1])) and np.isnan(y[-1])
    assert np.isnan(hi[-1]) and np.isnan(lo[-1])


def test_series_of_an_entirely_absent_method_is_all_nan(res):
    x, y, lo, hi = res.series("production", "range", "complex", "nothing", "delay_hit")
    assert len(x) == len(y) == len(lo) == len(hi) == len(SNRS)
    assert not np.any(np.isfinite(y))


def test_load_results_explains_how_to_produce_the_missing_artefact(tmp_path):
    with pytest.raises(SystemExit) as info:
        fg.load_results(tmp_path / "does_not_exist.json")
    assert "stage3a_benchmark" in str(info.value)


def test_results_without_cells_is_refused():
    with pytest.raises(ValueError, match="no cells"):
        fg.Results({"cells": []})


def test_round_trip_through_json_does_not_change_any_number(tmp_path):
    """The figures read a file, so the file must survive its own serialisation."""
    path = tmp_path / "r.json"
    path.write_text(json.dumps(synthetic_payload()), encoding="utf-8")
    direct = fg.Results(synthetic_payload())
    loaded = fg.Results(json.loads(path.read_text(encoding="utf-8")))
    for config in CONFIGS:
        for gain in fg.GAIN_MODELS:
            for snr in SNRS:
                a = direct.cell(config, "range", gain, snr)
                b = loaded.cell(config, "range", gain, snr)
                assert a is not None and b is not None
                assert direct.metric(a, "exact_ml_full_window", "joint_success") == \
                    loaded.metric(b, "exact_ml_full_window", "joint_success")


def test_describe_config_falls_back_to_the_bare_name(res):
    text = fg.describe_config(res, "production")
    assert "production" in text and "M=320" in text and "L=2881" in text
    assert fg.describe_config(res, "not_a_config") == "not_a_config"


def test_geometry_label_degrades_to_the_report_missing_marker(res):
    """An absent geometry reads as ``--``, never as a literal ``None``.

    A mid-run checkpoint carries cells but no configuration metadata, and a
    ``B=None`` tick label would look like a measured value rather than an
    unrecorded one.  The marker matches ``stage3a_report.MISSING``.
    """
    full = fg._geometry_label(res, "production")
    assert "None" not in full and "320" in full and "2881" in full
    payload = synthetic_payload()
    payload.pop("configs", None)
    bare = fg.Results(payload)
    label = fg._geometry_label(bare, "production")
    assert label == "$B$=--, $M$=--, $L$=--"
    assert "None" not in label


# ----------------------------------------------------------------------
# Every figure: renders on complete data, degrades on incomplete data
# ----------------------------------------------------------------------
FIGURE_NAMES = list(fg.FIGURES)

#: Figures whose data source is not the per-method metric block.  ``peak_memory``
#: reads the subprocess memory probe, which stays available even when a run
#: recorded no method metrics at all, so drawing it then is correct behaviour
#: rather than a failure to decline.
NOT_METHOD_DEPENDENT = ("peak_memory",)


def test_figure_registry_covers_every_public_figure_function():
    # The registry is keyed by the figure name (``bound_tightness``) while the
    # function carrying it is ``fig_bound_tightness``; compare past that prefix,
    # or the two can drift apart without this test noticing.
    declared = {name[len("fig_"):] for name in dir(fg) if name.startswith("fig_")}
    assert declared == set(FIGURE_NAMES), (
        "a figure function must be registered, or --only and the report drift")


@pytest.mark.parametrize("name", FIGURE_NAMES)
def test_each_figure_renders_a_real_png_file(res, tmp_path, name):
    func, kwargs = fg.FIGURES[name]
    path = func(res, tmp_path, **kwargs)
    if path is None:
        pytest.skip(f"{name} needs data this synthetic payload does not model")
    path = Path(path)
    assert path.is_file() and path.suffix == ".png"
    assert path.parent == tmp_path
    assert path.stat().st_size > 1000, "a real plot is not a few bytes"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("name", FIGURE_NAMES)
def test_each_figure_survives_a_results_file_with_no_methods(tmp_path, name):
    """Cells present, methods stripped: every figure must decline, not crash."""
    payload = synthetic_payload()
    for cell in payload["cells"]:
        cell["baselines"] = {}
        cell.pop("multihypothesis", None)
    empty = fg.Results(payload)
    func, kwargs = fg.FIGURES[name]
    if name in NOT_METHOD_DEPENDENT:
        assert func(empty, tmp_path, **kwargs) is not None
        return
    assert func(empty, tmp_path, **kwargs) is None
    assert not list(tmp_path.glob(f"{name}.png"))


def test_figures_decline_when_the_whole_multihypothesis_section_is_absent(tmp_path):
    payload = synthetic_payload()
    for cell in payload["cells"]:
        cell.pop("multihypothesis", None)
    partial = fg.Results(payload)
    assert fg.fig_pruning_and_recall(partial, tmp_path) is None
    assert fg.fig_bound_tightness(partial, tmp_path) is None
    # ... while the baseline-only figures still draw.
    assert fg.fig_hit_rate_vs_snr(partial, tmp_path) is not None


def test_peak_memory_figure_declines_when_the_probe_did_not_run(res, tmp_path):
    assert fg.fig_peak_memory(fg.Results(synthetic_payload(peak_memory={})), tmp_path) is None
    unavailable = synthetic_payload()
    for entry in unavailable["peak_memory"]["cells"].values():
        for phase in entry.values():
            phase["available"] = False
    assert fg.fig_peak_memory(fg.Results(unavailable), tmp_path) is None
    assert fg.fig_peak_memory(res, tmp_path) is not None


def test_recall_figure_needs_the_K_grid_from_the_protocol(tmp_path):
    """Section 5.1 fixes the K values; the figure must not invent its own."""
    without = fg.Results(synthetic_payload(protocol={"candidate_K_actual": []}))
    assert fg.fig_recall_at_k(without, tmp_path) is None


def test_uniform_vs_range_needs_both_delay_modes(res, tmp_path):
    """The comparison is the point of the figure, so one mode means no figure."""
    assert fg.fig_uniform_vs_range(res, tmp_path) is not None
    payload = synthetic_payload()
    payload["cells"] = [c for c in payload["cells"] if c["delay_mode"] == "range"]
    assert fg.fig_uniform_vs_range(fg.Results(payload), tmp_path / "b") is None


def test_cost_figure_needs_at_least_three_methods(res, tmp_path):
    payload = synthetic_payload()
    for cell in payload["cells"]:
        cell["baselines"] = {k: v for k, v in cell["baselines"].items()
                             if k in ("exact_ml_full_window", "topk_candidate_search")}
        cell.pop("multihypothesis", None)
    thin = fg.Results(payload)
    assert fg.fig_cost_vs_accuracy(thin, tmp_path) is None
    assert fg.fig_cost_vs_accuracy(res, tmp_path) is not None


def test_runtime_figure_needs_percentiles_that_were_actually_stored(tmp_path):
    """No P50/P95 stored means no percentile figure -- in *either* section.

    Stripping only ``baselines`` would leave the multi-hypothesis percentiles
    intact, the figure would still draw, and the assertion would be vacuous.
    """
    payload = synthetic_payload()
    for cell in payload["cells"]:
        for section in ("baselines", "multihypothesis"):
            for agg in (cell.get(section) or {}).values():
                agg["runtime_s"] = {"mean": agg["runtime_s"]["mean"], "ci_lo": 0.0,
                                    "ci_hi": 0.1, "n": 100}
    assert fg.fig_runtime_percentiles(fg.Results(payload), tmp_path) is None


def test_save_creates_the_output_directory(res, tmp_path):
    out = tmp_path / "nested" / "figures"
    produced = fg.render_all(res, out, only=("hit_rate_vs_snr",))
    assert produced["hit_rate_vs_snr"].endswith("hit_rate_vs_snr.png")
    assert out.is_dir() and (out / "hit_rate_vs_snr.png").is_file()


# ----------------------------------------------------------------------
# render_all and the CLI
# ----------------------------------------------------------------------
def test_render_all_reports_a_reason_instead_of_raising(tmp_path):
    payload = synthetic_payload()
    for cell in payload["cells"]:
        cell["baselines"] = {}
        cell.pop("multihypothesis", None)
    produced = fg.render_all(fg.Results(payload), tmp_path)
    assert set(produced) == set(FIGURE_NAMES)
    method_dependent = {k: v for k, v in produced.items()
                        if k not in NOT_METHOD_DEPENDENT}
    assert all(v.startswith("skipped") for v in method_dependent.values())
    assert sorted(p.stem for p in tmp_path.glob("*.png")) == list(NOT_METHOD_DEPENDENT)


def test_render_all_isolates_a_figure_that_raises(res, tmp_path, monkeypatch):
    """One broken panel must not abort the report's remaining artwork."""
    def boom(*_args, **_kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setitem(fg.FIGURES, "hit_rate_vs_snr", (boom, {}))
    produced = fg.render_all(res, tmp_path, only=("hit_rate_vs_snr", "pruning_and_recall"))
    assert produced["hit_rate_vs_snr"].startswith("FAILED: RuntimeError")
    assert produced["pruning_and_recall"].endswith(".png")


def test_render_all_honours_the_only_filter(res, tmp_path):
    produced = fg.render_all(res, tmp_path, only=("peak_memory",))
    assert list(produced) == ["peak_memory"]


def test_every_registered_figure_renders_on_the_complete_payload(res, tmp_path):
    """No figure may be silently skipped once the run covers the protocol.

    ``render_all`` turns "no data" into a reason string, which is the right
    behaviour for a partially completed run and the wrong one for a complete
    one: a typo in a coordinate would otherwise show up as a polite skip and an
    empty slot in the report.
    """
    produced = fg.render_all(res, tmp_path)
    assert set(produced) == set(FIGURE_NAMES)
    not_drawn = {name: why for name, why in produced.items()
                 if not (why or "").endswith(".png")}
    assert not not_drawn, not_drawn


def test_main_lists_figures_without_reading_results(capsys):
    assert fg.main(["--list"]) == 0
    assert set(capsys.readouterr().out.split()) >= set(FIGURE_NAMES)


def test_main_refuses_an_unknown_figure_name(tmp_path, res, monkeypatch):
    results = tmp_path / "r.json"
    results.write_text(json.dumps(synthetic_payload()), encoding="utf-8")
    with pytest.raises(SystemExit, match="unknown figure"):
        fg.main(["--results", str(results), "--out", str(tmp_path / "fig"),
                 "--only", "not_a_figure"])


def test_main_end_to_end_on_the_synthetic_artefact(tmp_path):
    results = tmp_path / "r.json"
    results.write_text(json.dumps(synthetic_payload()), encoding="utf-8")
    out = tmp_path / "fig"
    assert fg.main(["--results", str(results), "--out", str(out)]) == 0
    produced = sorted(p.stem for p in out.glob("*.png"))
    assert "hit_rate_vs_snr" in produced
    assert "recall_at_k" in produced
    assert len(produced) == len(FIGURE_NAMES), produced


def test_main_fails_loudly_when_nothing_could_be_drawn(tmp_path):
    """``main`` must exit non-zero when not one figure could be drawn.

    The memory probe is stripped as well: it is the one data source that
    survives an empty method section, so leaving it in would let ``main`` claim
    success for a run that produced nothing usable.
    """
    payload = synthetic_payload()
    for cell in payload["cells"]:
        cell["baselines"] = {}
        cell.pop("multihypothesis", None)
    payload["peak_memory"] = {}
    results = tmp_path / "r.json"
    results.write_text(json.dumps(payload), encoding="utf-8")
    assert fg.main(["--results", str(results), "--out", str(tmp_path / "fig")]) == 1


def test_rendering_is_deterministic_in_which_files_it_writes(res, tmp_path):
    first = fg.render_all(res, tmp_path / "a")
    second = fg.render_all(res, tmp_path / "b")
    assert {k: (v is not None) for k, v in first.items()} == \
           {k: (v is not None) for k, v in second.items()}
    assert sorted(Path(v).name for v in first.values()
                  if v and not v.startswith(("skipped", "FAILED"))) == \
           sorted(Path(v).name for v in second.values()
                  if v and not v.startswith(("skipped", "FAILED")))
