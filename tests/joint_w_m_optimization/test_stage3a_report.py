"""Tests for :mod:`research.joint_w_m_optimization.stage3a_report`.

The table generator writes into ``STAGE3A_REPORT.md``, a hand-written document.
That makes it the one Stage 3A tool which can destroy work rather than merely
produce a wrong number, so the tests here concentrate on the two properties that
keep it safe:

* **idempotence** -- injecting twice yields the same file, because the markers
  survive and the block between them is replaced rather than appended; and
* **surgical scope** -- bytes outside a marked block are never touched, so no
  rerun of the benchmark can silently rewrite a paragraph of prose.

Numbers are checked for *shape* (well-formed Markdown, no leaked ``nan`` or
``None``, missing data distinguishable from zero) rather than for value, because
the payload is synthetic: what matters is that a real artefact will be rendered
legibly, not that these particular digits mean anything.

The synthetic payload is imported from ``test_stage3a_figures`` deliberately.
Figures and tables are two consumers of one results file; if each test suite
invented its own notion of that file's shape, both could pass while disagreeing
with what ``stage3a_benchmark`` actually writes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.joint_w_m_optimization import stage3a_report as rp
from test_stage3a_figures import CONFIGS, SNRS, synthetic_payload

TABLE_NAMES = list(rp.TABLES)


@pytest.fixture(scope="module")
def res() -> rp.Results:
    return rp.Results(synthetic_payload())


@pytest.fixture(scope="module")
def tables(res) -> dict:
    return rp.render_tables(res)


# ----------------------------------------------------------------------
# Formatting helpers: absent must never look like zero
# ----------------------------------------------------------------------
@pytest.mark.parametrize("value,expected", [
    (None, rp.MISSING), (float("nan"), rp.MISSING),
    (0.0, "0.000"), (1.0, "1.000"), (0.123456, "0.123"),
    (12345.0, "1.23e+04"), (1e-5, "1e-05"),
])
def test_num_distinguishes_absent_from_zero(value, expected):
    """A missing metric and a metric equal to zero are different claims.

    For a hit rate, zero is the worst possible outcome; ``--`` means the run
    produced nothing.  Collapsing the two would turn an absent cell into
    evidence of failure.
    """
    assert rp._num(value) == expected
    assert rp._num(None) != rp._num(0.0)


def test_num_renders_counts_as_integers_not_scientific_notation():
    """A window count printed as ``3e+03`` reads like a measurement error."""
    assert rp._num(2881.0, 0) == "2881"
    assert rp._num(16.0, 0) == "16"


@pytest.mark.parametrize("seconds,expected", [
    (None, rp.MISSING), (0.000123, "123 us"), (0.0123, "12.3 ms"), (2.5, "2.50 s"),
])
def test_si_picks_a_unit_a_reader_can_compare(seconds, expected):
    assert rp._si(seconds) == expected


def test_pct_and_mib_handle_absence():
    assert rp._pct(None) == rp.MISSING
    assert rp._pct(0.5) == "50.0%"
    assert rp._mib(None) == rp.MISSING
    assert rp._mib(1024.0 ** 2) == "1.0 MiB"


def test_with_ci_shows_the_interval_section_6_requires(res):
    cell = res.cell("production", "range", "complex", 4.0)
    text = rp._with_ci(res, cell, "exact_ml_full_window", "joint_success")
    assert text.count("[") == 1 and text.count("]") == 1
    assert text.count(",") == 1, "an interval needs both of its ends"
    # A mean-only metric has no interval, and must not invent one.
    assert "[" not in rp._with_ci(res, cell, "exact_ml_full_window", "ser_raw")


def test_with_ci_of_an_absent_metric_is_missing(res):
    cell = res.cell("production", "range", "complex", 4.0)
    assert rp._with_ci(res, cell, "no_such_method", "joint_success") == rp.MISSING
    assert rp._with_ci(res, None, "exact_ml_full_window", "joint_success") == rp.MISSING


def test_stat_and_with_ci_agree_on_the_mean(res):
    cell = res.cell("production", "range", "complex", 4.0)
    plain = rp._stat(res, cell, "exact_ml_full_window", "joint_success")
    with_ci = rp._with_ci(res, cell, "exact_ml_full_window", "joint_success")
    assert with_ci.startswith(plain + " [")


def test_empty_table_says_so_instead_of_rendering_a_bare_header():
    text = rp._table(["a", "b"], [])
    assert "no data" in text.lower()
    assert "|" not in text


def _columns(row: str) -> int:
    """How many Markdown cells ``row`` has, ignoring escaped pipes."""
    return len(row.replace("\\|", "").split("|")) - 2


def test_table_is_well_formed():
    text = rp._table(["h1", "h2"], [["a", "b"], ["c", "d"]], ["---", "---:"])
    lines = text.strip().splitlines()
    assert len(lines) == 4
    assert all(line.startswith("| ") and line.endswith(" |") for line in lines)
    assert lines[1] == "| --- | ---: |"


def test_a_pipe_inside_a_cell_is_escaped_rather_than_starting_a_new_column():
    """``config|delay|gain|snr`` labels are data, not column separators.

    Unescaped, one such label splits into four cells and shifts every later
    value under the wrong heading -- the result still looks like a table, which
    is exactly why it needs an assertion rather than a glance.
    """
    text = rp._table(["cell", "method"], [["production|range|complex|-4", "m"]])
    row = text.strip().splitlines()[-1]
    assert "production\\|range\\|complex\\|-4" in row
    assert _columns(row) == 2


def test_every_row_of_the_failures_table_has_as_many_columns_as_its_header(tables):
    """Section 9 is the one table whose cells contain the raw ``cell`` label."""
    lines = [line for line in tables["failures"].splitlines() if line.startswith("|")]
    assert lines, "the synthetic reference is imperfect, so this table is not empty"
    widths = {_columns(line) for line in lines}
    assert widths == {5}, widths


def test_the_failures_table_does_not_render_method_names_in_italics(tables):
    """``exact_ml_full_window`` unescaped becomes exact<i>ml</i>full<i>window</i>."""
    body = tables["failures"]
    assert "exact\\_ml\\_full\\_window" in body
    row = next(line for line in body.splitlines()
               if line.startswith("| reference not perfect"))
    # the cell label holds escaped pipes, so hide them before splitting
    cells = [c.strip().replace("\x00", "|")
             for c in row.replace("\\|", "\x00").split("|")]
    assert cells[3] == "exact\\_ml\\_full\\_window"


# ----------------------------------------------------------------------
# Every table renders
# ----------------------------------------------------------------------
def test_registry_is_the_single_source_of_table_names():
    """The report's markers and ``--only`` both consult this dict."""
    assert len(TABLE_NAMES) == len(set(TABLE_NAMES))
    assert len(TABLE_NAMES) >= 10, "section 12 of the task lists ten report items"
    for name in TABLE_NAMES:
        assert name == name.lower().replace(" ", "_")


@pytest.mark.parametrize("name", TABLE_NAMES)
def test_each_table_renders_markdown_without_leaking_python(tables, name):
    body = tables[name]
    assert isinstance(body, str) and body.strip()
    assert body.count("|") >= 2 or "no data" in body.lower() or body.startswith("_")
    for leak in ("nan", "None", "inf", "{", "}", "<built-in"):
        assert leak not in body, f"{name} leaked {leak!r}:\n{body[:600]}"


def test_all_tables_render_together(res):
    produced = rp.render_tables(res)
    assert set(produced) == set(TABLE_NAMES)
    assert all(v.strip() for v in produced.values())


def test_tables_degrade_on_a_checkpoint_file_without_top_level_metadata():
    """A mid-run checkpoint carries cells but no configs/protocol/peak_memory.

    Being able to inspect partial results while a three-hour run is still going
    is the point of the checkpoint, so rendering one must not raise.  This is the
    case that caught an empty block-length list being read as "uniform" and then
    indexed -- a crash reachable in practice, not hypothetically.
    """
    payload = synthetic_payload()
    checkpoint = {"n_cells_completed": len(payload["cells"]), "cells": payload["cells"]}
    partial = rp.Results(checkpoint)
    produced = rp.render_tables(partial)
    assert set(produced) == set(TABLE_NAMES)
    for name, body in produced.items():
        assert isinstance(body, str) and body.strip(), name
        for leak in ("nan", "None", "<built-in", "Traceback"):
            assert leak not in body, f"{name} leaked {leak!r}"
    assert rp.MISSING in produced["configs"], "absent geometry must show as --"
    assert "not measured" in produced["memory"].lower()
    # Lower-cased on both sides: what matters is that the message is present,
    # not how it is capitalised.  (``source_hashes`` below is matched verbatim.)
    assert "no candidate k" in produced["recall_at_k"].lower()
    assert "No source hashes" in produced["source_hashes"]
    # The cells themselves are still fully usable.
    assert "production" in produced["exact_ml"]
    assert len(produced["baselines"].splitlines()) > 4


def test_render_tables_refuses_an_unknown_name(res):
    with pytest.raises(SystemExit, match="unknown table"):
        rp.render_tables(res, ["configs", "not_a_table"])


def test_configs_table_covers_every_configuration(res, tables):
    body = tables["configs"]
    for name in CONFIGS:
        assert f"`{name}`" in body
    # The columns that make the geometry checkable at a glance.
    for token in ("L", "B", "M", "N", "block lengths", "consistency checks"):
        assert token in body


def test_exact_ml_table_has_one_column_per_snr(res, tables):
    body = tables["exact_ml"]
    for snr in SNRS:
        assert f"{snr:g} dB" in body


def test_baselines_table_reports_gain_model_capability(res, tables):
    """Section 4.1: an unsupported gain model must be stated, not hidden."""
    body = tables["baselines"]
    assert "positive-real gain" in body and "complex gain" in body
    assert "windows scored" in body and "solved exactly" in body


def test_cost_table_puts_theory_next_to_measurement(res, tables):
    body = tables["cost"]
    for token in ("asymptotic time", "asymptotic memory", "runtime mean", "P50", "P95"):
        assert token in body


def test_recall_table_spans_the_mandated_K_values(res, tables):
    """Section 5.1: K in {1,2,4,8,16,32,64}; the synthetic payload uses a subset."""
    body = tables["recall_at_k"]
    for K in (1, 4, 16):
        assert f"K={K}" in body
    assert "B1 branch-and-bound" in body


def test_memory_table_names_what_was_measured(res, tables):
    body = tables["memory"]
    assert "psutil peak_wset (synthetic)" in body
    assert "interpreter" in body.lower()
    for config in CONFIGS:
        assert config in body


def test_memory_table_reports_when_the_probe_did_not_run():
    res = rp.Results(synthetic_payload(peak_memory={}))
    assert "not measured" in rp.table_memory(res).lower()


def test_paired_table_flags_whether_the_interval_excludes_zero(res, tables):
    """Section 6: an interval that straddles zero is not a significant difference."""
    body = tables["paired"]
    assert "interval excludes 0" in body
    assert "mean difference vs exact ML" in body


def test_failures_table_finds_a_reference_that_is_not_perfect(res, tables):
    """The synthetic reference is deliberately imperfect, so it must be listed."""
    assert "reference not perfect" in tables["failures"]


def test_failures_table_detects_bias_and_gain_errors():
    """The other two failure modes are found by construction, not by memory."""
    payload = synthetic_payload()
    for cell in payload["cells"]:
        if cell["gain_model"] != "complex" or cell["snr_db"] != max(SNRS):
            continue
        for agg in cell["baselines"].values():
            agg["delay_error_mode"] = 3
            agg["gain_nmse"] = {"mean": 0.9, "ci_lo": 0.8, "ci_hi": 1.0, "n": 100,
                                "p50": 0.9, "p95": 0.95}
    body = rp.table_failures(rp.Results(payload))
    assert "systematic delay bias" in body
    assert "modal delay error 3 samples" in body
    assert "gain not recovered" in body


def test_failures_table_says_so_when_nothing_failed():
    payload = synthetic_payload()
    for cell in payload["cells"]:
        for section in ("baselines", "multihypothesis"):
            for agg in (cell.get(section) or {}).values():
                agg["joint_success"] = {"mean": 1.0, "ci_lo": 1.0, "ci_hi": 1.0, "n": 100}
                agg["delay_error_mode"] = 0
                agg["gain_nmse"] = {"mean": 0.001, "ci_lo": 0.0, "ci_hi": 0.002, "n": 100,
                                    "p50": 0.001, "p95": 0.002}
    body = rp.table_failures(rp.Results(payload))
    assert "no failure" in body.lower()


def test_multihypothesis_cost_table_reports_both_sides_of_the_saving(res, tables):
    """Section 4.5: pruning fraction alone is ambiguous about which side it counts."""
    body = tables["multihypothesis_cost"]
    assert "solve fraction" in body
    assert "recall of the global optimum" in body
    assert "bound looseness" in body


def test_run_summary_records_reproducibility_facts(res, tables):
    body = tables["run_summary"]
    for token in ("generated (UTC)", "git HEAD", "records per cell",
                  "bootstrap", "candidate K", "SNR grid"):
        assert token in body


def test_source_hashes_table_is_present(res, tables):
    """A sha256 per source file is what makes a rerun comparable to this one."""
    payload = synthetic_payload()
    payload["provenance"]["source_files_sha256"] = {"stage3a_configs.py": "ab" * 32}
    body = rp.table_source_hashes(rp.Results(payload))
    assert "`stage3a_configs.py`" in body and "abababab" in body
    assert "No source hashes" in rp.table_source_hashes(res)


# ----------------------------------------------------------------------
# Injection into the hand-written report
# ----------------------------------------------------------------------
REPORT = """# Report

Prose that must survive untouched, with a | pipe and a <!-- comment -->.

## Section

<!-- TABLE:configs -->

old content that will be replaced

<!-- /TABLE:configs -->

More prose.

<!-- TABLE:run_summary -->
<!-- /TABLE:run_summary -->

Trailing prose with **markdown** and `code`.
"""


def test_inject_replaces_the_block_and_keeps_the_markers(tables):
    updated, unused = rp.inject(REPORT, tables)
    assert "old content that will be replaced" not in updated
    assert "<!-- TABLE:configs -->" in updated
    assert "<!-- /TABLE:configs -->" in updated
    assert tables["configs"].strip() in updated
    assert "configs" not in unused


def test_inject_is_idempotent(tables):
    once, _ = rp.inject(REPORT, tables)
    twice, _ = rp.inject(once, tables)
    assert once == twice, "a rerun must not duplicate or grow the tables"
    assert once.count("<!-- TABLE:configs -->") == 1


def test_inject_never_touches_bytes_outside_a_marked_block(tables):
    """The report is hand-written; the tool may only rewrite what it owns."""
    updated, _ = rp.inject(REPORT, tables)
    outside_before = REPORT.split("<!-- TABLE:configs -->")[0]
    outside_after = updated.split("<!-- TABLE:configs -->")[0]
    assert outside_before == outside_after
    tail_before = REPORT.split("<!-- /TABLE:run_summary -->")[1]
    tail_after = updated.split("<!-- /TABLE:run_summary -->")[1]
    assert tail_before == tail_after


def test_inject_reports_tables_whose_marker_is_missing(tables):
    updated, unused = rp.inject(REPORT, tables)
    assert "configs" not in unused and "run_summary" not in unused
    assert set(unused) == set(TABLE_NAMES) - {"configs", "run_summary"}


def test_inject_leaves_an_unknown_marker_alone():
    text = "<!-- TABLE:not_registered -->\nkeep me\n<!-- /TABLE:not_registered -->"
    updated, unused = rp.inject(text, {"configs": "REPLACED"})
    assert updated == text
    assert "configs" in unused


def test_inject_handles_a_report_with_no_markers_at_all(tables):
    updated, unused = rp.inject("# Just prose.\n", tables)
    assert updated == "# Just prose.\n"
    assert set(unused) == set(TABLE_NAMES)


def test_marker_regex_tolerates_spacing_and_matches_the_strict_form():
    loose = "<!--TABLE:configs-->\nx\n<!--  /TABLE:configs  -->"
    updated, unused = rp.inject(loose, {"configs": "NEW"})
    assert "NEW" in updated and "configs" not in unused


def test_nested_looking_markers_do_not_confuse_the_regex(tables):
    """A table body may itself contain pipe characters and angle brackets."""
    updated, _ = rp.inject(REPORT, tables)
    assert updated.count("<!-- /TABLE:configs -->") == 1
    assert updated.index("<!-- /TABLE:configs -->") > updated.index("<!-- TABLE:configs -->")


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def test_main_lists_tables_without_reading_results(capsys):
    assert rp.main(["--list"]) == 0
    assert set(capsys.readouterr().out.split()) >= set(TABLE_NAMES)


def test_main_stdout_prints_every_requested_table(tmp_path, capsys):
    results = tmp_path / "r.json"
    results.write_text(json.dumps(synthetic_payload()), encoding="utf-8")
    assert rp.main(["--results", str(results), "--stdout",
                    "--only", "configs,run_summary"]) == 0
    out = capsys.readouterr().out
    assert "### configs" in out and "### run_summary" in out
    assert "### memory" not in out


def test_main_rewrites_the_report_in_place(tmp_path, capsys):
    results = tmp_path / "r.json"
    results.write_text(json.dumps(synthetic_payload()), encoding="utf-8")
    report = tmp_path / "STAGE3A_REPORT.md"
    report.write_text(REPORT, encoding="utf-8")
    assert rp.main(["--results", str(results), "--report", str(report),
                    "--only", "configs"]) == 0
    text = report.read_text(encoding="utf-8")
    assert "old content that will be replaced" not in text
    assert "Prose that must survive untouched" in text
    out = capsys.readouterr().out
    assert "injected 1 table" in out
    # Only ``configs`` was requested, so nothing is left unplaced; a report whose
    # marker list disagrees with the generator is caught by the unused warning.
    assert "markers not found" not in out


def test_main_explains_a_missing_report(tmp_path):
    results = tmp_path / "r.json"
    results.write_text(json.dumps(synthetic_payload()), encoding="utf-8")
    with pytest.raises(SystemExit, match="write its prose first"):
        rp.main(["--results", str(results), "--report", str(tmp_path / "nope.md")])


def test_main_reports_a_second_run_as_already_current(tmp_path, capsys):
    results = tmp_path / "r.json"
    results.write_text(json.dumps(synthetic_payload()), encoding="utf-8")
    report = tmp_path / "R.md"
    report.write_text(REPORT, encoding="utf-8")
    args = ["--results", str(results), "--report", str(report), "--only", "configs"]
    assert rp.main(args) == 0
    capsys.readouterr()
    assert rp.main(args) == 0
    assert "already current" in capsys.readouterr().out


def test_the_real_report_contains_a_marker_for_every_table():
    """The shipped report and the generator must agree, or a table is silently lost."""
    report = rp.DEFAULT_REPORT
    if not report.is_file():
        pytest.skip("STAGE3A_REPORT.md not written yet")
    text = report.read_text(encoding="utf-8")
    for name in TABLE_NAMES:
        assert f"<!-- TABLE:{name} -->" in text, name
        assert f"<!-- /TABLE:{name} -->" in text, name


def test_every_figure_referenced_by_the_report_is_generatable():
    """A dangling image link is a broken deliverable (task section 8)."""
    import re

    from research.joint_w_m_optimization import stage3a_figures as fg
    report = rp.DEFAULT_REPORT
    if not report.is_file():
        pytest.skip("STAGE3A_REPORT.md not written yet")
    text = report.read_text(encoding="utf-8")
    referenced = set(re.findall(r"\(figures/([a-z_0-9]+)\.png\)", text))
    assert referenced, "the report must embed real figures, not only tables"
    assert referenced <= set(fg.FIGURES), sorted(referenced - set(fg.FIGURES))
