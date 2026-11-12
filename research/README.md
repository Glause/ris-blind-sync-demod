# EXPP-I / EXPP-II Research Handoff

This directory collects the mathematical references, the original window-optimization idea, the current implementation audit, and the next controlled experiment plan. It is a research handoff for Codex and the paper revision; it does not change the frozen default solver or existing reported results.

## Contents
- references/EXPP_REFERENCES.md
- EXPP_I_THEORY_AND_CODE_AUDIT.md
- EXPP_II_WINDOW_MATRIX_FORMULATION.md
- OPTIMIZATION_WINDOW_ORIGINAL_NOTE.md
- EXPP_DIAGNOSTIC_EXPERIMENT_PLAN.md
- CODEX_TASK_EXPP_DIAGNOSTICS.md

## Important scope and status
1. The two exact author PDFs have now been downloaded and committed in `references/`, with extracted full text, SHA-256 checksums, and a download manifest. The original handoff documents below remain as historical research inputs; the source audit records corrections discovered by reading the papers.
2. The Yuque note was transcribed from the accessible page text. Its embedded figures were not available as original image files in this session; the source URL and figure descriptions are retained.
3. The current EXPP-I ablation is an observation about the current finite-iteration implementation and tested configuration. It is not evidence that EXPP exact-penalty theory is invalid.
4. The EXPP-II W formulation is a research candidate, not a validated improvement over the existing low-dimensional start-index/simplex formulation.
5. New experiments must use fixed matched records, preserve existing frozen artifacts, and write to a new experiment directory. Do not alter the default solver preset or overwrite prior results.

## Branch
research/expp-i-ii-window-search

Base snapshot: open PR #1 head at the time this handoff was created.

## Completed diagnostics (2026-11-13)

- [Exact source-to-code audit](expp_source_audit.md): equations, theorem assumptions, penalty normalization, stage solves, and the historical W-gradient conjugation discrepancy.
- [Frozen diagnostic protocol](diagnostic_protocol.json): validation-only selection and matched test records. The final-test lock was committed in `417911c` before evaluation.
- [Full experiment report](../results/expp_diagnostics_20261113/REPORT.md): Oracle modulation, delay initialization, blind synchronization, full-size W comparisons, uncertainty, runtime, and limitations.
- [Reproduction commands](../results/expp_diagnostics_20261113/COMMANDS.txt), [verification](../results/expp_diagnostics_20261113/verification.json), and [delay/resource verification](../results/expp_diagnostics_20261113/delay_and_resource_verification.json).
- [CPU/GPU hardware and concurrency](environment_expp_20261113.json): Xeon Gold 5317, RTX 4090 on `cuda:1`, and the distinction between concurrent throughput runs and the serial latency pilot.
- [PDF/EPS/PNG figures](../results/expp_diagnostics_20261113/figures/manifest.json); all final W matrices are retained losslessly in `window_test/matrices/` under the result directory.

All new implementations are isolated in `expp_diagnostics/`. The 120 protected source/result/checkpoint/manuscript files remain byte-identical. These experiments do not support replacing the default V3 with the tested W methods. The report separates finite-budget observations, source exact-penalty theorems, and the additional radar continuity/order constraints. No paper claims or production defaults have been updated.
