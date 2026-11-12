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
1. The two EXPP papers are identified by their original public PDF URLs. Their PDF bytes are not yet committed because the connected-browser session did not expose downloadable files and this environment could not reach the source host. Codex should download the exact upstream PDFs into research/references/ on the research server, verify them, and commit them on this branch.
2. The Yuque note was transcribed from the accessible page text. Its embedded figures were not available as original image files in this session; the source URL and figure descriptions are retained.
3. The current EXPP-I ablation is an observation about the current finite-iteration implementation and tested configuration. It is not evidence that EXPP exact-penalty theory is invalid.
4. The EXPP-II W formulation is a research candidate, not a validated improvement over the existing low-dimensional start-index/simplex formulation.
5. New experiments must use fixed matched records, preserve existing frozen artifacts, and write to a new experiment directory. Do not alter the default solver preset or overwrite prior results.

## Branch
research/expp-i-ii-window-search

Base snapshot: open PR #1 head at the time this handoff was created.
