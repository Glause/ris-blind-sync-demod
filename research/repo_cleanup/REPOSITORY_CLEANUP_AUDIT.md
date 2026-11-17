# Repository Cleanup Audit

Date: 2026-11-17. Repository: Glause/ris-blind-sync-demod.

## 1. Scope and safety

All four active branches were inspected: main, refactor/taes-paper-and-cleanup, research/expp-i-ii-window-search, and research/joint-w-m-optimization. Cleanup was limited to files that are unambiguously regenerable build products. No source, manuscript PDF, figure source, raw experiment input, per-record result, checkpoint, reference paper, or audit evidence was deleted.

No commit history was rewritten, no branch was force-pushed, and no branch was merged.

## 2. Safe cleanup completed

- Standardized .gitignore on all four branches to ignore Python caches, local environments, editor/OS junk, and regenerable LaTeX products (.aux, .bbl, .blg, .fdb_latexmk, .fls, .out, .synctex.gz, .toc, .lof, .lot, .bcf, .run.xml).
- Removed four tracked LaTeX cache files from main: pc_drlu_draft.aux, .fdb_latexmk, .fls, and .out.
- Removed two standalone-figure .aux cache files from the TAES branch.
- Preserved compiled_labels.aux files under reports because they are part of the compile/layout audit evidence.
- Preserved all .log files under reports because they document experiment and compilation provenance.

## 3. Repository size inventory

GitHub repository metadata reported approximately 3,662,862 KB (about 3.66 GB) at the time of inspection. Current tree blob totals before the small cache cleanup were:

| Branch | HEAD inspected | Files | Tree blob size |
|---|---|---:|---:|
| main | 507ef8c | 180 | 136,498,149 bytes (~0.127 GiB) |
| refactor/taes-paper-and-cleanup | bd18d24 | 10,719 | 3,177,080,041 bytes (~2.959 GiB) |
| research/expp-i-ii-window-search | 0612f65 | 11,550 | 1,537,440,806 bytes (~1.432 GiB) |
| research/joint-w-m-optimization | 9d27698 | 11,600 | 1,559,739,087 bytes (~1.453 GiB) |

These per-branch tree totals must not be added together as if they were separate physical copies: Git objects are shared across branches. They also do not equal the repository's full historical object database size.

## 4. Main size drivers (preserved)

### TAES branch

The largest tracked content is under results/ (about 3.06 GB in the inspected tree). It includes paired test inputs, record-level trajectories, independent campaign archives, failure cases, and other evidence required to reproduce the new TAES campaign. Additional large items include reference PDFs and compile/layout screenshots. These are not disposable caches.

### EXPP and W–m branches

The two research branches share substantial history and large experiment outputs. Notable files include approximately 37.8 MB per EPS matrix visualization in results/expp_diagnostics_20261113/figures/, tens-of-megabytes trajectory JSONL.GZ files, and NPZ input arrays. They are generated or derived artifacts, but some are the only preserved evidence for historical experiments. They were therefore not deleted.

## 5. Why the repository size has not materially decreased

Deleting files from the current branch tip does not remove the corresponding blobs from earlier Git commits. The repository still retains those historical objects. A material reduction requires one of:

1. moving large reproducible artifacts to Git LFS or an external immutable artifact store, then rewriting Git history to remove old blobs; or
2. creating a new clean repository/history and migrating only selected source, documentation, and required assets.

Either operation changes repository history and affects every clone, branch, open PR, and collaborator. It must not be performed implicitly. Before such a migration, create a verified backup/bundle, map every artifact to its provenance and reproduction command, agree on retention, then coordinate a single migration window.

## 6. Recommended next cleanup pass

1. Generate a duplicate-blob report by SHA across all branches; do not delete files solely because names or sizes match.
2. For each large EPS, verify whether an equivalent PDF/PNG and reproducible plotting source exist. Only then consider removing the EPS from the active tree; preserve source numeric data and the publication-format version actually used.
3. For large NPZ/JSONL.GZ/TAR.XZ files, identify whether each is raw input, a derived cache, a lossless archive, or the only per-record evidence. Keep raw inputs and unique evidence; migrate redundant derived caches only after hashes and reproduction scripts are verified.
4. Decide whether Git LFS or external artifact storage is acceptable. Do not rewrite history until explicitly approved.
5. Keep all branch boundaries: TAES changes only on refactor/taes-paper-and-cleanup; W–m/SPL changes only on research/joint-w-m-optimization; EXPP work only on research/expp-i-ii-window-search; shared baseline code only where intentionally maintained.

## 7. Cleanup commits

- main .gitignore and cache cleanup: ffa56a9, e8ea1af, 31634fc, b5dcb90, 0ff50f2.
- TAES .gitignore and standalone aux cleanup: bc10aa5, 7f806b7, 82a01cc.
- EXPP branch .gitignore: 710654c.
- W–m branch .gitignore: 3ee11fd.

All deletions in this pass were regenerable LaTeX caches only. Large scientific data and historical evidence remain intact.