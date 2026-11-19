# Reproduce the locked campaign

This is an already observed confirmation set. Reuse is replication, never a new
unseen confirmation experiment. Do not run freeze again to choose another seed
interval; use the committed `locked_config.json` and input manifest.

Environment: Python 3.11.15, NumPy 2.2.6, SciPy 1.15.3, Numba 0.68.1,
llvmlite 0.50.0, PyTorch 2.10.0+cu128 (inference here used CPU).
`validation/execution_environment.json` lists all distributions and BLAS libraries.
The six original checkpoints must remain at their recorded paths; hashes and
training provenance are in the lock and validation/checkpoint_gate.json.

## Restore exact raw independent outputs

From the repository root (the archived paths are relative to the campaign root):

```sh
for archive in results/taes_baseline_redesign_campaign_4f604720fec2/independent_archive/*.tar.xz; do
    tar -xJf "$archive" -C results/taes_baseline_redesign_campaign_4f604720fec2
done
```

Each archive contains one `independent/*.json` and matching `.npz`, with member
hashes in independent_archive_manifest.json. All files were byte-verified before
delivery; the uncompressed originals were retained locally. In a fresh clone,
restore only into a previously absent independent directory, rather than
overwriting local modified raw outputs. The post-lock exploratory validation
audit is separately archived as validation_postlock_audit.tar.xz and has its own
member manifest; it is not part of the formal test results.

## Replicate the statistical analysis without replacing delivered outputs

Set numerical thread variables before importing numerical libraries:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:src
```

Create a new, absent replay directory under results. Link/copy `cases`, `base`,
`independent`, `validation`, `input_manifest.json` and `locked_config.json` into
it from this campaign. Do not copy the existing analysis directory. Then run:

```sh
python -m research.taes_baseline_redesign.campaign_driver analyse \
  --folder results/YOUR_ABSENT_REPLAY_DIRECTORY \
  --lock research/taes_baseline_redesign/configs/campaign_locked_4f604720fec2.json
python -m research.taes_baseline_redesign.render_campaign_report \
  --folder results/YOUR_ABSENT_REPLAY_DIRECTORY
python -m research.taes_baseline_redesign.describe_campaign_outputs \
  --folder results/YOUR_ABSENT_REPLAY_DIRECTORY
```

The frozen solver/statistics hashes are checked at entry. Output writes are
exclusive. Bootstrap: 10000 draws, seed1729; optimizer/training seeds are nested
within signal records; pooled clusters preserve all SNRs sharing a record seed.
All 8 prespecified primary tests remain in the Holm family. FINAL_REPORT.md is
the formatted role-separated presentation; the original machine REPORT.md and
JSON are retained unchanged.

## Rerun inference, if explicitly needed for replication

Use another absent directory containing the same frozen cases, manifest and
lock, but no base/independent outputs. The frozen driver `base` and `independent`
stages accept `--folder`, `--lock` and `--workers 24`. This is expensive and not
required to inspect or recompute the published statistics. Keep the recorded
CPU affinity and one thread per worker; timings will depend on host contention.
Never relabel these reused signals as a fresh test set, and never tune on them.

## Limits that must travel with the results

Natural AM/EXPP results use 78 records per SNR/phase, fixed-window NLP 3; budget
runs use the full set. Full scan means 2881 legal windows, not joint optimality.
Trust-constr is a local inner-solver control; attempted homotopy completion does
not mean every stage converged. Proposed has a fixed full schedule, not a strict
per-record low-budget deadline. Memory is 10ms sampled process RSS. Original
validation selection used only one independent record-seed cluster; the later
nine-seed sensitivity audit did not change any frozen choices. See the author
review report for the consequences and observed GA sensitivity.
