# Reproduction and scope

Original branch baseline: `856170c`; audit-only commit: `90d337a`; test-before
generation lock: `6fcc4ee`; confirmation results: `c3f59a9`; release-preset
implementation: `ce65d82`; bilingual manuscript: `c206dde`. Later QA commits
do not change the frozen experiment outcomes. Bare Python solver/A2 remains
historical; CLI and explicit `TAES_FINAL_PRESET` select the confirmed method.

## Environment

Commands are from repository root unless stated otherwise. Python executable:
`/home/gzh/miniconda3/envs/radardiffusion/bin/python` (Python3.11.15,
NumPy2.2.6, PyTorch2.10.0+cu128). Set:

```sh
export PYTHONPATH="$PWD:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR=/tmp/taes_final_review_mpl
```

The mathematics is CPU float64/complex128. Throughput uses8 processes. CNN
training uses the available RTX4090 at `cuda:1` and strict deterministic
algorithms. The sole training pooling substitution is an exact fixed-length
equivalent (80 samples to16bins = disjoint MaxPool5); the original inference
class/parameter keys are unchanged. The failed adaptive-pool CUDA attempt and
equivalence gate are retained, not hidden. CPU timing is a separate pinned
single-thread pilot after throughput jobs.

## Clean independent reproduction

Do not run writers over the archived canonical output. They deliberately refuse
existing files. Use a new sibling under `results/`, keeping the two-level layout
needed by the frozen historical-checkpoint lookup. The wrapper changes the
output location without editing the pinned scientific modules:

```sh
python -m reports.taes_final_review.reproduce --output results/taes_review_replay run validation
python -m reports.taes_final_review.reproduce --output results/taes_review_replay cnn_study prepare
python -m reports.taes_final_review.reproduce --output results/taes_review_replay cnn_study train
python -m reports.taes_final_review.reproduce --output results/taes_review_replay evaluate_cnn validation
python -m pytest -q tests reports/taes_final_review/test_audit.py
python -m reports.taes_final_review.reproduce --output results/taes_review_replay lock
```

COMMIT the new protocol/selection/lock/checkpoint hashes before any test command.
The original run did this in6fcc4ee. The wrapper retains pre-lock input snapshots
when needed so the unchanged frozen lock module can independently regenerate
and verify them. It never deletes or replaces old experiment arrays.

```sh
python -m reports.taes_final_review.reproduce --output results/taes_review_replay run test
python -m reports.taes_final_review.reproduce --output results/taes_review_replay evaluate_cnn test
python -m reports.taes_final_review.reproduce --output results/taes_review_replay summarize
python -m reports.taes_final_review.reproduce --output results/taes_review_replay mean_seed_statistics
python -m reports.taes_final_review.reproduce --output results/taes_review_replay paper_data
```

The archived run used the same modules directly, with their canonical output
`results/taes_final_review`. No final-test score, model, initialization or K/H is
chosen after these commands. Random gain phase is independently seeded while
range/states/noise remain paired. Oracle outputs complete before each full
blind condition. All three CNN initializations share fixed record IDs.

## Actual release checks performed

```sh
python -m pytest -q tests reports/taes_final_review/test_audit.py
python main.py demo --snr 0 --seed 42
python main.py evaluate --samples 1 --seed-start 120049 --preset confirmed \
  --checkpoint results/taes_final_review/cnn_training/positive_real_init0/checkpoint.pth \
  --output results/taes_final_review/cli_smoke.json
python -m reports.taes_final_review.verify
python -m reports.taes_final_review.final_qa
```

These archived output paths already exist; do not execute them again over the
archive. Smoke evaluation uses validation identities and is a software-interface
check, not additional confirmatory evidence. The full verify command bitwise
replays frozen and released mathematical estimators, and checks saved outputs.
Old reproduction validators that assert historical manuscript numbers belong
to their original commits; they are not silently changed to accept new numbers.

## Paper and vector figures

The experiment plots were generated with `python -m reports.taes_final_review.figures`.
The Chinese update is reproducible from the preserved baseline by
`python reports/taes_final_review/sync_chinese_from_baseline.py`. It reads only
the fixed reviewed paper data, not a newly selected model.

From `manuscript/IEEE_TAES_regular_template_latex/` this host used:

```sh
XDG_CACHE_HOME=/tmp/ris-tex-cache /tmp/ris-tectonic/tectonic -C \
  -b http://127.0.0.1:18763/tex.tar -Z search-path=/tmp/ris-tex-check \
  --keep-logs --keep-intermediates pc_drlu_draft.tex
```

`-C` uses the existing official2022.0r0 bundle cache offline; no live loopback
server is needed after caching. Equivalent ordinary TeX workflow: pdflatex,
bibtex, pdflatex, pdflatex. Class, bst and official example remain byte-identical.
The UTF-8 override is only a Latin-1 copyright comment in the external algorithm
package, with non-comment bytes unchanged; `toolchain_comment_encoding.json`
records hashes. Build the two standalone TikZ sources from the figures directory,
then use `pdftops -eps` for EPS. Final PDF text, fonts, bounding boxes and page
rasters are in `qa/`; final compile is `compile_attempt9_final.txt`. The final
13-page revision adds the omitted block/raw interaction control; the preliminary
12-page PDF and plots are preserved as pre-correction artifacts.

## Artifact interpretation

- `test/*.inputs.npz`: actual matched arrays; per-method NPZ: final continuous m.
- `*.records.jsonl`: every method/record and its sample hash.
- `*.trajectories.jsonl.gz`: every outer round, gate/local sets, ranking,
  candidate norms/gains, all four scores and recall/failure flags.
- `cnn_datasets`: exact two-view features, labels, fixed split IDs and centres.
- `cnn_training`: all six weights, epochs and first-best validation selection.
- `uncertainty.json`/`all_metrics.csv`: all SNRs and fixed contrasts, paired CIs.
- `candidate_recall.csv`: every SNR and pooled seed-cluster recall by round.
- `cnn_seed_mean_statistics.json`: fixed-network record CIs and separate training SD.
- `latency`: complete raw pilot calls and per-SNR mean/P50/P95; no hard-RT claim.
- `verification.json` plus `final_qa.json`: independent replay, historical
  preservation, official-style hashes, final references and bilingual tables.
