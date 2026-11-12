# Sandbox — "next steps" exploration (isolated, non-polluting)

This folder contains throw-away experiments that test every "next step" listed in
`README.md` / `README_DK_NOTE.md`, **without touching the main workspace**. Nothing
here is merged back automatically; each finding carries an explicit recommendation.

Constraints honored (per request):
- **No workspace pollution.** All scripts, results, and checkpoints live under
  `sandbox/`. The only main-workspace files touched were two 0-byte stray redirect
  logs accidentally created under `results/` — already deleted. Verified clean.
- **Moving-target multi-pulse TBD skipped** (explicitly not needed).

Environment: Python 3.12.9, numpy 2.4.3, torch 2.10.0+cpu (no CUDA), 16 CPU cores,
Windows. Each experiment parallelizes over samples with `multiprocessing` (spawn).

---

## TL;DR — what to merge

| # | Change | Effect (validated) | Recommendation |
|---|--------|--------------------|----------------|
| 1 | **`n_starts` 3 → 1** | Exactly equivalent output, **2× faster** (102 s → 50 s / 1200 recs) | **MERGE** — free speedup, zero risk |
| 2 | **Mixture-trained CNN window head (no class weights)** = "V3" | **-4 dB m 47.5 → 66.2, hit 16.5% → 59%**; pooled(-4..6) 81.1 → 89.8 | **MERGE if a learned head is in scope** — headline win (see caveat) |
| 3 | **A2_FINAL math config** `alpha_tv=6, search_half=8, ls_outer=2, ls_inner=60, n_starts=1` | Math-only pooled **+1.78 (sig)**, **-2 dB +5.16 (sig)**, **0 dB +4.17 (sig)** | **MERGE only for the pure-math pipeline** — redundant once #2 is adopted |
| 4 | `search_half` 12 → 8 (subset of #3) | pooled +0.50 (sig), 0 dB +1.63 (sig) | Fold into #3 |
| — | `w_coh`, `w_ncoh`, `gate_ratio`, `expp_inner`, `am_iter≥3` | **DEAD** — zero effect over wide ranges | Do **not** sweep; optionally simplify code |
| — | CNN **matched-only** training ("V1") | **Harmful** — worst of all (−4 dB hit 26.5%) | Do **not** merge |
| — | CNN **class-balanced weights** | No measurable effect vs no-weights | Use simpler **no-weights** |

**The single most important result (Exp D):** the math tuning (#3) and the CNN (#2)
are **redundant, not additive**. The CNN alone lifts −4 dB from ~47 to ~66 regardless
of the math config; A2_FINAL's math-only advantage disappears after CNN correction
(pooled 89.4 for A2+CNN vs 89.8 for BASE+CNN — a wash within noise). **Pick one story:**
either ship the pure-math A2_FINAL config, or ship the CNN head on a simple math
backbone. Do not claim both gains stack.

---

## Experiment index

| Exp | Script | Question | Verdict |
|-----|--------|----------|---------|
| smoke | `smoke_test.py` | Does BASE reproduce the paper? | Yes — exact match |
| A | `exp_a_param_sweep.py` | Which of the 9 solver knobs matter? | 5 dead, `search_half`/`alpha_tv`/`top_k` live |
| A2 | `exp_a2_interaction.py` | Best joint config on the live knobs? | A2_FINAL joint 72.88 vs BASE 70.81 (40 seeds) |
| B | `exp_b_cnn_matched.py` | Fix CNN train/infer distribution mismatch? | **Mixture** training is the big win (60 seeds) |
| B2 | `exp_b2_cnn_validate.py` | Does mixture survive 200 seeds × 6 SNR? | Yes — V3 (no-weights) best |
| C | `exp_c_large_mc.py` | Is A2_FINAL real or 40-seed overfit? | Real — paired bootstrap significant |
| D | `exp_d_compose.py` | Do A2_FINAL math + mixture CNN stack? | **No — redundant** |

Run any of them (from `sandbox/`):
```powershell
python smoke_test.py
python exp_a_param_sweep.py
python exp_a2_interaction.py
python exp_b_cnn_matched.py
python exp_b2_cnn_validate.py
python exp_c_large_mc.py
python exp_d_compose.py
```
Long jobs: launch with `Start-Process python -ArgumentList '<script>' -WorkingDirectory
'<abs>\sandbox' -RedirectStandardOutput '<abs>\sandbox\results\<name>_stdout.txt'
-RedirectStandardError '<abs>\sandbox\results\<name>_stderr.txt' -NoNewWindow -PassThru`
(use **absolute** redirect paths, otherwise they land in the workspace root).
Results are written incrementally to `sandbox/results/*.json` (the reliable source;
the `_Tee` `*_log.txt` files get truncated by spawned workers re-importing `__main__`).

---

## Baseline reproduction (smoke)

BASE_PRESET (`common.py`) = paper Table I low-SNR config:
`alpha_tv=4, am_iter=3, expp_inner=60, gate_ratio=0.5, search_half=12, ls_outer=3,
ls_inner=40, top_k=8, n_starts=3`.

40 seeds (9999..), matches `README_DK_NOTE.md` / paper exactly:
- **-4 dB:** m = 54.38%, hit = 27.5%, MAE = 4.40
- **0 dB:** m = 87.24%, hit = 85.0%, MAE = 1.07

So the sandbox harness is a faithful reproduction rig — every delta below is real.

---

## Exp A — parameter sweep (40 seeds, joint = mean of −4 dB & 0 dB m%)

**Dead knobs (identical joint = 70.81 across the whole range):**

| knob | swept range | result |
|------|-------------|--------|
| `w_coh` | 0.0 → 1.0 (11 values) | all 70.81 |
| `w_ncoh` | 0.0 → 1.6 (7 values) | all 70.81 |
| `gate_ratio` | 0.25 → 1.0 (6 values) | all 70.81 |
| `expp_inner` | 20 → 180 (7 values) | all 70.81 |
| `n_starts` | 1, 2, 3, 5 | all 70.81 (wall 3.7 s → 11.0 s) |
| `am_iter` | 3, 4, 5 | all 70.81 (1, 2 slightly worse) |

Why `w_coh`/`w_ncoh` are inert (verified in `src/solve_window_v3_core.py`):
1. `score_window_fast` returns `s1 + w_coh*s2 + w_ncoh*s3`. The matched-filter term
   `s1 = |<y,x·m>|² ~ |g|²M²` (≈1e4–1e5) dwarfs `w_coh*s2` (s2 ≤ M = 320, so ≤ 64).
   The ranking is therefore insensitive to `w_coh`.
2. `score_window()` (the final / multi-start score) calls `score_window_fast(y_win,x,m)`
   **without** forwarding `w_coh`/`w_ncoh`, so those args never reach the final score.

`n_starts` is dead because the STCI top-peak ranking is stable — extra starts pick the
same winner. **But `n_starts=1` is 2–3× faster**, which Exp C confirms is exactly
equivalent on 200 fresh seeds. This is the one "dead knob" worth changing.

**Live knobs:**
- `search_half`: 8 best (joint 71.66), 6 → 71.36, 4 → 71.24, base 12 → 70.81, 16/24 worse.
  Narrower search = fewer wrong candidates.
- `alpha_tv`: non-monotonic / noisy at 40 seeds (4→70.81, 6→68.53, 8→69.43, 12→71.01).
- `top_k`: SNR tension — 3 best at −4 dB (55.33%), 17 best at 0 dB (90.73%), 8 best joint.

---

## Exp A2 — interaction sweep on live knobs (40 seeds)

2-D sweeps over `search_half × top_k × ls_outer/ls_inner × alpha_tv`, all with
`n_starts=1`. Best cell:

**A2_FINAL** = `alpha_tv=6, am_iter=3, expp_inner=60, gate_ratio=0.5, search_half=8,
ls_outer=2, ls_inner=60, top_k=8, n_starts=1`

- joint **72.88** vs BASE 70.81 → **+2.07**, and ~3× faster (n_starts 3→1).
- −4 dB 55.88 / 0 dB 89.89.

Caveat that motivated Exp C: at 40 seeds, neighbours jumped around (alpha_tv 5→47%,
6→55.9%), i.e. small-sample noise. Needed a properly powered re-test.

---

## Exp B / B2 — CNN window-correction head

**Problem** (`README_DK_NOTE.md`): `checkpoints_dk/cnn1d_v1.pth` is trained on centers
from a fast single-peak `k_raw`, but applied at inference on the full-solver `k_est`.
Distribution mismatch caps the gain.

Variants (1-D CNN, ±160-tap dechirped context → 17-way Δk∈[−8,8]):
- **V0 fast** — center = fast `k_raw` (reproduces the original training).
- **V1 matched** — center = final `k_est` (the "obvious" fix).
- **V2/V3 mixture** — 50% fast + 50% matched centers, each labeled vs its own center.
  V2 uses class-balanced weights; **V3 does not**.

### B2 result — 200 held-out seeds × 6 SNRs (test seeds 9999.., train seeds 20000..)

| model | pooled(−4..6) | low(−4,−2,0) | −4 dB m% | −4 dB hit |
|-------|--------------:|-------------:|---------:|----------:|
| math-only | 81.07 | 63.83 | 47.47 | 16.5% |
| **V3 mixture, no-weights** | **89.78** | **80.77** | **66.23** | **59.0%** |
| V2 mixture, weights | 89.64 | 80.50 | 66.34 | 57.0% |
| reference `cnn1d_v1` | 87.43 | 76.08 | 60.15 | 48.5% |
| V1 matched, weights | 85.36 | 72.29 | 56.70 | 26.5% |

Conclusions:
1. **Mixture training is a large, robust win** — confirmed on 200 seeds, not just the
   60-seed Exp B. −4 dB: 47.5 → 66.2 (+18.8); pooled 81.1 → 89.8.
2. **Class weights are irrelevant** (V3 ≈ V2, within noise). Use the simpler no-weights.
   (An earlier "weights hurt" hypothesis was wrong — mixture is the whole story.)
3. **Matched-only (V1) is actively harmful** — its data is ~58% Δk=0, so the net
   over-predicts 0 and hit-rate collapses to 26.5% (worse than the mismatched reference).
   Mixture fixes this by balancing classes (Δk=0 share drops, val_acc 0.93+).
4. **The CNN never hurts at high SNR** — 2/4/6 dB deltas are neutral-to-positive.

---

## Exp C — large-MC validation of the math config (200 fresh seeds, disjoint 50000..)

Paired bootstrap (2000 resamples) of `m_acc` difference vs BASE, per SNR:

| config | pooled Δm [95% CI] | −2 dB Δm | 0 dB Δm | sig? |
|--------|--------------------|----------|---------|------|
| FAST_EQUIV (n_starts=1) | +0.05 [0.0, 0.14] | 0.00 | 0.00 | no — **identical, 2× faster** |
| SH8_ONLY (search_half=8) | +0.50 [0.04, 0.97] | −0.02 | +1.63 | **yes** |
| **A2_FINAL** (atv6,sh8,lo2,li60) | **+1.78 [0.81, 2.71]** | **+5.16 [1.59, 8.82]** | **+4.17 [1.53, 6.94]** | **yes** |
| A2_FINAL_atv4 (atv=4) | +1.25 [0.41, 2.10] | +3.01 [ns] | +3.61 | yes (weaker) |

Verdicts:
- **`n_starts=1` is exactly equivalent** (byte-identical at −2/0/2/4/6 dB, +0.28 ns at
  −4 dB) and **2× faster**. Confirmed dead-knob → adopt for speed.
- **A2_FINAL is a real gain, not 40-seed overfit.** Significant at the target low-SNR
  regime (−2 dB +5.16, 0 dB +4.17). The A2 alpha_tv=6 choice also holds: atv6 > atv4.
- The "significant" negatives at 4/6 dB (−0.06, −0.02) are artifacts of near-zero
  variance at 99%+ accuracy — practically nil.

---

## Exp D — composition (does A2 math + mixture CNN stack?)

Retrained the mixture CNN (no weights) on **A2_FINAL** centers to keep train/infer
matched, then ran the full pipeline on 200 seeds × 6 SNRs, side-by-side with B2's
BASE+V3:

| SNR | A2 math | A2+CNN_D | BASE math | BASE+V3 |
|-----|--------:|---------:|----------:|--------:|
| −4 | 47.32 | 66.13 | 47.47 | 66.23 |
| −2 | 62.46 | 81.08 | 57.96 | **83.14** |
| 0 | 88.40 | **93.38** | 86.05 | 92.95 |
| 2 | 97.02 | 97.38 | 97.05 | 97.69 |
| 4 | 98.38 | 98.72 | 98.49 | 98.97 |
| 6 | 99.35 | 99.67 | 99.37 | 99.69 |
| **pooled** | — | **89.39** | — | **89.78** |

**Finding: the gains are redundant.** A2_FINAL lifts the *math-only* baseline (−2 dB
57.96 → 62.46), but after CNN correction the two pipelines converge (89.4 vs 89.8 — a
wash within noise; BASE+V3 even edges ahead at −2 dB). The CNN "washes out" the math
tuning: it recovers the window regardless of how good the math start was.

Implication: **do not present A2_FINAL and the CNN as compounding improvements.**
Choose the pipeline that matches the paper's story (see recommendations below).

---

## Final recommendation & merge plan (APPROVED — executed, see "MERGE EXECUTED" at the bottom)

Two coherent options; both include the free `n_starts=1` speedup.

**Option 1 — Pure-math pipeline (no learned head).** Lowest risk, keeps v3 "pure math".
- Change the low-SNR preset to A2_FINAL:
  `alpha_tv=6, search_half=8, ls_outer=2, ls_inner=60, top_k=8, n_starts=1`
  (keep `am_iter=3, expp_inner=60, gate_ratio=0.5`).
- Expected: math-only pooled +1.78 (sig), −2 dB +5.16, 0 dB +4.17, ~2× faster.
- Files: bump defaults in `src/solve_window_v3_solver.py` (`solve_joint`) and/or
  `src/run_solver_v3.py`; update Table I in the manuscript.

**Option 2 — CNN-augmented pipeline (biggest numbers).** Only if a learned window head
is in scope for the paper.
- Keep the math backbone simple (BASE with `n_starts=1`); the A2 tuning is redundant here.
- Adopt the **mixture, no-weights** CNN (V3). Replace `checkpoints_dk/cnn1d_v1.pth`
  with `sandbox/results/exp_b2_cnn_v3_mixture_noweight.pth`, and change the training
  data generator (`src/experiments/train_cnn1d_v3.py`) to mixture centers + drop class
  weights. Wire the head into the solver via the `cnn_correct` path in
  `src/experiments/test_cnn_e2e.py`.
- Expected: −4 dB m 47.5 → 66.2, hit 16.5% → 59%; pooled 81.1 → 89.8.

**Do not merge:** matched-only CNN (V1, harmful); class-balanced weights (no benefit);
any further `w_coh`/`w_ncoh`/`gate_ratio`/`expp_inner` sweeps (dead).

**Optional cleanup (independent of both options):** in `src/solve_window_v3_core.py`,
either forward `w_coh`/`w_ncoh` into `score_window()` or remove them from the tunable
surface, so the API stops exposing knobs that provably do nothing.

---

## Artifacts in `sandbox/results/`

- `smoke_baseline.json` — baseline reproduction.
- `exp_a_param_sweep.json`, `exp_a_stdout.txt` — Exp A sweeps.
- `exp_a2_interaction.json`, `exp_a2_stdout.txt` — Exp A2.
- `exp_b_cnn_matched.json`, `exp_b_ref_eval.json`, `exp_b_cnn_v{0,1,2}_*.pth` — Exp B.
- `exp_b2_validate.json`, `exp_b2_cnn_v3_mixture_noweight.pth`,
  `exp_b2_mixture_cache.npz` — Exp B2 (V3 = recommended CNN).
- `exp_c_large_mc.json` — Exp C (paired-bootstrap validation).
- `exp_d_compose.json`, `exp_d_cnn_a2_mixture.pth`, `exp_d_mixture_a2_cache.npz` — Exp D.
- `exp_e_wcoh.json` — Exp E (why the eq-15 coherence term `w_c·C(k)` is inert; see below).
- `exp_f_paper_numbers.json` — Exp F (every manuscript number under the merged config:
  40-seed Tables III/V-A + 200-seed paired-bootstrap CI table).
- `exp_g_ablation.json` — Exp G (Tables II & V re-run under A2_FINAL, single-process timing).

---

## ✅ MERGE EXECUTED (user approved "同意")

All four improvements were merged into the main workspace. The paper presents **two
parallel methods on one shared A2_FINAL backbone** — the pure-math candidate-search
solver (Sec. III/VI) and the mixture-trained CNN window-correction head (Sec. V-A) —
each evaluated on identical seeds. Per Exp D, the CNN gain is reported as
*math → CNN on the same backbone*, **not** as "A2 tuning + CNN stacking".

### Improvement 2 resolved — the eq-(15) coherence term is provably inert (`w_c = 0`)
Exp E (`exp_e_wcoh_derive.py`) confirmed three independent reasons the additive
`w_c·C(k)` term cannot help, so the paper now sets `w_c = 0` and drops it from eq. (15):
1. **Scale mismatch** — main term `s1 = |⟨y,x⊙m⟩|²` is `O(M²)`; `C(k)` is `O(1)`.
   Measured median `C/s1 ≈ 2e-5`.
2. **Redundant normalizer** — `|x|=|m|=1` and the window length is fixed, so `‖y_k‖²`
   is essentially constant over `K_loc` (CV < 1%); a demodulated normalized coherence
   is proportional to `s1` (Spearman > 0.999) and cannot change the retained set.
3. **The implemented `C(k)` never removes `m`** — it only dechirps, so it does not even
   rank the true window (Spearman ≈ 0 vs `s1`); inflating `w_c ≥ 1e4` *degrades* top-1
   hit (6 dB: 0.425 → 0.125). There is no useful `w_c`: small = drowned, large = harmful.

### Main-workspace files changed
**Code**
- `src/solve_window_v3_solver.py` — added `A2_FINAL_PRESET` const; `solve_joint` defaults
  bumped to A2_FINAL (`alpha_tv 4→6, ls_outer 1→2, ls_inner 20→60, top_k 5→8, n_starts→1`);
  `w_coh` default `0.2→0.0`.
- `src/solve_window_v3_core.py` — `score_window_fast` default `w_coh 0.2→0.0`.
- `src/run_solver_v3.py` — demo/eval now use `A2_FINAL_PRESET`.
- `src/experiments/compare_baselines.py` — `KW = dict(A2_FINAL_PRESET)` (Tables I & IV).
- `src/experiments/test_cnn_e2e.py` — BASE→A2_FINAL, checkpoint→`cnn1d_v2_mixture.pth`.
- `src/experiments/train_cnn1d_v3.py` — dataset now **mixture** (per case, two centers:
  fast `k_raw` + matched `k_est`, each labeled vs its own center), no class weights.
- `main.py` — `run_plots()` hard-coded figure data updated to the merged numbers.

**Checkpoint** — `checkpoints_dk/cnn1d_v2_mixture.pth` (NEW, val_acc **0.896**);
`cnn1d_v1.pth` was **not** overwritten.

**Manuscript** (`manuscript/IEEE_TAES_regular_template_latex/`)
- `pc_drlu_draft.tex` — eq. (15)/(16) (`w_c=0`, coherence term removed + justification);
  Tables I/II/III/IV/V refreshed; **new Table VI (`tab:ci`)** = 200-trial math-vs-CNN with
  95% paired-bootstrap CI; Abstract, Sec. V-A, protocol/runtime/ablation narrative, and
  "multi-start" wording (now `S=1`) updated.
- `make_figures.py` + `figures/*.eps` — all 5 referenced figures regenerated
  (method_comparison, snr_robustness, window_metrics, runtime_comparison, search_ablation).

### Headline merged numbers (40 seeds 9999.. unless noted)
- **Math (Table I/III):** m-acc `-4/0/6 dB = 55.88 / 89.89 / 98.12`; hit `32.5 / 90.0 / 97.5`.
- **Runtime (Table IV):** candidate-search ≈ **146 ms/rec** — now *faster* than V2 pure-math
  (≈253 ms) and ≈3.7× STCI+LS. (The tighter preset `n_starts=1, H=8` removed the old ~610 ms cost.)
- **CNN head (Sec. V-A):** val 89.6%; e2e `-4 dB = 70.84` (vs 55.88 math) on 40 seeds.
- **200-trial CI (Table VI):** math pooled **82.15 [80.78, 83.67]** → CNN **90.06 [89.10, 91.04]**
  (+7.91, non-overlapping); `-4 dB` **47.32 [44.5,50.2] → 67.98 [64.7,70.9]** (+20.66).
  Note the 40-seed `-4 dB` math point (55.88) sits *above* the 200-trial CI — the paper now
  states the 200-trial study governs the statistical claims.

### Verification
The delivered `pc_drlu_draft.pdf` was regenerated with `latexmk -pdf -g -shell-escape`
after the PDF viewer released its file lock: **exit 0, 0 undefined refs/citations, 0
errors**, table numbering resolved to I–VI (`tab:ci` = Table VI, so the hard-coded
"Table I/V" prose refs stay correct). Only the pre-existing 122-pt overfull at the
unfolding-loss equation remains. All temp `pc_verify.*` artifacts were removed.
