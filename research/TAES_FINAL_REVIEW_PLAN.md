# TAES final mathematical and experimental review plan

> **执行范围修订（2026-11-17）**  
> 本文件是较早的数学/实验审查备忘录，不再单独作为 Codex 执行授权。当前执行范围以 `research/taes_baseline_redesign/WM_TRANSFER_REVIEW.md` 和 `research/CODEX_TASK_TAES_FINAL_REVIEW.md` 为准。TAES 保持 samplewise 模型 `m ∈ Q^M` 与现有 `alpha=6` LS-EXPP-I Proposed；**不实现 B1/B2/B3/B4 或任何 Branch-and-Bound，也不引入分段矩阵 S、固定 B、固定 16 段或 blockwise-oracle control**。本备忘录 §2.3 中关于已知 block structure / 16×20 的控制实验建议已被明确撤销；其余数学审查内容仅在不与上述当前边界冲突时作为参考。任何 `alpha=0` Full-window Exact-ML 诊断都必须严格遵循最新 Codex task 的 Stage A/B 限制，不能自行扩展为正式实验或论文基线。  
> 
Status: review memo only. This document does not change the frozen solver, manuscript claims, or existing results.

Target branch: refactor/taes-paper-and-cleanup  
Reviewed head: 35618c8633cfdda3e2d4f4e27baf74d802a4e973  
PR #1 must remain open, draft, and unmerged.

## 1. Current assessment

The manuscript has a coherent physical model, a valid fixed-gain EXPP-I vertex proposition, a coarse-to-fine candidate-search receiver, a residual CNN, and a reproducible 13-page experimental draft. W-EXPP-II is explicitly out of scope for this TAES paper.

The next step is not broad rewriting. Resolve the following high-impact consistency and evidence questions first, then perform the final mathematical and editorial revision.

## 2. High-priority mathematical and implementation audits

### 2.1 Delay-simplex objective has an exact global solution

For fixed modulation, the current delay objective is

\[
\max_{u\in\Delta_L}|v^Hu|^2+\gamma\|u\|_2^2,\qquad \gamma\geq0.
\]

For any \(u\in\Delta_L\),

\[
|v^Hu|^2=\left|\sum_k u_kv_k\right|^2
\leq\sum_k u_k|v_k|^2
\leq\max_k|v_k|^2,
\quad \|u\|_2^2\leq1.
\]

A one-hot vector at \(k^\star\in\arg\max_k|v_k|^2\) attains both upper bounds. Hence a global solution is

\[
u^\star=e_{k^\star},\qquad k^\star=\arg\max_k|v_k|^2.
\]

Consequences:
- The positive-\(\gamma\) term does not change the global best-vertex ranking.
- The current projected accelerated-gradient iteration is only an approximate heuristic for a subproblem with a closed-form global solution.
- Compare exact gated correlation argmax against the current EXPP iteration using the same centre, gate, local candidate set, Top-K, and downstream modulation solver.
- Report raw-delay error and candidate recall, not only final receiver accuracy.
- If direct argmax is equivalent or better, replace the delay-EXPP iteration in the TAES main algorithm with direct correlation search. Retain EXPP-I as the modulation-relaxation method. Do not claim delay EXPP adds an independent global-optimization benefit.

The gate semantics must be identical: set correlations outside the current gate to ineligible (preferably negative infinity for argmax, not zero if zero could beat negative/zero scores); define tie-breaking deterministically.

### 2.2 Candidate recall and candidate ranking

The central search claim is that retaining multiple windows avoids irreversible commitment to one coarse peak. Quantify this directly.

For every outer iteration and every record, log:
- true delay in the full admissible set;
- whether it lies in the local radius set K_loc;
- whether it survives fast Top-K screening;
- whether it is selected after candidate-wise refinement.

Report local-window recall and Top-1/Top-4/Top-8 recall by SNR, as well as final exact-delay hit rate. Distinguish candidate-generation failure from candidate-ranking failure.

The current fast score uses a common modulation vector for all candidates:
\[
S_{\rm fast}(k)=|m^HX^Hy_k|^2.
\]
For fixed m, the denominator in the profiled gain score is constant across k, so this is a valid ranking surrogate.

However, after candidate-wise refinement, each candidate has a different continuous m_k. The current final score |m_k^HX^Hy_k|^2 is not normalized and can favour candidates with larger relaxed-vector norm. Compare at least:
1. current unnormalized correlation;
2. exact profiled data-fit improvement
\[
S_{\rm prof}(k)=
\frac{|m_k^HX^Hy_k|^2}{m_k^HX^HXm_k+\epsilon};
\]
3. full-record profiled residual plus the same quadratic variation term, using a consistent zero-stabilizer analytical expression for evaluation;
4. score after hard QPSK quantization and exact least-squares gain refitting.

Do not mix scores with different scales. If a score includes the EXPP penalty, use the same penalty convention and candidate-specific gain treatment for all candidates. Compare rankings and final receiver metrics.

### 2.3 Physical piecewise-constant RIS states versus samplewise optimization

The simulator creates 16 independent RIS states per 320-sample pulse, each held for 20 samples. The true sequence is blockwise constant, but the current solver optimizes 320 independent complex variables in D^320, with a first-difference quadratic prior.

This is not automatically an error: the samplewise model is more general and may intentionally avoid assuming known symbol boundaries. However, the paper must explain this modelling choice, and we should test whether using the known simulation block structure is materially better.

Implement an opt-in block-structured control:
\[
m=Rq,\quad q\in D^{16},
\]
where R repeats each block state over its 20 samples. Use the same observation model, gain update, QPSK projection, and comparable quadratic transition regularizer on q. Derive the correct gradient/Hessian and EXPP curvature threshold for q. Compare:
- samplewise relaxed m (current method);
- blockwise relaxed q (known block duration and alignment);
- optionally, a blockwise method with unknown block offset only if it can be formulated without changing the main task.

First use Oracle Window to isolate demodulation; then run the complete blind receiver. Treat blockwise knowledge as an explicit oracle/known-symbol-period condition, not as a free improvement. If it improves results, explain what prior knowledge is required. If not, keep the more general samplewise model and state why.

### 2.4 Complex gain phase

The observation model declares g in C, but the current synthetic generator uses a positive-real gain 10^(SNR/20). Test the model as written using

\[
g=10^{\mathrm{SNR}/20}e^{j\phi},\quad \phi\sim\mathcal U(-\pi,\pi].
\]

Keep signal magnitude and SNR unchanged. First test the mathematical solver without CNN. Then test CNN inference and, if necessary, train phase-augmented models. Report whether the fourth-power initialization and global-QPSK-phase ambiguity handling remain valid. Do not claim arbitrary complex-gain validation unless this experiment supports it.

### 2.5 EXPP-I modulation implementation

Retain the fixed-gain proposition, but keep its scope precise:
- It is a statement about a global minimizer of a fixed-gain, fixed-window penalized subproblem.
- It is not a global-optimality guarantee for the finite homotopy/alternating/candidate-search receiver.
- The current finite-step homotopy is an implementation choice, not the EXPP exact-penalty theorem itself.

Use the already completed Oracle Window diagnostics as evidence. Do not retune on the previously observed 1200-record test set. Any new selection must use a validation split and a fresh test seed range.

## 3. Experimental protocol for final confirmation

The old 9999–10198 test records have already been observed in multiple rounds. Keep them as historical matched diagnostics only.

For the final confirmation:
- use a new validation seed range, e.g. 120000–120049;
- lock all parameters and implementation hashes;
- use a disjoint new test range, e.g. 130000–130199, with 200 records per SNR;
- keep the six SNR values -4,-2,0,2,4,6 dB;
- compare the frozen reference receiver, direct-delay-argmax variant, any selected modulation variant, and CNN-assisted receiver;
- if blockwise and complex-gain-phase tests are included, report them as separate controlled conditions;
- report paired record-level and seed-cluster uncertainty;
- do not use the final test set for parameter, checkpoint, score, or model selection.

At least three CNN training initializations should be evaluated if CNN remains a central performance claim. Keep the same record-level train/validation split and report training-seed variability separately from test-record uncertainty.

## 4. Paper revisions after the audits

### Method
- Reconcile Algorithm 1 line-by-line with solve_joint, expp_1d, and ls_expp_i.
- Decide whether the delay EXPP block should be replaced by exact gated correlation argmax.
- Define candidate screening and refined candidate scoring separately.
- State exactly what is optimized continuously, what is hard-quantized, and when gain is re-estimated.
- Keep W-EXPP-II out of the TAES manuscript.

### Theory
- Keep the QPSK diamond geometry and fixed-gain strict-concavity proposition.
- State the parameter normalization relative to EXPP-I explicitly.
- Do not say that the penalty necessarily improves finite-iteration symbol accuracy.
- Do not claim global convergence of the outer alternating search.
- Revisit the complexity expression if direct argmax removes the I_E L log L term.

### Related work
The current manuscript has only two core references and needs a focused expansion. At minimum, evaluate and accurately position:
- K. Zhang, F. K. Coutts, and J. Thompson, “Blind Parameter Estimation for Passive Reception of Data Modulated LFM Waveforms,” IEEE TAES, 2024, DOI: 10.1109/TAES.2024.3445321. It addresses blind parameter estimation and symbol-rate estimation for data-modulated LFM, but does not appear to solve the same unknown RIS sequence plus integer-delay recovery problem. Read it fully before stating the distinction.
- H. Xu et al., “An Optimization-Based Deconvolution Approach for Recovering Time-Varying Phase Modulation Signal of Metasurface,” IEEE TAP, 2025, DOI: 10.1109/TAP.2025.3567818.
- Z. Guo et al., “Homotopy Manifold Optimization Algorithm for Extracting Multiplicative Phase Modulation Signals,” IEEE Sensors Journal, 2025, DOI: 10.1109/JSEN.2025.3582073.
- J. Liu et al., “Extreme Point Pursuit—Part I: A Framework for Constant Modulus Optimization,” IEEE TSP, 2024, 72:4541–4556, DOI: 10.1109/TSP.2024.3458008.
- J. Liu et al., “Extreme Point Pursuit—Part II: Further Error Bound Analysis and Applications,” IEEE TSP, 2024, 72:4557–4572.

Add only references that are actually discussed in the text. Do not pad the bibliography. Verify metadata and distinguish prior phase-recovery, blind LFM parameter estimation, conventional synchronization, and the present joint blind synchronization/demodulation problem.

### Experiments and limitations
- Report candidate recall.
- Report the ranking-score comparison.
- Report the complex-gain phase test if completed.
- Clarify that the current 1200-record extension is a previously observed test set.
- Clarify that CNN currently has one training initialization unless the multi-seed study is completed.
- Keep nonideal RIS measured data and Doppler as future work; do not expand the current mathematical model.
- Do not add W-EXPP-II to the paper.

## 5. Deliverables and workflow

1. reports/taes_final_review/IMPLEMENTATION_AUDIT.md: exact source-to-equation-to-algorithm mapping and identified discrepancies.
2. reports/taes_final_review/EXPERIMENT_PROTOCOL.json: frozen seeds, methods, budgets, and configurations.
3. New per-record JSONL and summaries under results/taes_final_review/.
4. Candidate recall and candidate-score ranking diagnostics.
5. Optional blockwise and complex-gain-phase experiment results.
6. Updated English and Chinese manuscripts, only after the experiments are reviewed.
7. Recompiled 13-page-or-so PDF, PDF text inspection, figure and bibliography checks, and full test report.

Commit in small logical units on refactor/taes-paper-and-cleanup. Do not modify main, do not merge PR #1, and do not modify the independent W research branch. Do not overwrite frozen historical results. If a proposed experiment is not feasible, document why rather than silently omitting it.
