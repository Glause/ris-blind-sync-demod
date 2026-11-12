# EXPP-I / EXPP-II controlled diagnostic experiment plan

## 0. Rules
- Do not change the default V3 solver preset.
- Do not overwrite frozen results, checkpoints, or reports.
- Write all outputs under results/expp_diagnostics_YYYYMMDD/.
- Use matched records and identical initializations wherever possible.
- Tune on validation, freeze all parameters, then evaluate once on held-out test data.
- Record Git SHA, environment, commands, seeds, and checkpoint hashes.
- Separate oracle-window modulation diagnostics from end-to-end blind synchronization.
- Report objective values and symbol accuracy separately.

## 1. Stage A: faithfully audit and reproduce EXPP-I
Read the source PDFs and transcribe the exact penalty convention, homotopy initialization for convex/nonconvex objectives, projected update, step-size bound, stage-wise stopping rule, and initialization. Create expp_source_audit.md with page/equation/algorithm references.

### A1. Modulation EXPP-I
For fixed true delay and controlled gain initialization, compare:
1. lambda_zero: start at lambda=0, then increase into the exact-penalty region.
2. lambda_current: reproduce current V3 schedule exactly.
3. lambda_negative: current negative-start schedule as diagnostic.
4. lambda_fixed: fixed values just below and above the curvature threshold.
5. no_penalty: solve convex relaxed problem and hard-quantize.

For each schedule compare one step per continuation value, fixed inner steps (e.g. 5, 10, 25), and tolerance-based inner solves with a maximum cap. Use same oracle window, initial m, initial g, alpha, quantizer, and gradient-evaluation budget. Report equal-budget and equal-stage-count comparisons.

### A2. Delay-simplex EXPP-I
With known m and then estimated m, compare current small-positive gamma, theoretically convexifying negative gamma start, no gamma, and fixed positive gamma.
For real u, minimizing form is
-u^T Re(vv^H)u-gamma||u||^2.
Verify signs and curvature conditions before coding. Use current full-simplex projection/gate semantics; gate-restricted simplex is a separate ablation.

## 2. Stage B: isolate modulation from synchronization
Use true delay for all methods. Record unpenalized objective f, penalized F_lambda, normalized energy ||m||^2/M, distance to QPSK, global-phase-aligned symbol accuracy, projected-gradient mapping norm, gain error, runtime, and gradient evaluations. Keep final hard quantizer identical.

## 3. Stage C: full blind synchronization
After validation-based selection, embed the chosen variants in the full blind solver. Use the existing 1200-record test protocol only for final confirmation. Compare current V3, zero-start homotopy, negative-start homotopy, no modulation penalty, and best validation-selected EXPP-I. Report Delay MAE, exact hit rate, modulation accuracy, per-method conditional accuracy, common-hit-set accuracy, runtime, and paired/seed-cluster bootstrap intervals.

## 4. Stage D: EXPP-II window matrix W

### D1. Exact PPM model
For fixed m, t=Xm and f(W)=-|y^H Wt|^2.
PPM set:
U_NM={W in {0,1}^{N x M}: W^T1=1, W1<=1}.
Column-simplex relaxation:
U_tilde_NM={W>=0: W^T1=1}.
Implement exact EXPP-II penalty:
h(W)=M+||W1||^2-2||W||_F^2.
Verify analytical gradients against finite differences on small random matrices, and verify column-simplex projection.

### D2. Radar-structure variants
Compare W_PPM; W_PPM_TV with row-support TV gamma||D_N W1||^2; W_PPM_TV_ORDER with order penalty
p_ord(W)=sum_{j=1}^{M-1} sum_{i>ell} W_{i,j}W_{ell,j+1};
W_PPM_HARD with hard contiguous ordered extraction followed by the same LS-EXPP-I demodulator; and W_ORIGINAL as historical prototype.
For each report PPM penalty, hard row-support run count, collision rate, order violation, start-delay error, pulse-compression score, modulation accuracy.

### D3. Compare against 1-D delay simplex
The current legal contiguous-window set is {P_0,...,P_{L-1}}. Its convex hull is parameterized by W(u)=sum_k u_k P_k, u in Delta_L. Then W(u)^H y=Y u and |y^H W(u)t|^2=|v^H u|^2. This is a low-dimensional convex hull of contiguous, ordered windows. W-PPM is more general but may select non-contiguous or permuted samples. Do not assume it is superior.

## 5. Fairness
- Same signal generator, SNR normalization, records, seeds, and modulation solver.
- Same alpha, quantizer, and global-phase ambiguity handling when isolating window estimation.
- For W, measure relaxed localization and hard contiguous-window localization separately.
- Never tune parameters on the final test set.
- Report CPU/GPU separately, plus runtime and memory.
- Use paired bootstrap within SNR and seed-cluster bootstrap pooled across SNR.

## 6. Deliverables
- expp_source_audit.md with source page/equation references;
- frozen config JSON;
- per-record JSONL;
- summary JSON and confidence intervals;
- continuation traces;
- W heatmaps, row sums, support runs, order violations;
- PDF/EPS/PNG plots;
- REPORT.md with negative results and caveats.
Do not edit manuscript claims or default solver until the user reviews the report.
