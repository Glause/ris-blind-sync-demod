# Phase 1 — TAES source-to-paper implementation audit

Audited baseline: **856170c6a98d47c407047811940c8c7827e8419d** on
`refactor/taes-paper-and-cleanup`. PR #1 was checked through GitHub: Open,
Draft, unmerged, head 856170c. The independent research branch remains at
`0612f65cf9d427eb2423a5380885fd014702b46e`. No production code, manuscript,
checkpoint, historical result, main, or independent research ref is changed in
Phase 1. Both final-review instruction documents were read completely first.

Status convention: PASS = mathematical/source agreement in the stated scope;
FAIL = an identified omission or discrepancy; OPEN = empirical evidence or a
prespecified decision remains necessary. PASS does not mean an experiment ran.
The accompanying equation inventory covers every displayed equation, including
unlabelled displays; source locations below are one-based at the frozen baseline.

## 1. Findings and required decisions

| Item | Status | Finding and action after this audit is committed |
|---|---|---|
| Fixed-gain modulation gradient/proposition | PASS | Complex conjugation, Hessian, projection and sufficient threshold agree. Scope is global minimizers of a fixed-g/window subproblem only. |
| Delay optimum characterization | FAIL (incomplete method justification) | Manuscript correctly identifies vertex maxima and vertex ranking but does not use the immediately available exact argmax. Compare the native iteration with exact argmax inside the SAME gate before deciding. |
| Gate semantics | PASS / OPEN edge handling | Source masks v outside the gate, projects onto the full simplex, and returns centre on tiny energy. Direct must make excluded indices ineligible, preserve the tiny-energy fallback and explicitly define ties. |
| Common-m fast score | PASS | Its denominator is constant across candidates even when m is relaxed. Variable norm across outer rounds does not invalidate the within-round ranking. Current screening prose is unnecessarily weak on this point. |
| Candidate-specific final score | OPEN | Raw correlation ignores candidate-dependent m norm. Paper already labels it heuristic. Compare four explicit scores; no automatic replacement. |
| Candidate recall | FAIL (evidence missing) | No per-outer local/Top1/4/8 truth-recall summary. Existing trace supports reconstruction but lacks failure decomposition. Add diagnostics before performance claims. |
| Samplewise versus true block structure | OPEN | Simulator has 16 independent 20-sample states; solver has 320 free complex coordinates. This is an intentional possible relaxation, not an exact block constraint. Test an explicitly privileged block control. |
| Complex gain coverage | FAIL (coverage only) | Solver and mathematical model support complex g, while generator uses positive real g only. Mathematical scope is valid; arbitrary-phase empirical robustness is unverified. |
| CNN multi-seed design | FAIL (API suitability) | train(seed) also changes record split. Varying that argument alone cannot isolate initialization variability. Freeze split IDs separately from initialization/shuffle/dropout seed. |
| Historical test status | PASS | Experimental section explicitly calls 9999–10198 previously observed. New confirmation must use 130000–130199, selected only using validation. |
| Joint global convergence | PASS | Manuscript does not claim it; maintain this limitation after revisions. |

## 2. Physical model and objective mapping

`simulation.py:8–21`, `config.py:7–16` implement the LFM reference, N/M, chirp
rate and zero default Doppler. The notation uses floor while actual code uses
`np.fix`; these agree for positive quantities. Delays are returned one-based
at `simulation.py:60`; `experiments/evaluate.py:41` subtracts one. The solver
and paper are zero-based. Range is generated on [5,6) km, not uniformly over
all legal integer delays. Noise at `simulation.py:51` has unit complex variance.

Alphabet and insertion equations correspond to `simulation.py:23–48` and
`core.py:9–16`. P_k is conceptual; the implementation stores Y columns instead.
The candidate model y_k=gXm+n is exact only for the true aligned window, as the
paper says. Gaussian likelihood and the full-record joint estimator are model
definitions, not an optimization program solved exactly by solve_joint.

The complex-gain profile and ambiguity are correct: with t=Xm, c=t^H y_k and
d=t^H t, g=c/d (d>0), and the exact full-record residual is
`||y||²-|c|²/d`. The implementation uses d+1e-8 at `core.py:150–151,175–176`.
This is a stabilized update (equivalently a tiny ridge if the objective includes
that ridge), not literally the epsilon=0 profile minimizer. Do not mix a
finite-epsilon g with an epsilon=0 minimum-residual identity.

For fixed m, d is independent of k; fast correlation is therefore exactly the
same ranking as its profiled score. For refined m_k, d_k varies. The distinction
is within-candidate versus across-candidate normalization, not discrete versus
continuous m alone.

## 3. Modulation EXPP-I audit

`core.py:128–136` is D^H D with endpoint diagonal 1, interior 2 and off-diagonal
-1, with no terminal penalty. `core.py:147–169` implements

    F=.5||y_k-gXm||² + alpha/2 ||Dm||² - lambda/2 ||m||²,
    H_g=|g|² X^H X + alpha D^H D,
    grad_m F=H_g m-conj(g)X^H y_k-lambda m.

The linear term in the paper's quadratic form is correctly conjugated. The
gradient convention is 2*dF/dm*, consistent with real stacked coordinates.
Diamond rotation and box clipping at `core.py:154–156,171–174` are the exact
Euclidean projection, coordinate by coordinate. Hard quantization is
`core.py:33–44`, including a valid +1 convention for zero signs.

The fixed-gain proposition is correct: lambda>lambda_max(H_g) makes the
quadratic strictly concave over the compact polytope, forcing global minimizers
to vertices. The source penalty coefficient is half the repository coefficient:
lambda_repo=2 lambda_EXPP-I for f-lambda_EXPP-I||m||². No exactness or global
convergence guarantee transfers to finite alternating gain updates.

`C_g=|g|² max|x|²+4alpha+1e-8` bounds lambda_max(H_g).
`core.py:152,159–176` uses rho=linspace(-1,5,60), lambda=rho*C_g/2-1,
ONE modulation PG step per lambda, 60 steps per gain pass, two passes.
Each pass holds g fixed, recomputes curvature, resets the schedule, and updates
g after the final modulation step. The terminal threshold statement applies to
the pre-gain-update fixed-g problem. The final reported gain changes afterward;
do not apply that threshold to the new g without recomputing H_g.

The projected step denominator C_g+abs(lambda)+1e-8 is a valid conservative
fixed-parameter gradient norm bound, including in indefinite regimes. This
does not imply cross-lambda or cross-g descent. Fourth-power initialization
at `core.py:58–66` estimates arg(g) modulo pi/2 when aligned and noiseless,
but its raw sign vector generally lies outside the diamond. Feasibility begins
after the first projection; this is explicitly disclosed in the manuscript.

OPEN mathematical limitation: with free, unbounded g and no norm penalty, a
relaxed m can scale down while g scales up. The stabilizer limits the literal
numeric update but does not justify identifying the unregularized joint
relaxation with a coercive discrete estimator. Keep fixed-gain theorem scope.

## 4. Delay EXPP versus exact argmax

`core.py:86–125` forms v=Y^H(x*m), zeroes indices outside |k-centre|<=G,
initializes u and the extrapolated q at e_centre, and takes 60 accelerated
steps. Initial gamma=1e-4||v_gate||², multiplied by 1.2 each step and capped
at 2||v_gate||². The ascent sign/conjugation, step denominator and FISTA-style
extrapolation match the displayed update. This is a finite nonconvex heuristic.

For real u in the simplex and gamma>=0,

    |v^H u|² <= sum_k u_k |v_k|² <= max_k |v_k|²,
    ||u||²<=1.

The best vertex attains max|v|²+gamma, so the exact solution is argmax|v_k|².
Gamma does not alter the globally optimal vertex ranking. This is a proof, not
a new empirical result; no change to the default algorithm is made here.

Phase 2 comparison must keep current centres, G=floor(M/2)=160, full correlation
formation, local H=8, K=8, initial m, gain updates, modulation solver and all
outer budgets identical. Excluded gate indices receive -infinity when selecting
the direct peak. If gated energy<1e-20, preserve the centre fallback (also a
valid tied optimum). Nonzero ties get a deterministic smallest-index direct
argmax; native EXPP output and native screening order remain frozen controls.

The existing NumPy argsort in `candidate_search.py:21` does not specify a stable
equal-score tie rule. Preserve it for exact frozen replay, and predefine an
explicit index tie rule for new controlled variants. Do not misdescribe masking
v as restricting the feasible simplex support.

## 5. Candidate diagnostics and score definitions

`candidate_search.py:18–21` creates the clipped integer local set, computes a
common-m score, and keeps min(K,|local|) candidates. `:26–37` independently
reinitializes EVERY candidate, calls the same two-pass LS solver, then picks
strictly larger raw correlation. The first candidate encountered wins exact
refined-score ties. Current trace at `:38–39,83–85` saves candidate indices,
fast/refined scores and u, but does not compute truth recall or conditional
ranking-success probabilities.

Let t_k=Xm_k, c_k=t_k^H y_k, d_k=||t_k||², d_k>0. Compare, all maximized:

1. raw: |c_k|² (frozen heuristic);
2. stabilized profile improvement: |c_k|²/(d_k+1e-8);
3. negative full-record regularized profile residual:
   `-.5*(||y||²-|c_k|²/d_k)-alpha/2*||Dm_k||²`, exact epsilon=0 evaluation;
4. hard-quantized exact-gain profile: |c_h|²/d_h, equivalent to negative
   full-record hard residual, with m_h=Quantize_Q(m_k), d_h=M for unit x.

Treat d=0 explicitly, using zero improvement and full-record energy residual.
Do not divide only one of the four scores by an unrelated normalization. Do
not use a finite-epsilon profile identity as the exact regularized score.
No candidate-specific EXPP coefficient is included in these ranking controls.

Log each outer iteration's admissible/gated/local membership, Top1/4/8 recall,
actual selected K membership, and final refined selection hit. Local miss is
generation failure, loss during screening is screening failure, and wrong
selection despite truth surviving is ranking failure. Separately report raw
delay MAE/hit and final output MAE/hit. Ranking frozen shared candidate fits
isolates score choice; full receiver reruns are additionally required because
scores change the next round's m and centre.

## 6. Samplewise and blockwise control derivation

`simulation.py:28–45` has J=16 blocks, b=20 samples each. `ls_expp_i` optimizes
M=320 sample values with a quadratic variation prior, not a 16-state equality
constraint. The current paper states the generator's blocks but must explicitly
explain why the estimation domain is more general.

For the privileged known-alignment control let R repeat q_j b times, m=Rq.
Then R^H R=bI, and D_M R has exactly one nonzero block jump at each boundary:
`R^H D_M^H D_M R=D_J^H D_J`. The exact pulled-back fixed-g objective is

    .5||y_k-g X Rq||²+alpha/2||D_J q||²-lambda_q/2||q||²,
    H_q=|g|² R^H X^H X R+alpha D_J^H D_J,
    grad_q=H_q q-conj(g) R^H X^H y_k-lambda_q q.

If matching the samplewise penalty literally, lambda_q=b*lambda_m. A separately
curvature-normalized q continuation instead uses its OWN lambda_q and bound
`C_q=|g|² max_j sum_(i in block j)|x_i|²+4alpha+eps`.
These are different normalization conventions and must be specified before
validation, not mixed after test. The vertex threshold is
lambda_q>lambda_max(H_q), projection is the same QPSK diamond in 16 components,
gain is computed from t=XRq, and the returned sequence repeats q over b samples.
Compare identical numbers of gain passes/PG updates while recording different
variable counts and FLOPs; this is a known-symbol-duration/alignment control,
not an unqualified improvement or a change to the main physical model.

## 7. Complex gain phase and CNN stability

`simulation.py:50–52` contains no phase draw. Preserve its noise samples and
gain magnitude for paired phase controls; construct a separate signal component
times exp(j phi), using an independent predetermined phase RNG so original
range, block states, and noise stay matched. Do not rotate the whole noisy
record and call it unchanged-noise pairing. First evaluate math-only, then
the frozen CNN, then validation-selected phase-augmented controls if required.

With perfect alignment/no noise, (g*m)^4=g^4, giving phase modulo pi/2. This
analytical invariance of initialization does not prove invariance of finite
optimization or an IQ CNN. Four-way phase alignment (`core.py:47–55`) removes
QPSK ambiguity, not arbitrary residual phase errors.

`features.py:5–23` is shared in training and inference: shifted zero-extended
reference, centre k+M//2, zero-padded 2x321 IQ context, one joint population
mean/std. `inference.py:17–24` predicts 17 classes, subtracts 8, and clamps
delay to [0,N-M]. `experiments/evaluate.py:49–60` reinitializes/reruns the same
LS solver and quantizer after correction. Algorithm 2 matches these operations.

`train.py:53–58,70–83,94` couples split permutation and initialization to one
seed. Multi-initialization control must reuse exact frozen train/validation
record IDs, feature tensors, labels, optimizer settings, epoch count and view
budget, varying only initialization/shuffle/dropout RNG. Existing cached resume
assertions prevent simply changing seed on the old entry point. Use isolated
new outputs; never overwrite checkpoint directories. Three fixed seeds and
validation-only epoch selection are required; record uncertainty is not
training-seed uncertainty. Original training labels clip residuals to [-8,8]
and the raw training centre uses 30 EXPP steps (`train.py:36–43`).

## 8. Algorithm 1 line-by-line source map

| Algorithm operation (TeX line at baseline) | Source | Status |
|---|---|---|
| Require/Ensure (200–201) | candidate_search:43–47,88–95 | PASS; source also returns continuous m/u/score |
| L and Y (202) | core:9–16; candidate_search:59 | PASS |
| STCI (203) | core:69–83; candidate_search:63–67 | PASS for M320; see Q=1 caveat below |
| Fourth-power initial m (204) | core:58–66; candidate_search:68 | PASS; initially possibly infeasible |
| A outer loops (205) | candidate_search:74 | PASS, A=3 |
| v and gate (206) | core:96–99; candidate_search:76–77 | PASS; gate radius implicit in algorithm input |
| u/q/t/gamma (207) | core:100–111 | OPEN minor pseudocode omission: zero-energy centre shortcut |
| Delay inner loop/update/momentum (208–210) | core:113–121 | PASS; finite 60 steps, no global convergence |
| Gamma cap (211) | core:122–123 | PASS |
| Raw index (213) | core:125 | PASS |
| Local set (214) | candidate_search:18–19 | PASS |
| Top-K (215) | candidate_search:20–21 | PASS; use min(K,local size), tie underspecified |
| Best score initialization (216) | candidate_search:24 | PASS |
| Candidate loop and reset (217–219) | candidate_search:26–30; core:149–151 | PASS |
| Gain-pass/inner loops (220–225) | core:159–174 | PASS; add explicit C_g refresh per pass in future pseudocode |
| Gain refresh (227) | core:175–176 | PASS |
| Refined score (229) | core:180–182; candidate_search:31 | PASS heuristic, OPEN normalization study |
| Selection and next state (230–232) | candidate_search:36–37,80–82 | PASS; continuous m carried forward |
| Hard output/return (235–236) | candidate_search:88–95; core:33–44 | PASS; quantization after search, not between AM rounds |

Additional boundary caveat: STCI Q=1 branch uses cumulative sums, not length-one
moving sums (`core.py:79–80`). It does not affect M=320/Q=6; preserve frozen
reference and describe/report any general-purpose correction separately.

## 9. Complexity, bibliography, bilingual and release gates

Current complexity correctly includes Y O(ML) memory, full correlation O(ML),
delay O(I_E L log L), local screening and K candidate LS refinements. If exact
delay argmax is selected, remove only the iterative delay term and add O(L)
peak selection; full Y/correlation cost remains unless separately changed and
validated. The fixed-size CNN feature/inference and one extra LS solve remain.

English and Chinese describe the same baseline model/schedule and historical
headline numbers. No fresh confirmatory data or multiple training seeds exist
on this TAES branch yet. Reconcile both after new evidence is reviewed; no
conclusions are pre-edited in Phase 1. All displayed formula mappings are in
`EQUATION_INVENTORY.md`; including model/theorem/metric formulas that are
analytical statements rather than implemented subroutines is intentional.

Related Work currently has only the two metasurface phase-recovery references.
Full-text reading and verified metadata for the listed TAES/TAP/Sensors/EXPP
papers are Phase 4 work. Do not invent distinctions from titles/abstracts.

Phase 2 gate: this audit must be committed first; then isolated experiments,
finite-difference tests for the block objective, validation-only selection,
committed protocol/code/checkpoint hashes, fresh test evaluation, and paired
seed-cluster statistics. Do not import or modify independent W research work.
