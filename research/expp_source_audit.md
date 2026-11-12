# EXPP source-to-code audit (2026-11-13)

## Sources and reading scope

The exact author-hosted PDFs named in `references/EXPP_REFERENCES.md` are retained
unchanged, each with 16 PDF pages. Page numbers below are the printed/PDF page
numbers (one based). `references/download_manifest.json` and `SHA256SUMS` identify
the precise bytes; sibling TXT files permit reproducible text searches. These
copies do not print journal volume/issue/pages/DOI on their first pages, so those
fields have not been inferred from their filenames.

Both first pages name Junbin Liu, Ya Liu, Wing-Kin Ma, Mingjie Shao, and Anthony
Man-Cho So. Part I is *A Framework for Constant Modulus Optimization*; Part II is
*Further Error Bound Analysis and Applications*. The audit focuses on Part I's
formulation, assumptions, exactness/local-exactness results, PG and homotopy, and
Part II's PPM/SAM bounds, proofs and numerical algorithm/stopping rules. Application
results for MIMO, clustering and ONMF are context, not claimed radar reproductions.

## 1. Formula, theorem and algorithm mapping

| Source location | Source statement, in our notation | Repository mapping and implication |
|---|---|---|
| I p.3, CM sets, item 2 | The source MPSK alphabet is rotated by pi/m | Axis QPSK here is a unitary rotation of source four-PSK. Geometry/exactness transfers under the rotation; do not equate coordinates literally. |
| I p.4, Eq.(8) | F = f - lambda_source norm(x)^2 over conv(V) | `ls_expp_i` uses F=f-lambda_repo norm(m)^2/2, hence lambda_repo=2 lambda_source. |
| I pp.4–5, Lemmas 1–3, Assumption 1, Theorem 1 | With gradient Lipschitz constant L, lambda_source>L/2 gives exact global penalization | For fixed gain, H_g=abs(g)^2 X^H X+alpha D^H D, L=lambda_max(H_g); repository threshold is lambda_repo>L. This is not a finite-iteration accuracy theorem. |
| I p.5, Eq.(9) | Projected gradient at fixed penalty, reciprocal step no smaller than a gradient Lipschitz bound | Research steps use 1/(C_g+abs(lambda_repo)+eps). The production formula is a conservative norm bound for fixed g/lambda. |
| I p.5, Sec.III-C | Convex f can start with zero penalty; a nonconvex f can be convexified by lambda_source<-L/2 | Fixed-gain modulation f is convex, so zero-start is the primary fidelity diagnostic. A negative start is not necessary for that subproblem. |
| I p.6, Algorithm 1, line 4 | Warm-start an optimization algorithm for each fixed penalty; then advance the penalty | Part I leaves the inner algorithm/stopping rule unspecified. One-step continuation is a truncated implementation, not evidence the theorem fails. |
| II pp.6–7, Sec.IV-A, Algorithm 1 | Separate penalty-stage and inner PG/MM loops; extrapolation is reset per stage | Unlike production, a penalty can receive multiple inner optimization updates before changing. |
| II p.7, stopping-rule paragraph | Inner: relative change below epsilon1 or iteration cap Lbar; outer: relative change, distance to V, or penalty cap | Research compares fixed step counts and tolerance-capped stages. Actual optimization and diagnostic gradient counts are recorded. A finite cap is never labelled convergence. |
| II p.7, MIMO example | A convex MIMO objective is initialized with lambda0=0.01 | Zero-start is permitted/recommended by I, not a universal mandatory rule obeyed by every numerical example in II. |
| I pp.9–10, Theorems 2–4, Eq.(24) | No universal squared-norm error bound for arbitrary CM sets; MPSK has a set-specific bound | QPSK has nu=1/sin(pi/4)=sqrt(2) for each component; vector bounds follow the product construction. Exactness assumptions must not be dropped. |
| I pp.11–12, Theorem 6 | Local solution correspondences require an error bound and penalties exceeding max(L/2,K nu), or K nu in the stated directions | Does not prove global homotopy convergence or joint gain/delay/modulation optimality. |
| II p.2, Eqs.(5)–(6) | PPM: binary column sums 1 and row sums <=1. SAM: column cardinalities kappa and row sums <=1 | W has N received rows and M ordered pulse columns. kappa=ones(M) reduces SAM to PPM. |
| II p.3, column-simplex definition | Drop the row-exclusivity constraint, keeping nonnegative unit-sum columns | Column-simplex projection alone does not produce a PPM. |
| II p.3, Theorem 1, Eqs.(10a,b) | dist(W,PPM) <= 11 sqrt(M) [M+norm(W1)^2-2 norm(W)_F^2] | The exact error-bound constant is 11 sqrt(M). h(W)=0 on this relaxation iff W is a PPM. No contiguity/order follows. |
| II pp.3–4, Lemma 1 and Eq.(12) | h(W)=norm(W^T W-I)_entrywise_L1 on the column-simplex domain | This identity is domain-dependent; extrapolated points can lie outside that domain. |
| II p.3, Eq.(11) | Minimize f(W)+lambda(norm(W1)^2-2norm(W)_F^2) | Omitting constant M does not alter optimization; retain it for feasibility diagnostics. |
| II p.4, Theorem 2, Eqs.(15a,b) | SAM error bound with nu=3 sqrt(1^T kappa) sum_j (1+2kappa_j)(1+sqrt(kappa_j)) <=18 kappa_max^2 M^(3/2) | For kappa=1 the sharper PPM-specific 11 sqrt(M) constant should be used. |
| II pp.1–2, general exact-penalty recap | If f is K-Lipschitz on the relaxed set, lambda>K nu gives global exactness | Numerical weights below this sufficient bound have no theorem-derived exactness guarantee; finite PG can fail even above it. |
| II p.7, PPM/SAM majorizer | u(W|W0)=norm(W1)^2-4 inner(W,W0)+2norm(W0)^2 | Keep the convex row term; linearize only the negative Frobenius term. For lambda>=0 this is a genuine majorant, touching at W0. |
| II pp.12–14, Appendices A–C | Rounding, a local small-error condition and a diameter bound establish the PPM/SAM global error bounds | They establish distances to assignment sets, not distances to contiguous ordered pulse windows. |

Here K in exact-penalty theorems denotes objective Lipschitz continuity, whereas
L denotes gradient Lipschitz continuity; neither is the top-K screening parameter.

## 2. Production snapshot and differences to investigate

The immutable source baseline is research handoff commit `4fdc976`, whose active
solver is unchanged from the preceding matched experiment. A separate hash
snapshot will cover all old source/results/checkpoints/manuscript files.

- Production modulation: alpha=6; two gain passes; 60 modulation updates per pass;
  rho=linspace(-1,5,60); lambda_repo=rho*C_g/2-1. Its first value is negative even
  though the fixed-gain unpenalized objective is convex. Each penalty gets one
  projected step. The schedule resets after each gain update.
- Production initialization can be outside the QPSK diamond: the signs of the real
  and imaginary components can form corners +/-1 +/-j. A theory-compatible PG
  initialization is feasible. Research controls share the projected initialization
  and associated LS gain; the exact unprojected legacy run is separately labelled.
- Production delay minimizes -u^T A u-gamma norm(u)^2, A=Re(v v^H)>=0, with one
  extrapolated projected step at each positive increasing gamma. Its Hessian is
  -2(A+gamma I). Convexification requires gamma<=-lambda_max(A); a strict negative
  margin gives a strictly convex initial subproblem. A safe norm choice is
  gamma0=-1.1 norm(v)^2. The original small positive gamma does not convexify it.
- Gate semantics are correlation masking, not support-restricted simplex
  projection. A negative start can spread mass outside that gate. Both semantics
  must remain distinguishable; the primary comparison preserves the original one.
- For real u, the correlation gradient in the current 1-D routine has the correct
  conjugation/sign. At simplex vertices the gamma term is constant, so it does
  not change exact best-vertex ranking.

## 3. Confirmed W gradient inconsistency (recorded before implementation)

For **real** W, put c=y^H Wt and B=conj(y) t^T. Then

    df[Delta] = -2 Re(conj(c) sum_ij B_ij Delta_ij),
    grad f = -2 Re(conj(c) conj(y) t^T)
           = -2 Re(c y t^H).

The handoff/note and `baselines/matlab/expp_2bit_W.m` instead use
`-2 Re(conj(c) y t^H)`, mixing two conjugate conventions. This is not generally
the derivative of the stated objective. A preliminary central directional check
(seed 37, N=6,M=3, eps=1e-6) yielded:

- finite difference: -30.594185250976125;
- derived gradient: -30.594185262788613;
- handoff/prototype gradient: +32.7625038269269.

The old routine and handoff documents remain intact. The isolated research solver
will use the derived gradient only after full component/directional finite-
difference tests pass. The historical control retains the old expression and is
explicitly not attributed to the source papers. Part II does not supply a radar-
specific correlation gradient, so this inconsistency says nothing against its
error-bound results.

Other derivatives, for real W:

    grad h = 2 (W1) 1^T - 4 W;
    grad TV = 2 D_N^T D_N (W1) 1^T;
    grad u(W|W0) = 2 (W1)1^T - 4 W0.

For p_order=sum_j sum_{i>ell} W[i,j]W[ell,j+1], a column receives the strict
prefix sum of its next column plus the strict suffix sum of its previous column.
This avoids allocating an N-by-N triangular matrix.

## 4. W geometry, curvature and hardening

PPM is not a pulse window. A PPM with nonadjacent rows has h=0 but fragmented
support. A permuted contiguous PPM has h=0 and one support run but wrong time
order. Small exhaustive tests must demonstrate both counterexamples.

Use zero-padded first differences for the proposed row-TV term: for binary row
support, norm(D_N w)^2=2*number_of_runs, including boundary-touching runs. The
historical MATLAB TV uses interior differences only. Continuous uniform support
can have lower TV than a binary interval, so TV is not an exact interval constraint.

With the real linear operator C(W)=y^H Wt, a global data-gradient Lipschitz bound
is 2 norm(y)^2 norm(t)^2. For PPM h the Hessian is column-coupling
2(11^T) tensor I_N -4I, with spectral norm max(4,abs(2M-4)). Row-TV adds a bound
8 gamma M with unnormalized coefficient gamma. Order adds a conservative bound
2 eta N. All coefficients/scalings must be included, or actual quadratic
majorization checked by backtracking. For a quadratic, its largest eigenvalue,
not its largest absolute eigenvalue, also supplies a valid one-sided upper
majorization bound; this must not be mislabelled as a gradient Lipschitz norm.

The nearest contiguous ordered matrix in Frobenius norm is P_k maximizing
sum_j W[k+j,j]. Report this hard projection separately from relaxed W^H y and
from the historical argmax row-sum proxy. The support peak is not generally a
pulse start. Column argmax rounding need not be collision-free and is a diagnostic,
not asserted to be a valid PPM projection.

## 5. Historical-control limitations

The archived MATLAB script uses 10 AM rounds, 60 W steps, alpha_m=4, 5x60
modulation steps, centered/shrinking MATLAB movsum, an extra terminal modulation
regularizer, the inconsistent data gradient above, and a penalty-free step bound.
It also uses abs(largest algebraic eigenvalue) after subtracting lambda, which is
not the spectral norm in an indefinite/negative-definite regime. A faithful port
and a common-budget/common-demodulator control must be labelled separately.
No bug in this prototype will be silently repaired and called a reproduction.

## 6. Interpretation rules

Objective descent, norm saturation, assignment feasibility and symbol accuracy
are different outcomes. Every stage records the objective and geometry; accuracy
is diagnostic only except for prespecified validation selection. Full experiments
follow small correctness checks, Oracle validation/selection and a committed lock.
No production method or manuscript claim is changed by this research task.

## 7. Additional analytical scope issue: free gain and the unpenalized relaxation

The zero-start recommendation concerns a **fixed-gain** convex subproblem. The
joint relaxed problem without a norm penalty has a scaling degeneracy when g is
unbounded: for x_i!=0 let z=y_k/x, choose m=epsilon*z (feasible for sufficiently
small positive epsilon), and g=1/epsilon. The data residual is zero and the
quadratic variation cost is alpha*epsilon^2*norm(Dz)^2/2, tending to zero.
Generically this infimum is not attained at finite gain for a nonconstant z.
Thus low f, small norm and growing gain in alternating no-penalty runs are not
proof of superior discrete recovery. The research protocol retains two matched
gain passes, logs gain/norm changes and does not silently bound or regularize g.

The historical centered moving-sum convention was checked against the primary
MathWorks movsum documentation (https://www.mathworks.com/help/matlab/ref/movsum.html):
an even window is centered between current/previous positions and shrinks at the
ends. The Python port uses before=W/2 and after=W/2-1 for even W; the production
valid-window STCI remains unchanged.

## 8. Two further structural caveats tested on small exact examples

The proposed adjacent inversion penalty is not zero everywhere on the convex
hull of legal windows. With N=5,M=2,u=(1/2,0,0,1/2), W(u) mixes two fully legal
ordered windows, but p_order(W(u))=1/4. Its cross-products treat adjacent-column
marginals independently, unlike the correlated single global-shift mixture.
Thus it is an experimental nonconvex preference, not an exact characterization
of the legal-window convex hull.

The normalized data score |y^H Wt|^2/(norm(y)^2 norm(t)^2) is bounded by one
for valid PPM matrices, but can exceed one on the column-simplex relaxation
because row collisions allow operator norm up to sqrt(M). No such upper-one
claim is used in the code. A bound for the normalized data objective's gradient
Lipschitz norm is 2, and an objective Lipschitz constant on that relaxation is
K<=2sqrt(M). With h/M weighted by lambda_normalized and the Part-II PPM
constant 11sqrt(M), a conservative *sufficient* exactness threshold is
lambda_normalized>22 M^2 for the data-only problem. The validation grid is far
below this conservative bound, so it carries no theorem-based exactness
certificate. Extra TV/order terms require their own contribution to K.
This sufficient bound need not be tight: N=M=2,y=(1,0),t=(1,1) gives a collided
column-simplex vertex with data objective -4 and h=2, versus -1 and h=0 for
valid permutations. At raw lambda=0.1 collision wins; at lambda=2 it loses.
These are model/penalty diagnostics, not test-driven changes to the grid.

## 9. Fixed-correlation delay subproblem has a closed-form global vertex solution

For gamma>=0 and u on the simplex, the triangle inequality gives

    abs(v^H u)^2 <= max_k abs(v_k)^2,  norm(u)^2 <= 1.

Consequently the exact maximum is max_k abs(v_k)^2+gamma, attained at a best
correlation vertex. Iterative EXPP is not required to solve this *fixed-m*
subproblem globally. This does not solve the coupled unknown-modulation problem,
nor replace the V3 candidate refinement. A post-test objective-gap audit records
whether finite iterations reach that index/concentration; it does not retune a
method or introduce a new selected receiver. Also, gamma<=-lambda_max(A) is the
ambient-Hessian PSD condition (sufficient on the simplex), not necessarily the
weakest condition restricted to its affine tangent space.

## 10. Dimensions and attribution

The original note's Theta_N label for m cannot be carried literally into the
present N-received/M-pulse convention: W^H y, t=Xm and m all have length M.
The implemented physical case uses kappa=ones(M); a generic capped-simplex SAM
projection and small kappa=(2,1) error-bound check are separately tested. Neither
generic PPM nor SAM is asserted to impose a contiguous, ordered pulse interval.

The W gradient discrepancy also breaks a symmetry of the objective: replacing
t by j*t leaves |y^H Wt|^2 and its correct W gradient unchanged, whereas the
prototype expression changes sign. `gauge_invariance_check.json` records this
small algebraic/numerical diagnostic. It is not a new tuned receiver.

The original gain denominator stabilizer 1e-8 is retained. It limits the literal
numerical gain update and is equivalent to a tiny per-update ridge term if
interpreted variationally. Section 7 concerns the *unregularized mathematical
objective*, not a prediction that every finite stabilized run diverges. No new
gain bound or regularizer was inserted to improve test scores.
