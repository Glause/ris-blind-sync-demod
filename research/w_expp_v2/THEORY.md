# Structured window EXPP: independent derivation

Baseline: `e70b3c3`, branch `research/expp-i-ii-window-search`. Indices are zero
based. This document studies the fixed-modulation correlation objective actually
used for window location; it does not replace the production model or manuscript.

## 1. Source scope and a correction carried forward

Sources are the exact 16-page author PDFs retained in `../references/`, with
SHA-256 in that directory. Part I: Eq.(8), Theorem 1 and Sec.III-C (pp.4–6),
Lemma 5 (p.8), and unit-vector Eq.(27) (p.10). Part II: general error-bound
principle (pp.1–2), PPM Theorem 1/Eqs.(10)–(11) (p.3), SAM Theorem 2 (p.4),
and Algorithm 1/majorization/stopping rules (pp.6–7). The full prior source audit
is `../expp_source_audit.md`. The historical formulation's complex W-gradient
has the conjugation discrepancy documented there; it is not reused here.

Part II bounds distance to *all PPMs* on a product of column simplices. A smaller
target set has a greater distance: dist(W,PPM) <= dist(W,{P_k}). Therefore its
bound cannot simply be read as a bound to continuous ordered windows. Sections
3–4 give a separate proof, on the new domain, with an explicit sharp constant.
The numerical algorithm below is plain PG, not a claim of reproducing the
authors' complete extrapolated MM algorithm.

## 2. Geometry and exact parameterization

Let N>=M>=1, L=N-M+1, and (P_k)_{ij}=1 iff i=k+j, for k=0,...,L-1.
Let S={P_k}, E={e_k}, Delta={u>=0:1^T u=1}, T(u)=sum_k u_k P_k.
Then C=conv(S)=T(Delta), by the definition of a finite convex hull.

Different P_k have disjoint entries: <P_k,P_l>_F=M delta_kl. Hence

    T* T = M I, ||T(u)-T(z)||_F = sqrt(M)||u-z||_2.

T is injective (its first column already contains u). C is an (L-1)-simplex,
isometric up to sqrt(M) to Delta; it has exactly L vertices and no extra
expressive power compared with the existing one-dimensional simplex. Every W
in C is a correlated global-shift mixture. Its row sums are <=1 and its column
sums are one; fractional W need not be a single hard pulse window.

Write B_{ik}=1{k<=i<k+M}. Then W1=B u, a full box convolution of u with M
ones. Its Gram matrix G=B^T B is Toeplitz:

    G_kl = (M-|k-l|)_+,   ||W||_F^2=M||u||^2.

For t=Xm, set a_k=(P_k^T y)^H t. Then y^H Wt=sum_k u_k a_k. Equivalently
use v_k=conj(a_k), produced by np.correlate(y,t,'valid'); for real u their
squared magnitudes and real gradients agree. No N-by-M window variable or
L-by-L Gram matrix is necessary.

## 3. Pulled-back PPM penalty, zeros and sharp error bound

The exact pullback is

    h(u)=M+u^T G u-2M||u||^2
        =2 sum_{k<l} [M+G_kl] u_k u_l,  on Delta.

For L>=2 define c_min=2M-min(M,L-1), c_max=2M-1. Then

    c_min(1-||u||^2) <= h(u) <= c_max(1-||u||^2).

Proof: M=M(1^T u)^2, G_kk=M, and 1-||u||^2=2 sum_{k<l}u_k u_l;
all off-diagonal coefficients M+G_kl lie between c_min and c_max.
They are strictly positive. Thus h>=0 on Delta, and h=0 iff u is a vertex.
Consequently C intersects the zero-PPM-penalty set in exactly S, independently
of Part II's theorem. When L=1 the only feasible point has h=0.

Let k maximize u_k, p=u_k, q=||u||^2. A nearest vertex is e_k, and

    dist(u,E)^2=(1-p)^2+sum_{j!=k}u_j^2 <= 2(1-p)^2,
    q<=p, so dist(u,E) <= sqrt(2)(1-p) <= sqrt(2)(1-q).

Therefore, for L>=2,

    dist(u,E) <= sqrt(2)/c_min * h(u),
    dist(T(u),S) <= sqrt(2M)/c_min * h(u).

These constants are sharp: put mass 1/2 on starts 0 and L-1. Their overlap
is the minimum off-diagonal overlap, h=c_min/2, dist(u,E)=1/sqrt(2), and
dist(T(u),S)=sqrt(M/2). This proof concerns *the structured domain and target*,
not distance to an arbitrary PPM. For p_W=h/M, the u-space constant is
sqrt(2) M/c_min. For M=1, p_W=1-||u||^2 exactly.

One can additionally prove applicability of the old PPM bound, rather than
assume it: every column of T(u) contains the same values of u at shifted rows.
Unconstrained nearest one-hot rounding therefore picks a maximal u_k in each
column. Choosing the SAME maximizing k in all columns attains every independent
column minimum and gives P_k, which is a valid PPM. Consequently, specifically
on C, dist(W,PPM)=dist(W,S)=sqrt(M)dist(u,E). Part II's 11sqrt(M) bound
would apply after this argument, but the independently proved sharp structured
constant above is substantially stronger. This identity is special to C.

## 4. Exactness: generic bound and stronger radar closed form

For any K_u-Lipschitz objective f on Delta, the preceding error bound proves
global exactness of min_Delta f+lambda_raw h whenever

    lambda_raw > K_u sqrt(2)/c_min.

Indeed choose nearest e: f(e)<=f(u)+K_u dist(u,E). For nonvertices, h>0 and
the strict coefficient inequality gives f(u)+lambda_raw h>f(e). All global
minimizers must therefore be vertices and their ordering is unchanged. If the
objective is K_W-Lipschitz in Frobenius W distance, substitute
K_W sqrt(2M)/c_min. For the normalized p_W=h/M multiply the raw threshold
by M. These are sufficient conditions, not assertions of necessity.

For this study the objective is f(u)=-|v^T u|^2/s, s=max_k|v_k|^2>0.
This normalization is fixed within a subproblem, preserves every ranking, and
gives f(e_best)=-1. For general Lipschitz estimates one may use
K_u<=2||v||_infinity ||v||_2/s. But a much stronger direct result applies:

    |v^T u| <= sum_k u_k|v_k| <= max_k|v_k|,
    f(u)+lambda p_W(u) >= -1, for EVERY lambda>=0.

Every maximal-correlation vertex attains -1. For lambda>0, h=0 is necessary
for equality, so the entire optimizer set is exactly the set of best vertices.
For lambda=0, tied identical complex correlations can also admit minimizing
mixtures; a best vertex is always available. If v=0 all vertices tie, and the
positive penalty again selects the vertices. The deterministic direct baseline
chooses the smallest index among ties. No iterative method can improve this
fixed-subproblem global objective.

The one-dimensional penalty r(u)=1-||u||^2 (equivalent to -gamma||u||^2 up
to a constant) has precisely the same best-vertex solution and positive-penalty
exactness for this correlation objective. Neither penalty adds global statistical
information. Distinct finite iterates or coupled alternating paths can differ;
those are the only possible empirical benefits tested here. This result does not
solve the joint unknown-modulation problem or turn a surrogate AM loop into a
globally optimal blind estimator.

At hard windows the correlation criterion corresponds, up to a constant scale,
to profiling an unconstrained complex scalar gain in the full-record LS model
with fixed t, because ||P_k t||=||t|| is independent of k. Its fractional
extension used here keeps the same denominator; it is not the alternative
gain-profiled ratio |y^H Wt|^2/||Wt||^2. The latter is a different relaxed
model and is not covered by the closed-form proof. The actual modulation/gain
routine is deliberately kept common and unchanged throughout the experiment.

## 5. What the extra term actually does

    p_W = (1-q) + (u^T G u/M - q)
        = r + 2 sum_{k<l} (1-|k-l|/M)_+ u_k u_l.

For equally concentrated mixtures, the additional term penalizes nearby starts
MORE than far-apart starts. It is an overlap preference, not temporal smoothness.
Example M=3: half-mass starts separated by 1 have p_W=5/6, while separation
>=3 gives p_W=1/2; both have r=1/2. The ablations include r, 2r, p_W/2,
zero penalty and p_W. The 2r and p_W/2 controls distinguish strength from shape.
For L=2 the penalties are scalar multiples; for M=1 they coincide exactly.

## 6. Gradients, Hessians, majorization and projection

Let A=Re(v v^H)/s (the conjugate convention does not affect this real matrix).
For the ambient extension with constant M as written above,

    grad f=-2 A u,                 Hess f=-2 A,
    grad h=2 G u-4M u,            Hess h=2 G-4M I,
    grad p_W=2 G u/M-4u,
    Hess(f+lambda p_W)=-2A+2lambda(G/M-2I),
    grad r=-2u,                   Hess r=-2I.

The pairwise polynomial in section 3 equals h only on the affine hyperplane;
its ambient gradient differs by a multiple of 1. Simplex projection removes
that component, so the projected updates are identical. Hessian-vector products
use box sums for Gd, never a dense Hessian.

For positive lambda a valid MM upper bound replaces -2||u||^2 in p_W by
-4 u0^T u+2||u0||^2, keeping u^T G u/M. It touches at u0 and its gap is
2||u-u0||^2. The primary comparison uses the same ordinary PG for both models;
an MM implementation is not required to evaluate the exact pulled-back penalty.

Projection onto Delta: sort z descending, take the largest rho with
z_(rho)>(sum_{j<=rho} z_(j)-1)/rho, then u_i=max(z_i-theta,0),
theta=(sum_{j<=rho}z_(j)-1)/rho. By T*T=MI, Euclidean projection of T(z)
onto C is T(Pi_Delta(z)). For arbitrary Z, projection is
T(Pi_Delta(T*Z/M)). The nearest HARD P_k is argmax u_k, not a row-peak proxy.

Young's inequality gives ||B||_2<=M, ||G||_2<=M^2. Thus valid global gradient
Lipschitz bounds are

    L_data=2||v||^2/s,
    L_r=2,   L_pW=2 max(2,|M-2|),
    L_F <= L_data+|lambda|L_penalty.

The loose M=1 p_W bound can be replaced by its exact r bound. Multipliers
2 or 1/2 in the strength controls multiply L_penalty too. A numerical epsilon
floor handles the constant/zero objective, not an unreported new model term.

## 7. Curvature and convergence limits

The structured penalty is NOT generally concave on the simplex. For sufficiently
large L,M>=3, low-frequency tangent directions can have d^T Gd>2M||d||^2,
while pair-transfer directions e_k-e_l always have negative curvature. An exact
small integer counterexample is retained by the correctness suite. Accordingly
a single negative lambda cannot generally convexify f+lambda p_W: it reverses
both signs of an indefinite penalty Hessian. This differs from r, for which
lambda<=-lambda_max(A) suffices to convexify f+lambda r. The negative-start
control is labelled as such for W, never as a convexification certificate.

For lambda>0 the directional second derivative along any transfer between two
positive coordinates is

    -2|v_k-v_l|^2/s -4lambda(M+G_kl)/M < 0.

So every local minimum must be a vertex, even though the full Hessian can be
indefinite. A stationary point can still be a saddle/maximum; a vertex can be a
poor local minimum. This is not a global-convergence guarantee.

For a FIXED lambda, projected gradient with step 1/Lbar, Lbar>L_F, satisfies
F(u_next)<=F(u)-(Lbar-L_F/2)||u_next-u||^2. Proof: combine the smooth descent
lemma with the projection optimality inequality
<grad F,u_next-u><=-Lbar||u_next-u||^2. Compactness and boundedness below give
square-summable steps. Every accumulation point is stationary, by projection
continuity. No assertion of full-sequence/global convergence is needed here.
Finite capped stages do not establish stationarity. Changing lambda changes F;
cross-stage descent is not claimed. Phase recovery optimizes a regularized LS
objective whereas window selection uses correlation, so blind AM has no proven
common Lyapunov function or global convergence. Actual phase, gain and objective
traces are preserved.

## 8. Computation and the proper direct baseline

Store u and v in O(L), and box sums in O(N). Full correlation costs O(LM) with
direct NumPy correlation (FFT alternatives are not required for N=3200,M=320).
Apply B by prefix-summed full box convolution and B^T by prefix-summed moving
sums; each G-vector product is O(N+L). A PG step is O(N+L log L), dominated
by sorting the simplex projection. Direct Search costs one correlation plus
O(L) argmax, no gradients, no artificial padding to match an iteration count.
Phase recovery is the same production LS primitive for every method. No dense
W, G, A or copied sliding Y is used in the research receiver. Dense tiny arrays
appear only in finite-difference/reference tests and fixed-seed plotting.

All comparisons have the same signal, coarse statistic, m initialization,
LS gain update, phase schedule, outer rounds and declared computation caps.
The full factorial K=1 and K=8 comparisons separate window penalty from search:
W+Search must be compared with 1D+Search and Direct+Search at K=8. Comparing
K=8 with K=1 alone is an unequal-demodulation-budget comparison, explicitly
reported as a search ablation. Unused Direct PG steps are not manufactured.
