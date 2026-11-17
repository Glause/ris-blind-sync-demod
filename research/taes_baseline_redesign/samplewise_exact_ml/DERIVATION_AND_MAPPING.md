# Samplewise Exact Profile-ML: isolated diagnostic

Scope: alpha=0; no regularizer, prior segment boundaries, window pruning or changes
to TAES Proposed. This document and code are research diagnostics, not manuscript edits.

## Full record and gain elimination

P_k is N by M and inserts M samples; P_k^H P_k=I_M. X=diag(x) is M by M.
y_k=P_k^H y is already M-dimensional. c_k=X^H y_k=conj(x)*y[k:k+M].
For any QPSK sequence |m_i|=1, ||Xm||^2=E_x=||x||^2, even for nonunit x.
Only for the paper's unit-modulus reference does E_x=M. No second window operator
is applied to y_k. Assuming E_x>0, expand the squared full-record residual as

    R(k,g,m)=||y||^2 - 2 Re(conj(g) m^H c_k) + E_x |g|^2.

For unconstrained complex gain, completing the square gives

    g_hat=m^H c_k/E_x,
    min_g R=||y||^2-J_k(m),  J_k=|m^H c_k|^2/E_x.

The entire ||y||^2 is constant across delay hypotheses. Using only the extracted
window residual drops different outside-record energies and can change the ranking.
The diagnostic maximizes J over every legal delay and sequence, with no epsilon
in the analytic gain. Explicit reconstructed full-record residuals are also saved.

For the separate constraint g>=0 real, minimize the scalar quadratic on [0,infinity):

    g_hat_plus=[Re(m^H c_k)]_+/E_x,
    J_plus=[Re(m^H c_k)]_+^2/E_x.

Each coordinate independently maximizes Re(conj(m_i)c_i), giving
max(|Re c_i|,|Im c_i|). The sum of these nonnegative maxima is then squared and
divided by E_x. The optimization is samplewise; no holding-time information is used.
The zero solution g=0 is allowed. A positive-real gain cannot absorb a general
common QPSK rotation. Complex gain can: m'=q*m, g'=g/q gives the same waveform.

## Finite event phase sweep

    max_m |m^H c| = max_phi max_m Re(exp(-j phi) m^H c)
                 = max_phi sum_i max(|Re(exp(-j phi)c_i)|,
                                     |Im(exp(-j phi)c_i)|).

The support function has period pi/2. Every nonzero component switches at
arg(c_i)-pi/4 modulo pi/2. Sort all events on [0,pi/2); exact duplicate events
are grouped simultaneously, not merged by an arbitrary angular tolerance.
Between events the maximizing QPSK vector is constant. With
S=sum_i conj(m_i)c_i=a+jb, the support is a*cos(phi)+b*sin(phi).
Every interval endpoint and its interior maximum at arg(S) are checked.
Thus finite interval search covers the global maximum in real arithmetic.

The implementation starts from the first open interval. Crossing an event rotates
the affected symbol by -j, its contribution to S by +j. Sorted prefix sums compute
all interval S values. The largest feasible |S| equals the maximum support; these
two independently evaluated identities are checked when reconstructing the winner.
Very narrow intervals are re-evaluated at extended-precision midpoints. Zero
components have no events and use m_i=1; all-zero input is solved directly.

For a nonzero event, the support derivative has an upward jump. Such a point cannot
be a strict support maximum (a maximum would require a downward derivative change).
Consequently the interval symbol representatives suffice; no exponential search
over simultaneous boundary symbol combinations is needed. Endpoints are nevertheless
evaluated to verify the support envelope, including degenerate/repeated boundaries.

Complex output is canonicalized to m=1 at the earliest nonzero c component, with
free zero-c symbols reset to1. Near-maximal reconstructed candidates use the
lexicographically first canonical sequence under Q=(1,j,-1,-j). Positive gain uses
the first coordinate maximum in that alphabet order. Delay ties use the first
legal index. Floating comparisons use a documented tolerance of
64*eps*M*max(1, normalized score); correlation vectors are scaled first. Exact
coordinate ties and near-global floating ties are different concepts. Exhaustive
validation compares against the complete tolerance-defined optimum set, not one
arbitrary representative. There is no interval-arithmetic/floating safety certificate.

## Complexity and code mapping

| Item | New diagnostic | Existing read-only reference |
|---|---|---|
| y_k,c_k,E_x | solver.full_window | physical model equations; core.build_sliding_matrix |
| complex finite event maximization | solver.phase_sweep | no production equivalent; not core.expp_1d |
| real nonnegative gain closed form | solver.positive_gain | separate assumption, not existing complex LS |
| exact hard-sequence gain/RSS | solver.result/full_window | research objective.exact_gain/evaluate_hard(alpha=0) |
| Proposed | unchanged solve_joint(**TAES_FINAL_PRESET) | alpha=6, local screened candidates, relaxed regularized ranking |
| Full-delay EXPP-I | unchanged campaign_fast.full_scan(method='expp') | alpha=6, all legal delays, hard-refit regularized objective |

The magnitude-only core.score_window is the conjugate orientation of m^H c but
has the same squared magnitude; it must not be substituted directly into the gain
formula. Existing ls_expp_i uses stabilized gains and relaxed m, so its denominator
is not generally E_x. Exact-ML does not reuse its initialization, penalty schedule
or final solution. Proposed's regularizer and restricted candidate set remain frozen.

One complex window costs O(M log M) event sorting plus O(M) updates. Reconstructing
r numerical tie candidates costs O(r M), with worst-case O(M^2). The independent
interval reference is O(M^2), and the complete 4^M oracle is restricted to M<=8 and
never imported by inference. Full-window construction costs O(L M), scanning
O(L*(M log M+r M)); stored correlations and all hard outputs cost O(L M). Every
legal delay is visited in ascending order. There are no score bounds, gates, search
budgets, sorting by bounds, or omitted windows.

An alpha=0 optimum is not a global optimum or strict recovery upper bound for the
alpha=6 TAES estimator. It can illustrate a different likelihood/prior tradeoff;
runtime comparisons are descriptive and disclose implementations and objectives.
