# Algorithms and exact budget accounting

The input is one received record y (N complex128 samples) and the fixed reference
x (M samples). No truth, test metric or SNR enters the receiver. SNR is used only
to generate the matched synthetic record. The truth is used only after inference
to compute metrics; known-modulation diagnostics explicitly supply the true m.

## Fixed-modulation subproblem

1. Compute v[k]=sum_j y[k+j] conj(x[j]m[j]), k=0,...,L-1, with one valid
   correlation. Normalize by sqrt(max |v|²); handle a zero vector deterministically.
2. Direct: return e_argmax|v|² (smallest start on a tie); this is globally optimal
   for f+lambda p for both tested positive exact penalties.
3. Iterative: initialize u at the common coarse vertex (or the labelled uniform/
   local-mixture control). For each of six predeclared lambda stages, take the
   declared number of PG updates with the same step rule and simplex projection.
   Use p=r for 1D, or p=h(T(u))/M for structured W. The latter uses two box-sum
   operators, never a dense matrix. Hard readout is argmax u.
4. Log f, penalty, fixed-stage F before/after, final norm, PG mapping before the
   last step, index and actual gradient count. F changes at every lambda/m update.

An optimizer's gap is measured against the *direct fixed-m global objective*.
Taking more steps cannot legitimately beat that benchmark. h=0 establishes a
legal hard window, not a correct delay. The main 1D implementation is a controlled
PG solver for the same negative-norm penalty; acceleration and correlation gating
from default V3 are deliberately outside this matched penalty comparison.

## Common blind pipeline

```
k <- common matrix-free valid STCI
m <- raw sign initialization at y[k:k+M]
repeat three AM rounds:
    v <- valid correlation of y with x*m
    u, raw_k <- chosen fixed-m window solver(v, initial centre=k)
    if K=1:
        selected <- [raw_k]
    else:
        pool <- legal starts within H of raw_k
        selected <- top K by |v[k]|², smallest-index tie break
    for each selected k:
        reset m0 <- raw sign of y[k:k+M] relative to x
        m_k,g_k <- SAME production LS-EXPP-I(alpha=6, two gain passes,
                                           sixty updates per pass)
        score_k <- |y[k:k+M]^H (x*m_k)|²
    k,m <- largest refined score, smallest-index tie break
return post-search k,m and last PRE-search u
```

The phase primitive keeps its original gain update and 1e-8 denominator
stabilizer. There is no CNN, no phase parameter retuning and no additional gain
constraint. Phase updates reset identically per candidate. The raw correlation
selection criterion is inherited from the current receiver and is not claimed
to be the profiled ML criterion for every varying-norm relaxed m. This is one
reason no joint global-optimality theorem is asserted.

The primary budget groups are:

| Group | Outer rounds | Window PG cap per round | Candidates per round | Phase gradients total |
|---|---:|---:|---:|---:|
| Direct / 1D / W, K1 | 3 | 60 (Direct uses 0) | 1 | 360 |
| Direct / 1D / W, K8 | 3 | 60 (Direct uses 0) | 8 | 2880 |

Direct's unused gradient cap is reported, not artificially consumed. Boundary
and H=0 controls report the actual number of candidates, not a padded count.
The candidate pool has at least eight starts for H=8 at the experiment's L.
K4, H0/H16 and 30/120-step variants are explicit budget/trajectory ablations.
The complete test configuration list was committed inside validation_lock.json
before any fresh test inputs existed. No ablation can replace the primary winner.

## Timing and allocation

Throughput logs have eight one-thread workers and include stage diagnostic
work. The serial pilot runs all forty configurations independently on each of
sixty validation records, with fixed-seed permuted method order. There is no
cross-method result cache in inference or timing. Separate memory calls use
tracemalloc and do not enter latency statistics. Caches in the independent
verification script only avoid repeating identical common phase checks, and
cannot change experiment outputs or measured receiver times.
