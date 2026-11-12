# EXPP-II for blind pulse-window synchronization

## 1. Motivation
The original idea represents the unknown pulse window by an N-by-M binary matrix W. Column j selects the received-record sample assigned to pulse sample j. For the true contiguous window beginning at k, W=P_k, the pulse-insertion/selection matrix.

For fixed modulation m, let t=Xm. The extracted candidate pulse is W^H y, and the matched-model score is |y^H W t|^2. A natural window objective is min_W -|y^H Wt|^2 under a structured selection constraint.

## 2. PPM and SAM sets
The original note uses
U_NM={W in {0,1}^{N x M}: W^T 1_N=1_M, W 1_M<=1_N}.
This is a partial permutation matrix (PPM): every column selects exactly one received sample and no row is selected by more than one column.

A size-constrained assignment matrix generalizes this to
U_NM^kappa={W in {0,1}^{N x M}: W^T 1_N=kappa, W 1_M<=1_N}.
For one-sample-per-pulse-position selection, kappa=1_M, so SAM reduces to PPM.

The EXPP-II relaxation uses the product of column simplices:
U_tilde_NM={W>=0: W^T 1_N=1_M}.
This is easy to project onto column-wise, but does not enforce row exclusivity by itself.

## 3. EXPP-II PPM penalty
For PPM, the EXPP-II penalty is
h(W)=M+||W 1_M||_2^2-2||W||_F^2.
The relaxed penalized problem is min over W in U_tilde_NM of f(W)+lambda h(W).
The row-sum term penalizes collisions where multiple columns assign weight to the same received sample; the negative Frobenius term promotes one-hot columns. Part II provides an error-bound/exact-penalty theory for PPM/SAM sets. Exact theorem constants and assumptions must be transcribed from the source PDF before formal publication; do not rely on a remembered constant.

For real W and f(W)=-|y^H Wt|^2, let c=y^H Wt. Then
grad_W f=-2 Re{conj(c) y t^H},
and
grad_W h=2(W 1_M)1_M^T-4W.

## 4. Majorization-minimization in the original note
The concave term -2||W||_F^2 is upper-bounded at W' by its first-order tangent:
-2||W||_F^2 <= -4 <W,W'> + 2||W'||_F^2.
Ignoring constant M, a majorizer is
u(W|W')=||W1_M||_2^2-4 tr(W^T W')+2||W'||_F^2.
Its gradient is
grad_W u=2(W1_M)1_M^T-4W'.
This matches the structure recorded in the original note. An MM/proximal-gradient implementation must verify the majorization inequality, a step-size bound for the full smooth gradient, and descent of the actual penalized objective.

## 5. Crucial radar-specific issue: PPM is not a contiguous ordered window
PPM guarantees distinct row assignments, not consecutive sample indices or correct column order. The intended pulse window requires W=P_k for some k.

Let w=W1_M. At a binary PPM, w is a 0/1 support indicator with exactly M ones. With a first-difference operator including zero boundary values,
||D_N w||_2^2=2 R(w),
where R(w) is the number of contiguous runs of selected samples. One contiguous interval has variation energy 2. A penalty on ||D_N W1_M||^2 favours fewer runs, but in the continuous relaxation does not by itself enforce an exact binary interval.

Even if the row support is contiguous, PPM permits a permutation of selected rows across columns. A candidate order penalty is
p_ord(W)=sum_{j=1}^{M-1} sum_{i>ell} W_{i,j} W_{ell,j+1}.
For binary PPM this counts adjacent-column inversions. It is zero when selected row indices increase with column index. This is a radar-specific proposal, not an EXPP-II theorem, and needs validation.

A candidate structured relaxation is
min_W -|y^H Wt|^2 + lambda h(W)
      + gamma ||D_N W1_M||_2^2 + eta p_ord(W).
This is not convex: the data term and order term are nonconvex. It must be treated as an experimental model.

## 6. Relationship to the existing 1-D delay simplex
The legal contiguous-window set is W_contig={P_0,...,P_{L-1}}. Its convex hull has the low-dimensional parameterization
W(u)=sum_k u_k P_k, u in Delta_L.
Then W(u)^H y=Y u, and for t=Xm,
|y^H W(u)t|^2=|t^H Y u|^2=|v^H u|^2, where v=Y^H t.
Thus the current 1-D delay-simplex formulation is exactly a low-dimensional parameterization of the convex hull of contiguous, ordered window matrices. It preserves the physical window structure by construction and uses L variables rather than NM variables.

EXPP-II PPM is more general and allows arbitrary distinct sample assignments. This flexibility may help with erasures or nonstandard sample selection, but it also creates non-contiguous/permuted-sample risks for the current isolated LFM pulse. EXPP-II is not automatically a stronger version of the 1-D formulation.

## 7. Audit of archived MATLAB expp_2bit_W.m
This is a prototype, not a validated implementation:
1. It projects columns onto simplices; row exclusivity is enforced only indirectly by h(W).
2. It adds row-support TV but no explicit column-order constraint.
3. It estimates delay from argmax row sum, then hard-extracts a contiguous physical window. The relaxed W used in optimization may differ from the final window.
4. Its visible step-size bound includes data and TV terms but not a clear Lipschitz contribution from the increasing EXPP-II penalty. This requires correction or backtracking.
5. The data objective -|y^H Wt|^2 is nonconvex. FISTA-style acceleration has no standard convex-FISTA guarantee.
6. The TV coefficient and multiplicative penalty schedule are experimental choices.
7. The outer AM loop runs modulation recovery after hard-window extraction; evaluate the full pipeline on matched records.

## 8. Recommended variants
- W-PPM: exact EXPP-II PPM penalty only.
- W-PPM-TV: PPM penalty plus row-support TV.
- W-PPM-TV-ORD: additionally add column-order penalty.
- W-PPM-HARD: extract a hard contiguous ordered window and rerun the same LS-EXPP-I demodulator.
- W-ORIGINAL: reproduce archived MATLAB prototype as a historical control.
Compare all with 1D-EXPP. Tune on validation, freeze, then test.
