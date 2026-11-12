# Original idea: “优化窗” (Yuque note, 2025-03-28)

Source: https://www.yuque.com/glause/fn0dze/ie7og4wkap4og1hp

This is a transcription of the accessible page text and equations. Original embedded image assets were not available in this session; their positions are described rather than reproduced.

## 1. Modeling approach 1: directly optimize a sample-selection matrix
The note first considers
min over W,m,kappa0 of ||W^H y-kappa0 X m||_2^2
subject to m in Theta_N and W in U_NM, where
Theta_N={-1,1}^N in the original binary example, and
U_NM={X in {0,1}^{N x M}: X^T 1=1, X1<=1}.
This is a PPM-like selection matrix. The note records an empirical feasibility check: when W selects the correct region, pulse compression is recovered; an incorrect example at index 500 gives a lower reported objective (approximately 591.77 versus 600.5452 for the correct case). The note concludes that Model 1 can produce false targets, but may offer a useful direction. Original plots are not embedded here.

## 2. Modeling approach 2: optimize the pulse-compression peak
Let F be the Fourier transform matrix, y the received signal, and W the window-selection matrix. The note defines pulse compression in the frequency domain and proposes maximizing the pulse-compression peak at the aligned reference location:
min over W,m of
-| f_1^H [ (F W^H y)^* elementwise-multiplied by F X m ] |^2
+ (alpha/2)||D m||_2^2
subject to m in Theta_N and W in U_NM.
The intuition is that if W selects the correct pulse segment, pulse compression should produce the strongest peak at the aligned reference location.

### 2.1 Modulation subproblem
For fixed W, the note defines
A=(diag(F W^H y))^*,
f_tilde_1^H=f_1^H A F X,
and rewrites the modulation subproblem as a quadratic form in m. It then proposes relaxing the discrete set to its convex hull and adding a negative squared-norm penalty:
min over m in conv(Theta_N) of m^H F_tilde m-lambda||m||_2^2.
This is the original connection to EXPP-I.

### 2.2 Window subproblem
For fixed m, define
B=(diag(F X m))^* and t^H=f_1^H B F.
The window subproblem is
min over W in U_NM of -|y^H W t|^2.
The note proposes adding a row-support continuity term and an EXPP-II-style majorizer:
G_lambda(W|W')=-|y^H Wt|^2
+ gamma||D_N W1||_2^2 + lambda u(W|W'),
where
u(W|W')=||W1||_2^2-4 tr(W^T W')+2||W'||_F^2.
Its gradient is
grad_W u=2(W1)1^T-4W'.
For the real matrix variable W and scalar complex objective -|y^H Wt|^2,
grad_W f=-2 Re{conj(y^H Wt) y t^H}.
The note also observes |y^H Wt|^2=t^H W^H yy^H Wt and introduces z^H=y^H W to obtain a rank-one quadratic expression.

## 3. Initial interpretation and unresolved issues
The idea jointly optimizes a window-selection matrix and modulation sequence using pulse-compression evidence instead of committing to a fixed sliding window. It is worth testing, but the original constraints do not guarantee a physical contiguous pulse window:
- PPM/SAM guarantees distinct row assignments, not consecutive sample indices.
- Columns can be permuted unless temporal order is enforced.
- Row-support TV encourages compact support but does not alone enforce an exact binary interval in the continuous relaxation.
- The pulse-compression objective is nonconvex in W and may exploit noise or spurious correlations.
- The relaxed W must be distinguished from any later hard extraction of a contiguous window.
