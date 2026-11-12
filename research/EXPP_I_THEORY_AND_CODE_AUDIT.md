# EXPP-I: theory-to-code audit

## 1. Purpose
The current blind synchronization/demodulation method was motivated by Extreme Point Pursuit (EXPP). The no-modulation-penalty ablation outperforming the current V3 preset must be interpreted carefully. It is evidence about the tested implementation and finite iteration budget, not a refutation of EXPP exact-penalty theory.

## 2. QPSK convex-hull geometry
The alphabet is Q={1,j,-1,-j}, and its convex hull is D={z=a+jb: |a|+|b|<=1}. For z in D,
|z|^2=a^2+b^2 <= (|a|+|b|)^2 <=1.
Equality holds exactly at the four alphabet vertices. Hence for m in D^M,
||m||_2^2<=M, and equality holds iff m belongs to Q^M.
This explains the negative squared-norm penalty geometrically, but does not imply that a finite projected-gradient trajectory improves symbol accuracy.

## 3. Fixed-gain modulation objective and threshold
For a fixed candidate window and complex gain:
f(m;g)=0.5||y_k-gXm||_2^2 + (alpha/2)||Dm||_2^2.
Its Hermitian Hessian is H_g=|g|^2 X^H X + alpha D^H D, which is positive semidefinite.
The repository penalty convention is F_lambda=f-(lambda/2)||m||_2^2.
If the source paper writes f-lambda_EXPP||m||^2, then lambda=2 lambda_EXPP here.
For fixed g, lambda>lambda_max(H_g) makes the quadratic strictly concave over D^M. Every global minimizer over this compact polytope is then an extreme point, hence belongs to Q^M. This is conditional on fixed g and a global minimizer; it does not guarantee that finite local iterations find it or that the full alternating delay/gain/modulation algorithm is globally optimal.
Since lambda_max(D^H D)<=4,
lambda_max(H_g)<=|g|^2 max_i |x[i]|^2 + 4 alpha.

## 4. Homotopy initialization: distinguish subproblems
Part I distinguishes initialization by the curvature of the unpenalized objective:
- If the original objective is convex, continuation can start at zero penalty.
- If the original objective is nonconvex, a sufficiently negative penalty can first convexify the objective before increasing the penalty.
The fixed-gain modulation objective above is convex. Therefore a zero-penalty start is the principled primary experiment. A negative-start schedule remains a diagnostic variant, not an assumed requirement.

The delay-simplex objective is different:
max over u in Delta_L of |v^H u|^2 + gamma||u||^2.
In minimization form its unpenalized term is concave. Thus a negative initial gamma may be required to convexify the minimization objective, followed by continuation toward the extreme-point-promoting regime. This is not the same initialization rule as the convex fixed-gain modulation subproblem.

The precise Part-I parameter convention, projected update, and stage-wise stopping rule must be transcribed from the downloaded PDF before modifying the implementation.

## 5. Current implementation questions
The current Python modulation routine:
- uses rho=linspace(-1,5,I_L);
- maps rho to penalty=rho*curvature/2-1;
- performs one projected-gradient update per scheduled penalty;
- updates complex gain after the inner schedule, then repeats for the next outer pass.

The current delay routine:
- initializes a small positive gamma;
- increases it multiplicatively;
- performs one accelerated projected update per penalty value;
- zeros correlations outside a gate, but projects onto the full simplex.

Compare these choices against exact Part-I Algorithm 1 and Section III-C. Distinguish one step per continuation value, multiple inner steps per value, convergence/stationarity-based inner solves, and warm-started continuation. Do not label the code incorrect until the source algorithm has been checked and the variants measured.

## 6. Required diagnostics
At every continuation stage log:
- lambda, lambda_max(H_g), and their ratio;
- unpenalized f and penalized F_lambda;
- normalized energy q_m=||m||^2/M;
- QPSK distance d_Q(m)=sqrt((1/M) sum_i min_{q in Q}|m_i-q|^2);
- projected-gradient mapping norm;
- symbol accuracy after global four-phase alignment (diagnostic only);
- gain estimate and change.
Optimization objective and symbol accuracy are different criteria; report both.
