# Complete displayed-equation inventory at 856170c

Every equation environment, including unlabelled displays, is listed. Source paths are relative to src/ris_blind_sync unless explicitly analytical. Formula source is retained verbatim for review; no manuscript changes are made.

## Display 1: lfm_ref
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:4`. Status: **PASS**. Mapping: simulation.py:8–21; config.py:7–16.

```latex
\begin{equation}
x[i]=\exp\!\left(j\pi\mu(iT_s)^2\right),\qquad
i=0,\ldots,M-1,
\label{eq:lfm_ref}
\end{equation}
```

## Display 2: qpsk_alphabet
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:14`. Status: **PASS**. Mapping: simulation.py:28–45; solver/core.py:33–44.

```latex
\begin{equation}
m[i]\in\mathcal Q,\qquad
\mathcal Q=\{1,j,-1,-j\},
\label{eq:qpsk_alphabet}
\end{equation}
```

## Display 3: unlabelled
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:23`. Status: **PASS**. Mapping: simulation.py:23–25,54–60; zero-based admissible integer support.

```latex
\begin{equation}
k_0\in\mathcal K,\qquad
\mathcal K=\{0,1,\ldots,N-M\}.
\end{equation}
```

## Display 4: insertion_matrix
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:28`. Status: **PASS**. Mapping: solver/core.py:9–16; simulation.py:23–48 (analytical insertion interpretation).

```latex
\begin{equation}
\bm P_k=
[\bm e_k,\bm e_{k+1},\ldots,\bm e_{k+M-1}]
\in\{0,1\}^{N\times M},
\label{eq:insertion_matrix}
\end{equation}
```

## Display 5: insertion_properties
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:35`. Status: **PASS**. Mapping: solver/core.py:9–16; simulation.py:23–48 (analytical insertion interpretation).

```latex
\begin{equation}
\bm P_k^H\bm P_k=\bm I_M,\qquad
\bm P_k^H\bm y=\bm y_k,
\label{eq:insertion_properties}
\end{equation}
```

## Display 6: full_observation
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:45`. Status: **OPEN**. Mapping: simulation.py:23–52; complex phase coverage OPEN.

```latex
\begin{equation}
\boxed{
\bm y=g\bm P_{k_0}\bm X\bm m+\bm w,
}
\label{eq:full_observation}
\end{equation}
```

## Display 7: candidate_window_model
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:55`. Status: **PASS**. Mapping: solver/core.py:9–16; simulation.py:23–48 (analytical insertion interpretation).

```latex
\begin{equation}
\bm y_k=g\bm X\bm m+\bm n_k
\label{eq:candidate_window_model}
\end{equation}
```

## Display 8: global_phase_ambiguity
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:63`. Status: **PASS**. Mapping: solver/core.py:47–55 (four-way evaluation); analytical identity.

```latex
\begin{equation}
g\bm X\bm m
=
\frac{g}{q}\bm X(q\bm m).
\label{eq:global_phase_ambiguity}
\end{equation}
```

## Display 9: negative_log_likelihood
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:73`. Status: **PASS**. Mapping: Analytical model; solve_joint is an approximate candidate procedure, not exact joint optimization.

```latex
\begin{equation}
\mathcal L(k,g,\bm m)
=
\frac{1}{2\sigma_w^2}
\left\|\bm y-g\bm P_k\bm X\bm m\right\|_2^2.
\label{eq:negative_log_likelihood}
\end{equation}
```

## Display 10: profile_gain
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:81`. Status: **PASS**. Mapping: solver/core.py:150–151,175–176; epsilon=0 analytical profile differs from stabilized update.

```latex
\begin{equation}
\widehat g(k,\bm m)
=
\frac{\bm m^H\bm X^H\bm P_k^H\bm y}
{\bm m^H\bm X^H\bm X\bm m+\epsilon},
\label{eq:profile_gain}
\end{equation}
```

## Display 11: profile_likelihood
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/02_physical_model.tex:89`. Status: **PASS**. Mapping: solver/core.py:150–151,175–176; epsilon=0 analytical profile differs from stabilized update.

```latex
\begin{equation}
\min_g
\left\|\bm y-g\bm P_k\bm X\bm m\right\|_2^2
=
\|\bm y\|_2^2-
\frac{|\bm m^H\bm X^H\bm y_k|^2}
{\bm m^H\bm X^H\bm X\bm m}.
\label{eq:profile_likelihood}
\end{equation}
```

## Display 12: quadratic_variation
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:4`. Status: **PASS**. Mapping: solver/core.py:128–136,166–169.

```latex
\begin{equation}
\mathcal R(\bm m)=\frac{\alpha}{2}\|\bm D\bm m\|_2^2,
\label{eq:quadratic_variation}
\end{equation}
```

## Display 13: joint_discrete_problem
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:11`. Status: **PASS**. Mapping: Analytical model; solve_joint is an approximate candidate procedure, not exact joint optimization.

```latex
\begin{equation}
\begin{aligned}
\min_{k,g,\bm m}\quad&
\frac12\left\|\bm y-g\bm P_k\bm X\bm m\right\|_2^2
+\frac{\alpha}{2}\|\bm D\bm m\|_2^2\\
\text{s.t.}\quad&
k\in\mathcal K,\quad g\in\mathbb C,\quad
\bm m\in\mathcal Q^M.
\end{aligned}
\label{eq:joint_discrete_problem}
\end{equation}
```

## Display 14: profile_correlation
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:25`. Status: **PASS**. Mapping: solver/core.py:150–151,175–176; epsilon=0 analytical profile differs from stabilized update.

```latex
\begin{equation}
\frac{1}{M}\left|
\bm m^H\bm X^H\bm y_k
\right|^2.
\label{eq:profile_correlation}
\end{equation}
```

## Display 15: qpsk_diamond
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:35`. Status: **PASS**. Mapping: solver/core.py:154–156,171–174; analytical convex geometry.

```latex
\begin{equation}
\begin{aligned}
\mathcal D
&=\operatorname{conv}(\mathcal Q)\\
&=\left\{z=a+jb\in\mathbb C:
|a|+|b|\leq1\right\}.
\end{aligned}
\label{eq:qpsk_diamond}
\end{equation}
```

## Display 16: diamond_norm_bound
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:53`. Status: **PASS**. Mapping: solver/core.py:154–156,171–174; analytical convex geometry.

```latex
\begin{equation}
|z|^2=a^2+b^2
\leq(|a|+|b|)^2
\leq1.
\label{eq:diamond_norm_bound}
\end{equation}
```

## Display 17: diamond_vertex_equivalence
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:60`. Status: **PASS**. Mapping: solver/core.py:154–156,171–174; analytical convex geometry.

```latex
\begin{equation}
|z|=1\quad\Longleftrightarrow\quad z\in\mathcal Q,
\qquad z\in\mathcal D.
\label{eq:diamond_vertex_equivalence}
\end{equation}
```

## Display 18: vector_vertex_equivalence
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:66`. Status: **PASS**. Mapping: solver/core.py:154–156,171–174; analytical convex geometry.

```latex
\begin{equation}
\|\bm m\|_2^2\leq M,\quad
\|\bm m\|_2^2=M
\Longleftrightarrow
\bm m\in\mathcal Q^M.
\label{eq:vector_vertex_equivalence}
\end{equation}
```

## Display 19: expp_penalized_objective
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:77`. Status: **PASS**. Mapping: solver/core.py:147–176; analytical fixed-gain theorem only.

```latex
\begin{equation}
\begin{aligned}
F_k(\bm m,g;\lambda)
={}&\frac12\|\bm y_k-g\bm X\bm m\|_2^2
+\frac{\alpha}{2}\|\bm D\bm m\|_2^2\\
&-\frac{\lambda}{2}\|\bm m\|_2^2,
\qquad \bm m\in\mathcal D^M.
\end{aligned}
\label{eq:expp_penalized_objective}
\end{equation}
```

## Display 20: modulation_hessian
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:90`. Status: **PASS**. Mapping: solver/core.py:147–176; analytical fixed-gain theorem only.

```latex
\begin{equation}
\bm H_g=
|g|^2\bm X^H\bm X+
\alpha\bm D^H\bm D.
\label{eq:modulation_hessian}
\end{equation}
```

## Display 21: quadratic_form
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:97`. Status: **PASS**. Mapping: solver/core.py:147–176; analytical fixed-gain theorem only.

```latex
\begin{equation}
F_k=
\frac12\bm m^H(\bm H_g-\lambda\bm I)\bm m
-\operatorname{Re}\!\left\{
\overline g\,\bm m^H\bm X^H\bm y_k
\right\}+\mathrm{const}.
\label{eq:quadratic_form}
\end{equation}
```

## Display 22: strict_concavity_condition
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:110`. Status: **PASS**. Mapping: solver/core.py:147–176; analytical fixed-gain theorem only.

```latex
\begin{equation}
\lambda>\lambda_{\max}(\bm H_g),
\label{eq:strict_concavity_condition}
\end{equation}
```

## Display 23: homotopy_schedule
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:125`. Status: **PASS**. Mapping: solver/core.py:152–165; schedule resets for each fixed-gain pass.

```latex
\begin{equation}
\rho_r=-1+\frac{6(r-1)}{I_L-1},\quad r=1,\ldots,I_L,
\qquad
\lambda_r=\frac{\rho_r C_g}{2}-1,
\label{eq:homotopy_schedule}
\end{equation}
```

## Display 24: curvature_bound
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/03_joint_formulation_relaxation.tex:132`. Status: **PASS**. Mapping: solver/core.py:152–165; schedule resets for each fixed-gain pass.

```latex
\begin{equation}
C_g=|g|^2\max_i|x[i]|^2+4\alpha+\epsilon
\label{eq:curvature_bound}
\end{equation}
```

## Display 25: sliding_matrix
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:6`. Status: **PASS**. Mapping: solver/core.py:9–16; solver/candidate_search.py:59.

```latex
\begin{equation}
\bm Y=
[\bm y_0,\bm y_1,\ldots,\bm y_{L-1}]
\in\mathbb C^{M\times L},
\label{eq:sliding_matrix}
\end{equation}
```

## Display 26: dechirped_window
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:16`. Status: **PASS**. Mapping: solver/core.py:69–83; Q=1 boundary discrepancy noted in audit.

```latex
\begin{equation}
z_k[i]=y_k[i]x^*[i].
\label{eq:dechirped_window}
\end{equation}
```

## Display 27: stci_statistic
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:21`. Status: **PASS**. Mapping: solver/core.py:69–83; Q=1 boundary discrepancy noted in audit.

```latex
\begin{equation}
\begin{aligned}
J_{\mathrm{STCI}}[k]
&=
\sum_{i=0}^{M-W}
\left|
\sum_{r=0}^{W-1}z_k[i+r]
\right|^2,
\\
k_{\mathrm{init}}&=\arg\max_{k\in\mathcal K}J_{\mathrm{STCI}}[k].
\end{aligned}
\label{eq:stci_statistic}
\end{equation}
```

## Display 28: delay_correlation
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:38`. Status: **OPEN**. Mapping: solver/core.py:86–125; exact argmax comparison OPEN.

```latex
\begin{equation}
\bm v=\bm Y^H(\bm x\odot\bm m)\in\mathbb C^L.
\label{eq:delay_correlation}
\end{equation}
```

## Display 29: delay_simplex
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:43`. Status: **OPEN**. Mapping: solver/core.py:86–125; exact argmax comparison OPEN.

```latex
\begin{equation}
\Delta_L=
\left\{\bm u\in\mathbb R^L:
\bm u\geq\bm0,\ \bm1^T\bm u=1
\right\}.
\label{eq:delay_simplex}
\end{equation}
```

## Display 30: delay_expp
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:51`. Status: **OPEN**. Mapping: solver/core.py:86–125; exact argmax comparison OPEN.

```latex
\begin{equation}
\max_{\bm u\in\Delta_L}
\quad
|\bm v^H\bm u|^2+\gamma\|\bm u\|_2^2,
\label{eq:delay_expp}
\end{equation}
```

## Display 31: delay_expp_update
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:64`. Status: **OPEN**. Mapping: solver/core.py:86–125; exact argmax comparison OPEN.

```latex
\begin{equation}
\begin{aligned}
\bm a^{(r)}={}&2\operatorname{Re}\!\left(
\bm v_{\mathcal G}(\bm v_{\mathcal G}^H\bm q^{(r)})\right)
+2\gamma_r\bm q^{(r)},\\
\bm u^{(r+1)}={}&\operatorname{Proj}_{\Delta_L}
\left(\bm q^{(r)}+\eta_r\bm a^{(r)}\right).
\end{aligned}
\label{eq:delay_expp_update}
\end{equation}
```

## Display 32: raw_delay
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:75`. Status: **OPEN**. Mapping: solver/core.py:86–125; exact argmax comparison OPEN.

```latex
\begin{equation}
k_{\mathrm{raw}}=\arg\max_k u_k.
\label{eq:raw_delay}
\end{equation}
```

## Display 33: local_candidate_set
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:83`. Status: **PASS**. Mapping: solver/candidate_search.py:18–21; common m gives constant profile denominator.

```latex
\begin{equation}
\mathcal K_{\mathrm{loc}}
=
\left\{
k\in\mathcal K:
|k-k_{\mathrm{raw}}|\leq H
\right\}.
\label{eq:local_candidate_set}
\end{equation}
```

## Display 34: fast_candidate_score
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:93`. Status: **PASS**. Mapping: solver/candidate_search.py:18–21; common m gives constant profile denominator.

```latex
\begin{equation}
S_{\mathrm{fast}}(k)
=
\left|
\bm y_k^H(\bm x\odot\bm m_{\mathrm{cur}})
\right|^2,
\label{eq:fast_candidate_score}
\end{equation}
```

## Display 35: gain_update
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:107`. Status: **PASS**. Mapping: solver/core.py:150–151,175–176; epsilon=0 analytical profile differs from stabilized update.

```latex
\begin{equation}
g^{(s+1)}
=
\frac{\bm m^H\bm X^H\bm y_k}
{\bm m^H\bm X^H\bm X\bm m+\epsilon}.
\label{eq:gain_update}
\end{equation}
```

## Display 36: modulation_gradient
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:115`. Status: **PASS**. Mapping: solver/core.py:147–176; analytical fixed-gain theorem only.

```latex
\begin{equation}
\begin{aligned}
\nabla_{\bm m}F_k
={}&|g|^2\bm X^H\bm X\bm m
-\overline g\,\bm X^H\bm y_k\\
&+\alpha\bm D^H\bm D\bm m-\lambda\bm m.
\end{aligned}
\label{eq:modulation_gradient}
\end{equation}
```

## Display 37: modulation_projected_update
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:125`. Status: **PASS**. Mapping: solver/core.py:166–174.

```latex
\begin{equation}
\bm m^{(r+1)}
=
\operatorname{Proj}_{\mathcal D^M}
\left(
\bm m^{(r)}-\beta_r\nabla_{\bm m}F_k
\right).
\label{eq:modulation_projected_update}
\end{equation}
```

## Display 38: diamond_rotation
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:136`. Status: **PASS**. Mapping: solver/core.py:154–156,171–174; analytical convex geometry.

```latex
\begin{equation}
z'=e^{j\pi/4}z,
\label{eq:diamond_rotation}
\end{equation}
```

## Display 39: rotated_square
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:141`. Status: **PASS**. Mapping: solver/core.py:154–156,171–174; analytical convex geometry.

```latex
\begin{equation}
|\operatorname{Re}(z')|\leq\frac{1}{\sqrt2},
\qquad
|\operatorname{Im}(z')|\leq\frac{1}{\sqrt2}.
\label{eq:rotated_square}
\end{equation}
```

## Display 40: diff_gram
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:150`. Status: **PASS**. Mapping: solver/core.py:128–136,166–169.

```latex
\begin{equation}
\bm D^H\bm D=
\begin{bmatrix}
1&-1&&&\\
-1&2&-1&&\\
&\ddots&\ddots&\ddots&\\
&&-1&2&-1\\
&&&-1&1
\end{bmatrix}.
\label{eq:diff_gram}
\end{equation}
```

## Display 41: ls_curvature
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:164`. Status: **PASS**. Mapping: solver/core.py:152–165; schedule resets for each fixed-gain pass.

```latex
\begin{equation}
C_g=|g|^2\max_i|x[i]|^2+4\alpha+\epsilon,
\label{eq:ls_curvature}
\end{equation}
```

## Display 42: ls_step_size
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:169`. Status: **PASS**. Mapping: solver/core.py:152–165; schedule resets for each fixed-gain pass.

```latex
\begin{equation}
\beta_r=\frac{1}{C_g+|\lambda_r|+\epsilon}.
\label{eq:ls_step_size}
\end{equation}
```

## Display 43: hard_quantization
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/04_mathematical_solver.tex:176`. Status: **PASS**. Mapping: solver/core.py:33–44; solver/candidate_search.py:88–89.

```latex
\begin{equation}
\widehat m[i]=
\begin{cases}
\operatorname{sgn}(\operatorname{Re}\{m[i]\}),
&|\operatorname{Re}\{m[i]\}|\geq|\operatorname{Im}\{m[i]\}|,\\
j\operatorname{sgn}(\operatorname{Im}\{m[i]\}),
&\text{otherwise},
\end{cases}
\label{eq:hard_quantization}
\end{equation}
```

## Display 44: residual_label
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/05_cnn_residual.tex:6`. Status: **PASS**. Mapping: learning/train.py:36–43; OFFSET_RADIUS=8.

```latex
\begin{equation}
\begin{aligned}
\Delta k_{\rm label}&=\operatorname{clip}(k_0-k_c,-R,R),\\
\Delta k_{\rm label}&\in\{-R,\ldots,R\},
\end{aligned}
\label{eq:residual_label}
\end{equation}
```

## Display 45: shifted_reference
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/05_cnn_residual.tex:17`. Status: **PASS**. Mapping: learning/features.py:5–23.

```latex
\begin{equation}
x_{k_c}[n]=
\begin{cases}
x[n-k_c],&k_c\leq n<k_c+M,\\
0,&\text{otherwise}.
\end{cases}
\label{eq:shifted_reference}
\end{equation}
```

## Display 46: dechirped_record
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/05_cnn_residual.tex:26`. Status: **PASS**. Mapping: learning/features.py:5–23.

```latex
\begin{equation}
z_{k_c}[n]=y[n]x_{k_c}^*[n].
\label{eq:dechirped_record}
\end{equation}
```

## Display 47: iq_feature
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/05_cnn_residual.tex:31`. Status: **PASS**. Mapping: learning/features.py:5–23.

```latex
\begin{equation}
\bm r=
\frac{
\operatorname{Stack}(\operatorname{Re}\{z\},\operatorname{Im}\{z\})-\mu_r
}{
\sigma_r+\epsilon
}.
\label{eq:iq_feature}
\end{equation}
```

## Display 48: cnn_classifier
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/05_cnn_residual.tex:44`. Status: **PASS**. Mapping: learning/inference.py:17–24; experiments/evaluate.py:49–60.

```latex
\begin{equation}
\widehat{\Delta k}
=
\arg\max_{d\in\{-8,\ldots,8\}}
p_\theta(d\mid\bm r).
\label{eq:cnn_classifier}
\end{equation}
```

## Display 49: cnn_delay
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/05_cnn_residual.tex:56`. Status: **PASS**. Mapping: learning/inference.py:17–24; experiments/evaluate.py:49–60.

```latex
\begin{equation}
\widehat k_{\mathrm{CNN}}
=
\operatorname{clip}\!\left(
\widehat k_{\mathrm{math}}+\widehat{\Delta k},
0,L-1
\right).
\label{eq:cnn_delay}
\end{equation}
```

## Display 50: unlabelled
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/06_convergence_complexity.tex:8`. Status: **PASS**. Mapping: solver/core.py:128–177,33–44; fixed-parameter spectral bound or returned quantizer feasibility.

```latex
\begin{equation}
L_\lambda=\|\bm H_g-\lambda\bm I\|_2.
\end{equation}
```

## Display 51: unlabelled
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/06_convergence_complexity.tex:19`. Status: **PASS**. Mapping: solver/core.py:128–177,33–44; fixed-parameter spectral bound or returned quantizer feasibility.

```latex
\begin{equation}
\widehat{\bm m}\in\mathcal Q^M.
\end{equation}
```

## Display 52: overall_complexity
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/06_convergence_complexity.tex:30`. Status: **PASS**. Mapping: solver/candidate_search.py:59–94; solver/core.py:19–30,86–177; analytical operation count.

```latex
\begin{equation}
\begin{aligned}
\mathcal O\Big(
NM+
A\big[
LM+I_E L\log L+HM+H\log H\\
+KI_OI_LM
\big]
\Big).
\end{aligned}
\label{eq:overall_complexity}
\end{equation}
```

## Display 53: unlabelled
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/07_experiments.tex:11`. Status: **PASS**. Mapping: evaluation/metrics.py; solver/core.py:47–55; evaluate.py:43–48; sample metric definitions.

```latex
\begin{equation}
\operatorname{MAE}_k=\frac1T\sum_{i=1}^T e_k^{(i)},\qquad
\operatorname{Hit}_k=\frac{100}{T}\sum_i\mathbb I\{e_k^{(i)}=0\}.
\end{equation}
```

## Display 54: modulation_accuracy
Manuscript: `manuscript/IEEE_TAES_regular_template_latex/sections/07_experiments.tex:16`. Status: **PASS**. Mapping: solver/core.py:47–55; experiments/evaluate.py:43–48,60.

```latex
\begin{equation}
\operatorname{Acc}_m=\frac{100}{T}\sum_i\max_{q\in\mathcal Q}
\frac1M\sum_{t=0}^{M-1}\mathbb I\{q\widehat m^{(i)}[t]=m^{(i)}[t]\}.
\label{eq:modulation_accuracy}
\end{equation}
```
