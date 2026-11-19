# Phase 5 implementation-audit closeout

The baseline54-display inventory and original findings remain in the audit-only
commit90d337a. This closeout maps the confirmed Algorithm1, not the historical
bare-Python default. The paper preset is `TAES_FINAL_PRESET`; main CLI selects
it explicitly, while `A2_FINAL_PRESET` and bare `solve_joint` preserve old
semantics. This distinction is part of the release contract, not an unstated
switch of historical experiments.

| Confirmed paper step | Release source | Status/evidence |
|---|---|---|
| Sliding windows, STCI, fourth-power initialization | core.build_sliding_matrix/stci_coarse/m_sign_init | PASS; original primitive ASTs preserved, simulator/config unchanged |
| Fixed-m correlation and gated direct peak | core.gated_correlation_argmax; solve_joint delay_method branch | PASS; outside indices ineligible, first nonzero tie, numerical energy<1e-20 centre fallback. Paper's zero-energy wording means this numerical guard. |
| Delay-simplex closed-form proof | displayed inequality and best vertex | PASS analytic; gamma>=0 cannot change exact vertex ranking |
| Local H8 set and common-m Top8 | candidate_search._refine_candidates | PASS; historical argsort order retained for matching; first retained strict-score winner on exact refined ties |
| Independent per-candidate reset | m_sign_init and ls_expp_i call | PASS; same initializer and gain/phase budget across scoring controls |
| Fixed-gain gradient, Cg, rho schedule, diamond projection | original core.ls_expp_i | PASS; no changes to any original core primitive; two passes,60 steps each, one step per lambda |
| Gain update after each pass | core.ls_expp_i | PASS;1e-8 stabilized update, not exact zero-epsilon profile identity |
| Final regularized full-record profile | core.score_candidate(mode=regularized) | PASS; exact d denominator plus alpha/2 quadratic difference; outside-record energy constant included, no candidate-specific EXPP coefficient |
| Continuous state passed to next outer round | candidate_search.solve_joint | PASS; hard quantization only after three rounds |
| CNN residual and re-demodulation | learning.features/inference; common LS | PASS; those production learning files unchanged; training seeds varied under fixed split in isolated study |
| Algorithm2 IQ context/label/clamping | same shared feature function and inference | PASS;2x321, residual[-8,8], population standardization epsilon1e-12 |
| Block control gradient/Hessian | review engine.demod | PASS finite difference and transition identity; privileged period/alignment and per-domain lambda normalization disclosed |
| Arbitrary constant gain phase scope | independently rotated clean pulse, same noise | PASS within uniform-phase synthetic experiment; not Doppler/phase-noise/real-data validation |
| Computational complexity | confirmed direct branch has no simplex sort | PASS; main expression drops I_E LlogL only; Y storage/correlation/candidate LS remain |

Release parity is bitwise checked for frozen and confirmed mathematical outputs
on all1200 records under each of two gain conditions (4800 replays). Another
57600 saved estimates and4800 Oracle estimates are checked, plus actual input
arrays, original checkpoints/results and official styles. Both main and the
independent W branch refs equal their frozen values.

An important interpretation correction is preserved separately: the block/raw
control90.44% is stronger than sample/raw82.51%, whereas block/reg84.10% is
worse than sample/reg87.26%. The paper now includes the whole factorial contrast
and does not use the latter comparison to claim block knowledge is ineffective.
No raw output, configuration, checkpoint or pre-test eligibility was changed.

Remaining OPEN items are external/generalization matters: affiliation/email/
funding/production metadata, unavailable final COA layout versus supplied full
author draft, and untested propagation/hardware/hold-duration shifts. They do
not turn the fixed-gain proposition into a finite-loop convergence guarantee.
