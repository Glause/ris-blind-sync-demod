# Genuine MATLAB FMINCON-EXPP

Add this directory and `../../correctness` to the MATLAB path, then run `run_fmincon_checks(output_dir)`. Requires MATLAB and Optimization Toolbox; no SciPy/Octave fallback. k is zero-based. See `../../FMINCON_IMPLEMENTATION.md` for the common numerical lambda path, infeasible original initialization, gain conventions and preparation billing.

Main entry: `[ctx,pg]=make_context(y,x,k,default_config()); fm=fmincon_expp(ctx)`. Inputs must be independent algebraic arrays for this phase. Neither entry reads datasets or checkpoints. Preserve both internal and refitted gains. A completed exit is local only. Failed stages remain in the trace and are not projected to fabricate feasibility. No Hessian is supplied.
