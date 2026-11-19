"""Python algebra/native-PG evidence, explicitly NOT MATLAB solver results."""
import json,shutil,platform,sys
from pathlib import Path
from time import perf_counter
import numpy as np
from research.taes_baseline_redesign.fmincon_math import objective_gradient,control_path,diamond_matrix
from research.taes_baseline_redesign.objective import Problem,evaluate_hard
from research.taes_baseline_redesign.enumeration import enumerate_joint
from ris_blind_sync.solver.core import ls_expp_i,hard_quantize


def main():
    folder=Path(__file__).resolve().parents[1]/'reports';rng=np.random.default_rng(20261117)
    worst=0.;cases=0;controls=[]
    for m in [1,2,3,4,8]:
        x=rng.normal(size=m)+1j*rng.normal(size=m);y=rng.normal(size=m)+1j*rng.normal(size=m)
        u=rng.uniform(-1,1,m);v=np.sign(rng.normal(size=m))*(1-abs(u))*.999999;z=np.r_[u,v]
        for g in [0j,.7+.5j,-1.2j]:
            for lam in [-30.,0.,40.]:
                _,h=objective_gradient(z,y,x,g,lam)
                # Independent real block least-squares expression.
                c=g*x;B=np.block([[np.diag(c.real),-np.diag(c.imag)],[np.diag(c.imag),np.diag(c.real)]])
                D=np.diff(np.eye(m),axis=0);T=np.block([[D,np.zeros_like(D)],[np.zeros_like(D),D]])
                f=lambda a:.5*np.linalg.norm(np.r_[y.real,y.imag]-B@a)**2+3*np.linalg.norm(T@a)**2-lam/2*np.dot(a,a)
                fd=np.array([(f(z+np.eye(2*m)[j]*1e-6)-f(z-np.eye(2*m)[j]*1e-6))/2e-6 for j in range(2*m)])
                worst=max(worst,float(np.max(abs(fd-h)/(1+abs(h)))));cases+=1
    for m in [1,2,3,4,320]:
        x=np.exp(1j*rng.normal(size=m));y=rng.normal(size=m)+1j*rng.normal(size=m)
        start=perf_counter();ctx=control_path(y,x);elapsed=perf_counter()-start
        m0,g=ls_expp_i(y,x,ctx['initial'],6.,2,60);error=float(np.max(abs(m0-ctx['continuous'])))
        p=Problem(y,x);ev=evaluate_hard(p,0,hard_quantize(m0))
        exact=enumerate_joint(y,x)['objective'] if m<=4 else None
        controls.append(dict(M=m,native_python_PG_port_error=error,discrete_objective=ev.objective,
                             exact_discrete_objective=exact,PG_gap=ev.objective-exact if exact is not None else None,
                             python_control_seconds=elapsed,fmincon_result=None))
    A,b=diamond_matrix(320)
    data=dict(scope='independent Python algebra and existing Python EXPP only',MATLAB_executable=shutil.which('matlab'),
              Optimization_Toolbox='cannot probe without MATLAB',matlab_engine_available=False,
              native_fmincon_status='BLOCKED_ENVIRONMENT',MATLAB_runtime_checks='NOT_RUN',
              M320_fmincon_profile=None,fmincon_exhaustive_gaps=None,
              gradient_cases=cases,max_scaled_central_difference_error=worst,
              constraint_shape=list(A.shape),constraint_nonzeros=int(np.count_nonzero(A)),
              native_python_controls=controls,python=sys.version,numpy=np.__version__,platform=platform.platform(),
              no_scipy_or_other_optimization_fallback=True,Hessian='not implemented',
              native_MATLAB_source_validated_by_execution=False)
    (folder/'fmincon_checks.json').write_text(json.dumps(data,indent=2)+'\n')
    print('Control errors',[(r['M'],r['native_python_PG_port_error']) for r in controls])
    assert worst<1e-6 and max(r['native_python_PG_port_error'] for r in controls)<1e-10
    print('Gradient cases',cases,'max scaled error',worst,'native fmincon BLOCKED')


if __name__=='__main__':main()
