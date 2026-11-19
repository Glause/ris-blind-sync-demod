"""Finite A1 evidence collector; refuses performance archive reads."""
import json,sys,hashlib,subprocess,os
from pathlib import Path
import numpy as np
from .objective import Problem,Q,evaluate_hard,full_objective,window_plus_outside
from .enumeration import enumerate_joint
from .methods.am_dp import fixed_gain_dp,solve_window,AMConfig
from .methods.ga import solve as ga,GAConfig
from .methods.full_delay import solve as scan


def main():
    root=Path(__file__).resolve().parents[2];folder=Path(__file__).parent/'reports'
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            p=str(Path(os.fsdecode(args[0])).resolve())
            if '/results/' in p or '/checkpoints/' in p:raise RuntimeError('A1 may not read performance archives')
    sys.addaudithook(guard)
    rng=np.random.default_rng(20261117);gaps=[];paths=[];dp_gaps=[];traces=[];ga_rows=[]
    from itertools import product
    for m in range(1,8):
        y=rng.normal(size=m+1)+1j*rng.normal(size=m+1)
        x=(.3+rng.random(m))*np.exp(1j*rng.normal(size=m));p=Problem(y,x,.5)
        for k in range(p.L):
            hard=Q[rng.integers(4,size=m)];e=evaluate_hard(p,k,hard)
            paths.append(max(abs(full_objective(p,k,e.gain,hard)-e.objective),abs(window_plus_outside(p,k,e.gain,hard)-e.objective)))
            s,v=fixed_gain_dp(p.window(k),x,.4+.7j,.5)
            states=Q[np.array(list(product(range(4),repeat=m)))];values=.5*np.sum(abs(p.window(k)-(.4+.7j)*x*states)**2,axis=1)+.25*np.sum(abs(np.diff(states,axis=1))**2,axis=1)
            dp_gaps.append(abs(v-values.min()))
        exact=enumerate_joint(y,x,.5);reduced=enumerate_joint(y,x,.5,symmetry_reduced=True)
        gaps.append(abs(exact['objective']-reduced['objective']))
    y=rng.normal(size=9)+1j*rng.normal(size=9);x=np.exp(1j*rng.normal(size=5))
    exact=enumerate_joint(y,x,6.)
    for seed in range(5):
        a=ga(y,x,GAConfig(seed=seed,population=8,generations=2));b=ga(y,x,GAConfig(seed=seed,population=8,generations=2))
        assert a.trace==b.trace and np.array_equal(a.hard,b.hard)
        ga_rows.append(dict(seed=seed,gap=a.common_objective-exact['objective'],feasible=bool(np.isin(a.hard,Q).all()),replay=True,work=a.work))
        r=solve_window(y,x,0,AMConfig(seed=seed));traces.append(r.to_dict())
    s=scan(y,x)
    output=dict(scope='A1 independent algebraic inputs only; not formal experiment',
                objective_path_max_error=float(max(paths)),DP_vs_exhaustive_max_error=float(max(dp_gaps)),
                joint_symmetry_max_error=float(max(gaps)),GA=ga_rows,AM_traces=traces,
                scan=s.to_dict(),performance_archive_access='blocked by audit hook',
                execution_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip())
    (folder/'stage_a1_checks.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':main()
