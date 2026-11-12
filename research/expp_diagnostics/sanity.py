"""Persist small correctness evidence before Oracle/validation/full-record runs."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .window import components,project_columns,optimize,geometry,tv_value_gradient
from .modulation import configurations,solve

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/expp_diagnostics_20261113'


def main():
    rng=np.random.default_rng(37); evidence={}; max_errors={k:0. for k in ['data','ppm','tv','order']}
    for n,m in [(6,3),(9,4)]:
        y=rng.normal(size=n)+1j*rng.normal(size=n); t=rng.normal(size=m)+1j*rng.normal(size=m)
        w=project_columns(rng.normal(size=(n,m))); comps=components(w,y,t)
        for name,(_,grad) in comps.items():
            for i,j in np.ndindex(w.shape):
                d=np.zeros_like(w); d[i,j]=1; h=1e-6
                fd=(components(w+h*d,y,t)[name][0]-components(w-h*d,y,t)[name][0])/(2*h)
                error=abs(fd-grad[i,j])/max(1,abs(fd),abs(grad[i,j])); max_errors[name]=max(max_errors[name],float(error))
        kwargs=dict(end_lambda=.1,tv=.001,order=.01,stages=3,inner=4,trace=True)
        cpu,ci=optimize(y,t,0,device='cpu',**kwargs)
        gpu,gi=optimize(y,t,0,device='cuda:1',**kwargs)
        np.testing.assert_allclose(cpu,gpu,atol=2e-12,rtol=2e-12)
        evidence[f'cpu_gpu_{n}_{m}']={'max_difference':float(np.max(abs(cpu-gpu))),'stages':gi['trace']}
    assert max(max_errors.values())<1e-5
    # Noiseless, no-smoothing test: a legal initial modulation is a fixed solution.
    truth=np.tile(np.array([1,1j,-1,-1j]),8); x=np.exp(1j*np.arange(32)**2*.01); y=3*x*truth
    config=configurations()['zero_budget100_inner5']|{'alpha':0.}
    oracle=solve(y,x,config,truth=truth,true_gain=3.,trace=True)
    assert oracle['accuracy_percent']==100.
    evidence['maximum_relative_component_gradient_errors']=max_errors
    evidence['noiseless_oracle']={k:v for k,v in oracle.items() if k not in ['m_cont','m_hard','gain']}
    evidence['passed']=True
    with (OUT/'sanity_report.json').open('x') as stream: json.dump(evidence,stream,indent=2)
    print(json.dumps({'passed':True,'gradient_errors':max_errors,'noiseless_oracle_accuracy':100.},indent=2))


if __name__=='__main__': main()
