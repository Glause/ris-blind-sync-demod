"""Fixed-stage 1-D EXPP controls, retaining full-simplex mask semantics."""
from time import perf_counter
import numpy as np
from ris_blind_sync.solver.core import build_sliding_matrix,proj_simplex,expp_1d


def solve(y,x,m,centre,family='positive',*,restricted=False,trace=False):
    start=perf_counter(); windows=build_sliding_matrix(y,len(x)); v=windows.conj().T@(x*m)
    gate=abs(np.arange(len(v))-centre)<=len(x)//2; v[~gate]=0
    c=float(np.linalg.norm(v)**2)
    if family=='native':
        u,k=expp_1d(windows,x,m,centre,len(x)//2,60)
        return {'u':u,'k':k,'gradient_evaluations':60,'runtime_seconds':perf_counter()-start,'trace':[]}
    u=np.zeros(len(v)); u[centre]=1.; history=[]; evaluations=0
    if c<1e-20: return {'u':u,'k':centre,'gradient_evaluations':0,'runtime_seconds':perf_counter()-start,'trace':[]}
    if family=='positive': penalties=np.geomspace(1e-4,2.,6)*c
    elif family=='convex_negative': penalties=np.linspace(-1.1,2.,6)*c
    elif family=='none': penalties=np.zeros(6)
    elif family=='fixed': penalties=np.full(6,2*c)
    else: raise ValueError(family)
    gram=np.array([[v.real@v.real,v.real@v.imag],[v.real@v.imag,v.imag@v.imag]])
    eigen=float(np.linalg.eigvalsh(gram)[-1])
    for stage,gamma in enumerate(penalties):
        step=1/(2*c+2*abs(gamma)+1e-8)
        for _ in range(10):
            grad=-2*np.real(v*np.vdot(v,u))-2*gamma*u
            candidate=u-step*grad
            if restricted:
                nxt=np.zeros_like(u); nxt[gate]=proj_simplex(candidate[gate])
            else: nxt=proj_simplex(candidate)
            mapping=float(np.linalg.norm(u-nxt)/step); u=nxt; evaluations+=1
        if trace:
            f=-float(abs(np.vdot(v,u))**2)
            history.append({'stage':stage+1,'gamma':float(gamma),'gamma_norm_ratio':float(gamma/c),
               'lambda_max_Re_vvH':eigen,'initial_hessian_min':float(-2*(eigen+gamma)),
               'unpenalized_objective':f,'penalized_objective':f-float(gamma*np.dot(u,u)),
               'norm_ratio':float(np.dot(u,u)),'mass_outside_gate':float(u[~gate].sum()),
               'k_est':int(u.argmax()),'projected_gradient_mapping_pre_last_step':mapping,
               'gradient_evaluations':evaluations})
    return {'u':u,'k':int(u.argmax()),'gradient_evaluations':evaluations,
            'runtime_seconds':perf_counter()-start,'trace':history}
