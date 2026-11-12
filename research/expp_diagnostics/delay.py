"""Fixed-stage 1-D EXPP controls, retaining full-simplex mask semantics."""
from time import perf_counter
import numpy as np
from ris_blind_sync.solver.core import build_sliding_matrix,proj_simplex,expp_1d


def solve(y,x,m,centre,family='positive',*,restricted=False,trace=False):
    start=perf_counter(); windows=build_sliding_matrix(y,len(x)); v=windows.conj().T@(x*m)
    gate=abs(np.arange(len(v))-centre)<=len(x)//2; v[~gate]=0
    c=float(np.linalg.norm(v)**2)
    if family=='native':
        # Exact local replay of the production update solely for its missing trace.
        if trace and c>=1e-20:
            current=np.zeros(len(v)); current[centre]=1.; z=current.copy(); momentum=1.; gamma=1e-4*c
            history=[]
            for step_index in range(60):
                gradient=-2*np.real(v*np.conj(np.vdot(z,v)))-2*gamma*z
                nxt=proj_simplex(z-gradient/(2*c+2*gamma+1e-8))
                next_t=(1+np.sqrt(1+4*momentum**2))/2
                z=nxt+(momentum-1)/next_t*(nxt-current); current=nxt; momentum=next_t
                f=-float(abs(np.vdot(v,current))**2)
                history.append({'stage':step_index+1,'gamma':float(gamma),'unpenalized_objective':f,
                    'penalized_objective':f-float(gamma*np.dot(current,current)),
                    'norm_ratio':float(np.dot(current,current)),'mass_outside_gate':float(current[~gate].sum()),
                    'k_est':int(current.argmax()),'gradient_evaluations':step_index+1})
                gamma=min(gamma*1.2,2*c)
            u,k=current,int(current.argmax())
        else:
            u,k=expp_1d(windows,x,m,centre,len(x)//2,60); history=[]
        return {'u':u,'k':k,'gradient_evaluations':60 if c>=1e-20 else 0,'runtime_seconds':perf_counter()-start,
                'diagnostic_replay_gradient_evaluations':0,'trace':history}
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
