"""Real W derivatives, geometry, and GPU PG on the full N-by-M domain."""
from time import perf_counter
import numpy as np
import torch
from ris_blind_sync.solver.core import proj_simplex


def project_columns(w):
    return np.column_stack([proj_simplex(w[:,j]) for j in range(w.shape[1])])


def project_sam_columns(w,kappa):
    """General Part-II capped column-simplex projection (radar uses kappa=1)."""
    w=np.asarray(w,float); kappa=np.asarray(kappa,float)
    if kappa.shape!=(w.shape[1],) or np.any(kappa<1) or np.any(kappa>w.shape[0]) or kappa.sum()>w.shape[0]:
        raise ValueError('Invalid SAM cardinalities')
    low=w.min(0)-1.; high=w.max(0)
    for _ in range(80):
        mid=(low+high)/2; mass=np.clip(w-mid,0,1).sum(0)
        low=np.where(mass>kappa,mid,low); high=np.where(mass>kappa,high,mid)
    return np.clip(w-(low+high)/2,0,1)


def sam_penalty(w,kappa):
    return float(np.sum(kappa)+np.sum(w.sum(1)**2)-2*np.sum(w*w))


def tv_value_gradient(row, boundary=True):
    if boundary:
        d=np.diff(np.r_[0.,row,0.]); return float(d@d),2*(2*row-np.r_[0.,row[:-1]]-np.r_[row[1:],0.])
    d=np.diff(row); g=np.zeros_like(row); g[:-1]-=2*d; g[1:]+=2*d
    return float(d@d),g


def order_value_gradient(w):
    prefix=np.cumsum(w[:,1:],axis=0)-w[:,1:]
    suffix=np.cumsum(w[:,:-1][::-1],axis=0)[::-1]-w[:,:-1]
    g=np.zeros_like(w); g[:,:-1]+=prefix; g[:,1:]+=suffix
    return float(np.sum(w[:,:-1]*prefix)),g


def components(w,y,t):
    c=np.vdot(y,w@t); row=w.sum(axis=1)
    f=-float(abs(c)**2); gf=-2*np.real(np.conj(c)*np.outer(np.conj(y),t))
    h=w.shape[1]+float(row@row)-2*float(np.sum(w*w))
    gh=2*row[:,None]-4*w
    tv,gr=tv_value_gradient(row); order,go=order_value_gradient(w)
    return {'data':(f,gf),'ppm':(h,gh),'tv':(tv,np.broadcast_to(gr[:,None],w.shape).copy()),'order':(order,go)}


def majorizer_h(w,reference):
    m=w.shape[1]
    return m+float(np.sum(w.sum(axis=1)**2))-4*float(np.sum(w*reference))+2*float(np.sum(reference*reference))


def geometry(w):
    n,m=w.shape; row=w.sum(axis=1); selected=w.argmax(axis=0)
    support=np.zeros(n,dtype=int); support[np.unique(selected)]=1
    runs=int(np.count_nonzero(np.diff(np.r_[0,support,0])==1))
    tv,_=tv_value_gradient(row)
    order,_=order_value_gradient(w)
    starts=np.arange(n-m+1); diagonal=np.sum(w[starts[None,:]+np.arange(m)[:,None],np.arange(m)[:,None]],axis=0)
    return {'ppm_penalty':float(m+row@row-2*np.sum(w*w)),
       'column_sum_max_error':float(np.max(abs(w.sum(axis=0)-1))),
       'collision_rate':float(1-len(np.unique(selected))/m),'support_runs':runs,
       'hard_adjacent_order_violations':int(np.count_nonzero(np.diff(selected)<0)),
       'soft_order_penalty':order,'row_tv':tv,
       'k_row_peak':int(np.clip(row.argmax(),0,n-m)),
       'k_contiguous':int(diagonal.argmax()),
       'distance_to_contiguous':float(np.sqrt(max(0.,np.sum(w*w)+m-2*np.max(diagonal))))}


def geometry_torch(wt):
    """The same diagnostics without transferring a dense matrix to the CPU."""
    m,n=wt.shape; dev=wt.device; row=wt.sum(0); selected=wt.argmax(1).cpu().numpy()
    support=np.zeros(n,dtype=int); support[np.unique(selected)]=1
    idx=torch.arange(m,device=dev)[:,None]+torch.arange(n-m+1,device=dev)[None,:]
    scores=wt.gather(1,idx).sum(0)
    norm=(wt*wt).sum(); prefix=wt[1:].cumsum(1)-wt[1:]
    order=(wt[:-1]*prefix).sum()
    difference=row-torch.cat((torch.zeros(1,device=dev,dtype=wt.dtype),row[:-1]))
    return {'ppm_penalty':float(m+(row*row).sum()-2*norm),
        'column_sum_max_error':float((wt.sum(1)-1).abs().max()),
        'collision_rate':float(1-len(np.unique(selected))/m),
        'support_runs':int(np.count_nonzero(np.diff(np.r_[0,support,0])==1)),
        'hard_adjacent_order_violations':int(np.count_nonzero(np.diff(selected)<0)),
        'soft_order_penalty':float(order),'row_tv':float((difference*difference).sum()+row[-1]**2),
        'k_row_peak':int(torch.clamp(row.argmax(),0,n-m)),
        'k_contiguous':int(scores.argmax()),
        'distance_to_contiguous':float(torch.sqrt(torch.clamp(norm+m-2*scores.max(),min=0)))}


def optimize(y,t,k_init,*,end_lambda=.1,tv=0.,order=0.,stages=6,inner=10,device='cuda:1',trace=False,initial=None):
    """Phi=f/s+lambda*h/M+gamma*TV/2+eta*p_order/(M-1).

    One-sided quadratic curvature, rather than a falsely labelled Lipschitz norm,
    bounds the full objective from above. The data Hessian is negative semidefinite.
    Every fixed-stage step is checked for descent when trace=True.
    """
    start=perf_counter(); n,m=len(y),len(t); dev=torch.device(device)
    if dev.type=='cuda':
        torch.empty(0,device=dev)  # initialize the requested device before memory-stat reset
        torch.cuda.reset_peak_memory_stats(dev)
    scale=max(float(np.vdot(y,y).real*np.vdot(t,t).real),1e-20)
    b=np.outer(np.conj(y),t).T/np.sqrt(scale)
    re=torch.tensor(b.real,device=dev,dtype=torch.float64); im=torch.tensor(b.imag,device=dev,dtype=torch.float64)
    wt=torch.zeros((m,n),device=dev,dtype=torch.float64)
    if initial is None: wt[torch.arange(m,device=dev),k_init+torch.arange(m,device=dev)]=1.
    else: wt=torch.tensor(initial.T,device=dev,dtype=torch.float64)
    indices=torch.arange(1,n+1,device=dev,dtype=torch.float64); history=[]; evals=0
    def project(a):
        u=a.sort(dim=1,descending=True).values; c=u.cumsum(1); rho=(u>(c-1)/indices).sum(1)-1
        theta=(c.gather(1,rho[:,None]).squeeze(1)-1)/(rho+1)
        return (a-theta[:,None]).clamp_min(0)
    def values(a,lam):
        row=a.sum(0); cr=(a*re).sum(); ci=(a*im).sum()
        h=m+(row*row).sum()-2*(a*a).sum()
        diff=row-torch.cat((torch.zeros(1,device=dev),row[:-1])); tvv=(diff*diff).sum()+row[-1]**2
        prefix=a[1:].cumsum(1)-a[1:]
        po=(a[:-1]*prefix).sum()
        f=-(cr*cr+ci*ci)
        return f+lam*h/m+tv*tvv/2+order*po/max(m-1,1),f,h,tvv,po
    penalties=np.geomspace(min(1e-4,end_lambda),end_lambda,stages)
    for stage,lam in enumerate(penalties):
        upper=max(1e-3,lam*max(2*m-4,0)/m+4*tv*m+2*order*n/max(m-1,1))
        before=float(values(wt,lam)[0]) if trace else None
        for _ in range(inner):
            row=wt.sum(0); cr=(wt*re).sum(); ci=(wt*im).sum()
            grad=-2*(cr*re+ci*im)+lam*(2*row[None,:]-4*wt)/m
            if tv:
                lap=2*row-torch.cat((torch.zeros(1,device=dev),row[:-1]))-torch.cat((row[1:],torch.zeros(1,device=dev)))
                grad+=tv*lap[None,:]
            if order:
                go=torch.zeros_like(wt)
                go[:-1]+=wt[1:].cumsum(1)-wt[1:]
                go[1:]+=wt[:-1].flip(1).cumsum(1).flip(1)-wt[:-1]
                grad+=order*go/max(m-1,1)
            next_w=project(wt-grad/upper); evals+=1; wt=next_w
        if trace:
            val,f,h,tvv,po=[float(v) for v in values(wt,lam)]
            if val>before+1e-8*max(1,abs(before)): raise RuntimeError('Quadratic upper-curvature descent check failed')
            history.append({'stage':stage+1,'lambda_normalized':float(lam),'lambda_raw':float(scale*lam/m),
              'gamma_raw':float(scale*tv/2),'eta_raw':float(scale*order/max(m-1,1)),
              'normalized_objective_before':before,'normalized_objective':val,'raw_data_objective':f*scale,
              'ppm_penalty':h,'row_tv':tvv,'soft_order_penalty':po,'upper_curvature':upper,
              'gradient_lipschitz_bound':2+lam*max(4,abs(2*m-4))/m+4*tv*m+2*order*n/max(m-1,1),
              'cumulative_gradient_evaluations':evals})
    structure=geometry_torch(wt)
    if dev.type=='cuda': torch.cuda.synchronize(dev)
    elapsed=perf_counter()-start
    peak=int(torch.cuda.max_memory_allocated(dev)) if dev.type=='cuda' else 0
    return wt.T.cpu().numpy(),{'runtime_seconds':elapsed,'gradient_evaluations':evals,
            'peak_cuda_allocated_bytes':peak,'trace':history,'data_scale':scale,'device':str(dev),'geometry':structure}
