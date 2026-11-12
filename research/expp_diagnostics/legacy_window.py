"""Explicit algorithmic port of the archived prototype, including its discrepancies."""
from time import perf_counter
import numpy as np
import torch
from ris_blind_sync.solver.core import build_sliding_matrix,m_sign_init,ls_expp_i
from .window import geometry_torch


def coarse_matlab(y,x):
    windows=build_sliding_matrix(y,len(x)); z=(windows*np.conj(x)[:,None]).T
    w=max(1,len(x)//50); before=w//2; after=w-1-before
    padded=np.pad(z,((0,0),(before,after)))
    cs=np.pad(np.cumsum(padded,axis=1),((0,0),(1,0)))
    moving=cs[:,w:]-cs[:,:-w]
    return int(np.argmax(np.sum(abs(moving)**2,axis=1)))


def modulation_native(y,x,initial):
    m=initial.copy(); ax=abs(x)**2; xy=np.conj(x)*y; alpha=4.
    g=np.vdot(m,xy)/(np.vdot(m,ax*m)+1e-8)
    # Exact eigenvalue for first diagonal 1, interior/last diagonal 2.
    dmax=2+2*np.cos(2*np.pi/(2*len(m)+1))
    floor_hits=0
    for _ in range(5):
        gs=float(abs(g)**2); L=gs+alpha*dmax
        for rho in np.linspace(-1,5,60):
            penalty=rho*L/2-1; denominator=abs(L-penalty)
            floor_hits+=int(denominator<1e-12); step=1/max(denominator,1e-12)
            gram=np.empty_like(m); gram[1:-1]=-m[:-2]+2*m[1:-1]-m[2:]
            gram[0]=m[0]-m[1]; gram[-1]=-m[-2]+2*m[-1]
            m-=step*(gs*ax*m-np.conj(g)*xy+alpha*gram-penalty*m)
            z=np.exp(1j*np.pi/4)*m; b=np.sqrt(2.)/2
            m=np.exp(-1j*np.pi/4)*(np.clip(z.real,-b,b)+1j*np.clip(z.imag,-b,b))
        g=np.vdot(m,xy)/(np.vdot(m,ax*m)+1e-8)
    return m,g,floor_hits,float(penalty)


def optimize(y,t,k,initial=None,device='cuda:1',trace=False):
    start=perf_counter(); n,m=len(y),len(t); dev=torch.device(device)
    torch.empty(0,device=dev); torch.cuda.reset_peak_memory_stats(dev)
    b=np.outer(np.conj(y),t).T
    re=torch.tensor(b.real,device=dev,dtype=torch.float64); im=torch.tensor(b.imag,device=dev,dtype=torch.float64)
    wt=torch.zeros((m,n),device=dev,dtype=torch.float64)
    if initial is None: wt[torch.arange(m,device=dev),k+torch.arange(m,device=dev)]=1
    else: wt=torch.tensor(initial.T,device=dev,dtype=torch.float64)
    z=wt.clone(); momentum=1.; yn=float(np.vdot(y,y).real)
    penalty=1e-4*yn; gamma=1.5*yn
    denominator=2*yn*float(np.vdot(t,t).real)+2*gamma*4*m+1e-8
    indices=torch.arange(1,n+1,device=dev,dtype=torch.float64); history=[]
    if trace:
        row=wt.sum(0); cr=(wt*re).sum(); ci=(wt*im).sum()
        initial_components=torch.stack((-(cr*cr+ci*ci),m+(row*row).sum()-2*(wt*wt).sum(),((row[1:]-row[:-1])**2).sum()))
    for iteration in range(60):
        row=z.sum(0); cr=(z*re).sum(); ci=(z*im).sum()
        # Intentionally retain the conjugation discrepancy in the archived script.
        gradient=-2*(cr*re-ci*im)
        lap=2*row-torch.cat((torch.zeros(1,device=dev),row[:-1]))-torch.cat((row[1:],torch.zeros(1,device=dev)))
        lap[0]=row[0]-row[1]; lap[-1]=row[-1]-row[-2]
        gradient+=2*gamma*lap[None,:]+penalty*(2*row[None,:]-4*z)
        proposal=z-gradient/denominator
        u=proposal.sort(1,descending=True).values; cs=u.cumsum(1); rho=(u>(cs-1)/indices).sum(1)-1
        threshold=(cs.gather(1,rho[:,None]).squeeze(1)-1)/(rho+1)
        nxt=(proposal-threshold[:,None]).clamp_min(0)
        next_momentum=(1+np.sqrt(1+4*momentum**2))/2
        z=nxt+(momentum-1)/next_momentum*(nxt-wt); wt=nxt; momentum=next_momentum
        if trace:
            row=wt.sum(0); cr=(wt*re).sum(); ci=(wt*im).sum()
            h=m+(row*row).sum()-2*(wt*wt).sum(); tv=((row[1:]-row[:-1])**2).sum()
            history.append(torch.stack((-(cr*cr+ci*ci),h,tv)))
        penalty=min(penalty*1.5,10*yn)
    structure=geometry_torch(wt)
    torch.cuda.synchronize(dev); elapsed=perf_counter()-start
    peak=torch.cuda.max_memory_allocated(dev)
    logs=[]
    if trace:
        values=torch.stack(history).cpu().numpy(); previous=initial_components.cpu().numpy(); lam=1e-4*yn
        for i,(f,h,tv) in enumerate(values):
            logs.append({'stage':i+1,'lambda_raw':lam,'gamma_raw':gamma,'raw_data_objective':float(f),
                         'ppm_penalty':float(h),'row_tv_interior':float(tv),
                         'raw_penalized_objective':float(f+lam*h+gamma*tv),
                         'raw_penalized_objective_before':float(previous[0]+lam*previous[1]+gamma*previous[2]),
                         'gradient_evaluations':i+1,'gradient_is_historical_inconsistent':True})
            lam=min(lam*1.5,10*yn)
            previous=np.asarray([f,h,tv])
    return wt.T.cpu().numpy(),{'runtime_seconds':elapsed,'gradient_evaluations':60,
         'peak_cuda_allocated_bytes':int(peak),'trace':logs,'device':str(dev),'geometry':structure}
