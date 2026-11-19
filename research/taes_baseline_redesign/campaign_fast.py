"""Full-size research kernels. Production sources are never modified."""
import time
import numpy as np
from numba import njit
from .objective import Q
from .initialization import observed_sequence


@njit(cache=True)
def dp(z,x,g,alpha):
    q=np.array([1+0j,1j,-1+0j,-1j]);M=len(x);back=np.zeros((M,4),np.int8)
    prev=np.empty(4)
    for a in range(4):prev[a]=.5*abs(z[0]-g*x[0]*q[a])**2
    for i in range(1,M):
        nxt=np.empty(4)
        for a in range(4):
            best=1e300;ix=0
            for b in range(4):
                v=prev[b]+.5*alpha*abs(q[a]-q[b])**2
                if v<best:best=v;ix=b
            back[i,a]=ix;nxt[a]=best+.5*abs(z[i]-g*x[i]*q[a])**2
        prev=nxt
    ix=np.argmin(prev);m=np.empty(M,np.complex128);m[-1]=q[ix]
    for i in range(M-1,0,-1):ix=back[i,ix];m[i-1]=q[ix]
    return m


@njit(cache=True)
def fit(z,x,m):
    c=0j;d=0.
    for i in range(len(m)):t=x[i]*m[i];c+=np.conj(t)*z[i];d+=abs(t)**2
    return c/d


@njit(cache=True)
def cost(z,x,m,g,alpha):
    v=0.
    for i in range(len(m)):
        v+=.5*abs(z[i]-g*x[i]*m[i])**2
        if i:v+=.5*alpha*abs(m[i]-m[i-1])**2
    return v


@njit(cache=True)
def am(z,x,initial,iterations):
    m=initial.copy();g=fit(z,x,m);history=np.empty(iterations*3+1);history[0]=cost(z,x,m,g,6.);used=0
    best_m=m.copy();best_v=history[0];seen=np.empty((iterations+1,len(m)),np.complex128);seen[0]=m
    for i in range(iterations):
        old=m.copy();g=fit(z,x,m);oldv=cost(z,x,m,g,6.);history[3*i+1]=oldv
        m=dp(z,x,g,6.);history[3*i+2]=cost(z,x,m,g,6.);used=i+1
        g=fit(z,x,m);v=cost(z,x,m,g,6.);history[3*i+3]=v
        if v<best_v:best_v=v;best_m=m.copy()
        same=True
        for j in range(len(m)):
            if old[j]!=m[j]:same=False
        if same:break
        repeated=False
        for s in range(i+1):
            if np.all(seen[s]==m):repeated=True
        seen[i+1]=m
        if repeated or abs(oldv-v)<=1e-10+1e-10*max(1.,abs(oldv)):break
    g=fit(z,x,best_m)
    return best_m,g,best_v,used,history[:3*used+1]


def full_scan(y,x,method='am_dp',seed=0,seconds=None,starts=2,iterations=12,order_mode='ascending'):
    from ris_blind_sync.solver.core import m_sign_init,ls_expp_i,hard_quantize
    from .objective import Problem
    started=time.perf_counter();L=len(y)-len(x)+1;M=len(x);rng=np.random.default_rng(seed)
    rng_start=rng.bit_generator.state
    objectives=np.full(L,np.nan);all_hard=np.zeros((L,M),np.int8);iteration_counts=np.zeros(L,np.int32)
    histories=[];best=None;covered=0;states=0;gradients=0;dp_calls=0;objectives_count=0;gain_fits=0
    local_traces=np.full((L,starts if method=='am_dp' else 1,3*iterations+1 if method=='am_dp' else 1),np.nan)
    energy=float(np.vdot(y,y).real);reference=Problem(y,x)
    if order_mode=='stci':
        from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse
        _,statistic=stci_coarse(build_sliding_matrix(y,M),x,return_statistic=True)
        order=np.argsort(-statistic,kind='stable')
    else:order=np.arange(L)
    for k in order:
        if seconds is not None and time.perf_counter()-started>=seconds:break
        z=y[k:k+M];outside=.5*(energy-float(np.vdot(z,z).real));local=None
        for s in range(starts if method=='am_dp' else 1):
            if method=='am_dp':
                initial=observed_sequence(reference,k) if s==0 else Q[rng.integers(0,4,size=M)]
                m,g,v,n,trace=am(z,x,initial,iterations);states+=n*16*(M-1)
                iteration_counts[k]+=n
                dp_calls+=n;objectives_count+=3*n+1;gain_fits+=2*n+2
            else:
                c,g0=ls_expp_i(z,x,m_sign_init(z,x),6.,2,60);m=hard_quantize(c);g=fit(z,x,m)
                v=cost(z,x,m,g,6.);gradients+=120;trace=np.array([v]);objectives_count+=1;gain_fits+=4
            if local is None or v<local[2]:local=(m,g,float(v),trace)
            local_traces[k,s,:len(trace)]=trace+outside
        m,g,v,trace=local;v+=outside;objectives[k]=v;all_hard[k]=np.rint(np.angle(m)/(np.pi/2)).astype(np.int8)%4
        covered+=1
        if best is None or v<best['objective']:
            best=dict(k=k,hard=m.copy(),gain=g,objective=v)
        histories.append([time.perf_counter()-started,best['objective'],k])
    return dict(**(best or {}),method='full_'+method,seconds=time.perf_counter()-started,
        status='completed' if covered==L else 'budget',coverage=covered/L,visited=covered,complete_scan=covered==L,
        work={'dp_transitions':states,'dp_calls':dp_calls,'objective_evaluations':objectives_count,'gain_fits':gain_fits,'gradients':gradients,'delays':covered},
        rng_initial_state=rng_start,rng_final_state=rng.bit_generator.state,
        window_objectives=objectives,window_hard=all_hard,window_iterations=iteration_counts,window_conditional_trajectories=local_traces,trajectory=np.array(histories))
