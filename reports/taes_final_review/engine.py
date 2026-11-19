"""Isolated TAES audit receivers; production remains frozen until evidence review."""
import numpy as np
from time import perf_counter
from ris_blind_sync.solver.core import (build_sliding_matrix,stci_coarse,expp_1d,m_sign_init,
    ls_expp_i,hard_quantize,best_phase_acc,_difference_gram_product)


def demod(z,x,structure='samplewise'):
    initial=m_sign_init(z,x)
    if structure=='samplewise':return ls_expp_i(z,x,initial,6.,2,60)
    if len(x)!=320:raise ValueError('Known block control requires original M=320')
    a=(abs(x)**2).reshape(16,20).sum(1);b=(np.conj(x)*z).reshape(16,20).sum(1)
    q=initial.reshape(16,20).mean(1).copy();g=np.vdot(q,b)/(np.vdot(q,a*q)+1e-8)
    rot=np.exp(1j*np.pi/4);bound=np.sqrt(.5)
    for _ in range(2):
        C=float(abs(g)**2*a.max()+24+1e-8)
        for rho in np.linspace(-1,5,60):
            lam=rho*C/2-1;grad=abs(g)**2*a*q-np.conj(g)*b+6*_difference_gram_product(q)-lam*q
            q=q-grad/(C+abs(lam)+1e-8);t=rot*q
            q=np.conj(rot)*(np.clip(t.real,-bound,bound)+1j*np.clip(t.imag,-bound,bound))
        g=np.vdot(q,b)/(np.vdot(q,a*q)+1e-8)
    return np.repeat(q,20),g


def candidate_scores(z,x,m,record_energy):
    t=x*m;c=np.vdot(t,z);d=float(np.vdot(t,t).real);raw=float(abs(c)**2)
    exact=raw/d if d>1e-30 else 0.
    q=hard_quantize(m);h=x*q;hard=float(abs(np.vdot(h,z))**2/np.vdot(h,h).real)
    return dict(raw=raw,profile=raw/(d+1e-8),regularized=-.5*(record_energy-exact)-3*float(np.sum(abs(np.diff(m))**2)),hard=hard),d


def solve(y,x,delay='native_expp',score='raw',structure='samplewise',trace=True):
    tick=perf_counter();Y=build_sliding_matrix(y,len(x));k=stci_coarse(Y,x);coarse=k;m=m_sign_init(Y[:,k],x);hist=[]
    energy=float(np.vdot(y,y).real)
    for outer in range(3):
        centre=k
        mask=abs(np.arange(Y.shape[1])-k)<=len(x)//2
        if delay=='native_expp':u,raw=expp_1d(Y,x,m,k,len(x)//2,60)
        else:
            v=Y.conj().T@(x*m)
            vg=v.copy();vg[~mask]=0
            raw=k if np.vdot(vg,vg).real<1e-20 else int(np.argmax(np.where(mask,abs(v)**2,-np.inf)))
            u=np.zeros(Y.shape[1]);u[raw]=1
        pool=np.arange(max(0,raw-8),min(Y.shape[1],raw+9))
        fast=abs(Y[:,pool].conj().T@(x*m))**2
        order=np.argsort(fast)[::-1];retained=pool[order[:8]];best=None;fits=[]
        for j in retained:
            mc,g=demod(Y[:,j],x,structure);scores,norm=candidate_scores(Y[:,j],x,mc,energy)
            fits.append(dict(k=int(j),scores=scores,norm=norm,gain_real=float(g.real),gain_imag=float(g.imag)))
            if best is None or scores[score]>best[0]:best=(scores[score],int(j),mc,g)
        _,k,m,g=best
        if trace:hist.append(dict(outer=outer,centre=centre,gate_min=int(np.flatnonzero(mask)[0]),gate_max=int(np.flatnonzero(mask)[-1]),
            raw_delay=int(raw),pool=pool.tolist(),fast=fast.tolist(),ranked=pool[order].tolist(),fits=fits,selected=k))
    return dict(k=k,m=m,g=g,coarse=coarse,history=hist,runtime=perf_counter()-tick)


def accuracy(m,truth):return best_phase_acc(hard_quantize(m),truth)[0]
