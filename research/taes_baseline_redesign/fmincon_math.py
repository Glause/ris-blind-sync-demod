"""Algebraic mirror for checks only. This module contains NO optimizer."""
import numpy as np


def objective_gradient(z,y,x,g,lam,alpha=6.):
    m=len(x);a=z[:m]+1j*z[m:];r=y-g*x*a;d=np.diff(a)
    adj=np.zeros(m,complex)
    if m>1:adj[:-1]-=d;adj[1:]+=d
    f=.5*np.vdot(r,r).real+alpha/2*np.vdot(d,d).real-lam/2*np.vdot(a,a).real
    h=abs(g)**2*abs(x)**2*a-np.conj(g)*np.conj(x)*y+alpha*adj-lam*a
    return float(f),np.r_[h.real,h.imag]


def diamond_matrix(m):
    i=np.eye(m);return np.block([[i,i],[i,-i],[-i,i],[-i,-i]]),np.ones(4*m)


def control_path(y,x,outer=2,inner=60):
    from ris_blind_sync.solver.core import m_sign_init
    m=m_sign_init(y,x);initial=m.copy()
    gain=lambda a:np.vdot(a,np.conj(x)*y)/(np.vdot(a,abs(x)**2*a)+1e-8)
    g=gain(m);g0=g;paths=[];gains=[]
    for _ in range(outer):
        gains.append(g);C=abs(g)**2*max(abs(x)**2)+24+1e-8;path=[]
        for rho in np.linspace(-1,5,inner):
            lam=rho*C/2-1;path.append(lam)
            _,h=objective_gradient(np.r_[m.real,m.imag],y,x,g,lam)
            m-= (h[:len(x)]+1j*h[len(x):])/(C+abs(lam)+1e-8)
            z=np.exp(1j*np.pi/4)*m;b=np.sqrt(2)/2
            m=np.exp(-1j*np.pi/4)*(np.clip(z.real,-b,b)+1j*np.clip(z.imag,-b,b))
        paths.append(path);g=gain(m)
    return dict(initial=initial,g0=g0,lambda_path=np.array(paths),pass_gains=np.array(gains),continuous=m,gain=g)
