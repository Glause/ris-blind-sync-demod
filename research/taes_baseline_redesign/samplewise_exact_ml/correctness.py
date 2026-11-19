"""Small algebra inputs only. Exhaustive oracle is never imported by inference."""
from itertools import product
import numpy as np


def exhaustive(c, energy, model):
    c = np.asarray(c,complex); m = len(c)
    if not 1 <= m <= 8: raise ValueError('Complete enumeration is restricted to M<=8')
    digits = np.array(list(product(range(4),repeat=m)),dtype=np.int8)
    alphabet = np.array([1,1j,-1,-1j])
    scale = max(np.max(abs(c.real)),np.max(abs(c.imag)))
    normalized = c if scale==0 else c.real/scale+1j*c.imag/scale
    inner = np.conj(alphabet[digits])@normalized
    values = (inner.real**2+inner.imag**2 if model=='complex' else np.maximum(inner.real,0)**2)
    best = float(values.max()); tol = 64*np.finfo(float).eps*m*max(1.,best)
    winners = digits[values>=best-tol]
    k = np.flatnonzero(values>=best-tol)[0]
    return dict(normalized_best=best,tolerance=tol,indices=digits[k],optimal_sequences=winners,
                evaluated=4**m,scale=float(scale),best_score=float(best*(scale/np.sqrt(energy))**2))


def interval_reference(c):
    """Independent O(M^2) support construction, no incremental event updates."""
    c=np.asarray(c,complex); q=np.array([1,1j,-1,-1j]); period=np.pi/2
    events=np.remainder(np.angle(c[c!=0])-np.pi/4,period)
    edges=np.unique(np.r_[0.,events,period]); candidate=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        if hi<=lo:continue
        phi=np.longdouble(lo)+(np.longdouble(hi)-lo)/2
        t=np.asarray(c,np.clongdouble)*np.exp(-1j*phi)
        indices=np.argmax(np.real(np.conj(q[:,None])*t),axis=0)
        candidate.append(float(abs(np.sum(np.conj(q[indices])*c))**2))
    return max(candidate,default=0.)


def instances():
    for m in range(1,9):
        for seed in range(6):
            rng=np.random.default_rng(520000+100*m+seed)
            yield f'random_{seed}',m,rng.normal(size=m)+1j*rng.normal(size=m)
        q=np.array([1,1j,-1,-1j])
        for name,c in [
            ('zero',np.zeros(m,complex)),
            ('ones_repeated_events',np.ones(m,complex)),
            ('diagonal_zero_boundary',np.full(m,1+1j)),
            ('axis_quarter_symmetry',np.resize(q,m)),
            ('zero_components',np.r_[0.,np.ones(max(0,m-2)),1j][:m]),
            ('near_duplicate_events',np.exp(1j*np.resize(np.array([.21,np.nextafter(.21,1.),.21+1e-12]),m))),
            ('near_boundary',np.resize(np.array([1+1j,1+np.nextafter(1.,2.)*1j,1j]),m)),
            ('tiny',np.full(m,1e-150+1e-150j)),
            ('large',np.resize(np.array([1e150,1e150j]),m)),
            ('unbalanced',np.resize(np.array([1+1j,1e-150+2e-150j,0j]),m)),
        ]:yield name,m,np.asarray(c,complex)
