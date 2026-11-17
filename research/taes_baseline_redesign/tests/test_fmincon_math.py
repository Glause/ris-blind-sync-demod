import numpy as np
import pytest
from research.taes_baseline_redesign.fmincon_math import objective_gradient,diamond_matrix,control_path


@pytest.mark.parametrize('m',[1,2,3,4,8])
@pytest.mark.parametrize('g',[0j,.7+.5j,-1.2j])
@pytest.mark.parametrize('lam',[-30.,0.,40.])
def test_real_objective_and_gradient(m,g,lam):
    rng=np.random.default_rng(120+m);x=rng.normal(size=m)+1j*rng.normal(size=m);y=rng.normal(size=m)+1j*rng.normal(size=m)
    u=rng.uniform(-1,1,m);v=np.sign(rng.normal(size=m))*(1-abs(u))*.999999
    z=np.r_[u,v];f,h=objective_gradient(z,y,x,g,lam)
    gx=g*x;B=np.block([[np.diag(gx.real),-np.diag(gx.imag)],[np.diag(gx.imag),np.diag(gx.real)]])
    D=np.diff(np.eye(m),axis=0);T=np.block([[D,np.zeros_like(D)],[np.zeros_like(D),D]])
    real_f=lambda q:.5*np.linalg.norm(np.r_[y.real,y.imag]-B@q)**2+3*np.linalg.norm(T@q)**2-lam/2*np.dot(q,q)
    assert np.isclose(f,real_f(z),atol=1e-11)
    fd=np.array([(real_f(z+np.eye(2*m)[j]*1e-6)-real_f(z-np.eye(2*m)[j]*1e-6))/(2e-6) for j in range(2*m)])
    np.testing.assert_allclose(h,fd,atol=2e-7,rtol=2e-7)


@pytest.mark.parametrize('m',[1,4,320])
def test_diamond_exact_not_square_or_circle(m):
    A,b=diamond_matrix(m);assert A.shape==(4*m,2*m) and np.count_nonzero(A)==8*m
    rng=np.random.default_rng(m)
    for _ in range(30):
        z=rng.uniform(-1.2,1.2,2*m)
        assert bool(np.all(A@z<=b))==bool(np.all(abs(z[:m])+abs(z[m:])<=1))
    assert np.max(A@np.r_[np.full(m,.7),np.full(m,.7)]-b)>0


@pytest.mark.parametrize('inner',[1,4,60])
@pytest.mark.parametrize('m',[1,2,3,4,7,320])
def test_readonly_native_control_path(inner,m):
    from ris_blind_sync.solver.core import ls_expp_i,hard_quantize
    rng=np.random.default_rng(62);y=rng.normal(size=m)+1j*rng.normal(size=m);x=np.exp(1j*rng.normal(size=m))
    ctx=control_path(y,x,2,inner);a,g=ls_expp_i(y,x,ctx['initial'],6.,2,inner)
    np.testing.assert_allclose(a,ctx['continuous'],atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(g,ctx['gain'],atol=1e-12)
    assert np.isin(hard_quantize(a),[1,1j,-1,-1j]).all()
