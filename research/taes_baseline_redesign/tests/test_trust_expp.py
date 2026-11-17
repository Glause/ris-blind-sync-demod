import numpy as np
import pytest
from research.taes_baseline_redesign.methods.trust_expp import diamond,hessian,solve_window
from research.taes_baseline_redesign.fmincon_math import objective_gradient


@pytest.mark.parametrize('m',[1,2,4,320])
@pytest.mark.parametrize('lam',[-30.,0.,40.])
def test_exact_sparse_hessian(m,lam):
    rng=np.random.default_rng(941+m);x=rng.normal(size=m)+1j*rng.normal(size=m);y=rng.normal(size=m)+1j*rng.normal(size=m)
    z=rng.normal(size=2*m);d=rng.normal(size=2*m);g=.7+.2j
    H=hessian(x,g,lam);A,_=diamond(m)
    assert H.shape==(2*m,2*m) and A.shape==(4*m,2*m)
    fd=(objective_gradient(z+1e-6*d,y,x,g,lam)[1]-objective_gradient(z-1e-6*d,y,x,g,lam)[1])/2e-6
    np.testing.assert_allclose(H@d,fd,rtol=2e-7,atol=2e-7)
    assert np.max(abs((H-H.T).data),initial=0)==0


def test_real_trust_constr_runs_and_records():
    r=solve_window(np.array([.4+.1j]),np.ones(1),0,seconds=10,maxiter=20)
    assert r['stages'] and all('hess' in s['counts'] for s in r['stages'])
    assert np.isin(r['hard'],[1,1j,-1,-1j]).all()
    assert not r['global_certificate']


@pytest.mark.parametrize('m',[1,2,3,4])
def test_small_convex_stage_slsqp_crosscheck(m):
    from scipy.optimize import minimize
    rng=np.random.default_rng(1001+m);x=rng.normal(size=m)+1j*rng.normal(size=m);y=rng.normal(size=m)+1j*rng.normal(size=m);g=.8-.3j;lam=-30.
    A,c=diamond(m);z=np.zeros(2*m);H=hessian(x,g,lam)
    f=lambda a:objective_gradient(a,y,x,g,lam)[0];jac=lambda a:objective_gradient(a,y,x,g,lam)[1]
    a=minimize(f,z,method='trust-constr',jac=jac,hess=lambda _:H,constraints=[c],options={'gtol':1e-10,'maxiter':200,'sparse_jacobian':True})
    b=minimize(f,z,method='SLSQP',jac=jac,constraints=[c],options={'ftol':1e-12,'maxiter':200})
    assert max(A@a.x-1)<1e-6 and max(A@b.x-1)<1e-6
    assert abs(a.fun-b.fun)<1e-6
