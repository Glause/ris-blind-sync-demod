"""Small independent correctness gates; no final-test seeds are used here."""
import numpy as np
from numpy.testing import assert_allclose
from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse,proj_simplex
from .model import (box_forward,gram_product,penalty,objective_gradient,hessian_product,
                    locate,stci_matrix_free,correlations)


def dense_basis(n,m):
    p=np.zeros((n-m+1,n,m))
    for k in range(len(p)):
        p[k,k+np.arange(m),np.arange(m)]=1
    return p


def test_structured_geometry_and_exact_pullback():
    rng=np.random.default_rng(71)
    for n,m in [(8,3),(7,1),(5,5),(13,6)]:
        p=dense_basis(n,m);u=rng.dirichlet(np.ones(len(p)));w=np.einsum('k,kij->ij',u,p)
        assert_allclose(np.einsum('kij,lij->kl',p,p),m*np.eye(len(p)))
        assert_allclose(box_forward(u,m),w.sum(1),atol=1e-14)
        g=np.maximum(m-abs(np.arange(len(p))[:,None]-np.arange(len(p))),0)
        assert_allclose(gram_product(u,m),g@u,atol=1e-14)
        assert_allclose(penalty(u,m)[0],(m+np.sum(w.sum(1)**2)-2*np.sum(w*w))/m,atol=1e-13)


def test_gradient_and_hessian_finite_differences():
    rng=np.random.default_rng(72);u=rng.normal(size=8);v=rng.normal(size=8)+1j*rng.normal(size=8)
    d=rng.normal(size=8);d/=np.linalg.norm(d);eps=1e-6
    for kind in ['none','one_d','double_one_d','structured','half_structured']:
        val,g,*_=objective_gradient(u,v,3,.4,kind)
        fd=(objective_gradient(u+eps*d,v,3,.4,kind)[0]-objective_gradient(u-eps*d,v,3,.4,kind)[0])/(2*eps)
        assert_allclose(fd,g@d,rtol=1e-7,atol=1e-7)
        gp=objective_gradient(u+eps*d,v,3,.4,kind)[1]
        gm=objective_gradient(u-eps*d,v,3,.4,kind)[1]
        assert_allclose((gp-gm)/(2*eps),hessian_product(d,v,3,.4,kind),atol=1e-7)


def test_error_bound_sharpness_and_zeros():
    rng=np.random.default_rng(73)
    for m,l in [(1,7),(3,2),(3,8),(6,4)]:
        c=2*m-min(m,l-1)
        for _ in range(100):
            u=rng.dirichlet(np.ones(l));h=m*penalty(u,m)[0];q=u@u
            dist=np.sqrt(1+q-2*u.max())
            assert c*(1-q)-1e-10<=h<=(2*m-1)*(1-q)+1e-10
            assert dist<=np.sqrt(2)/c*h+1e-10
        u=np.zeros(l);u[[0,-1]]=.5
        assert_allclose(np.sqrt(1+u@u-2*u.max()),np.sqrt(2)/c*m*penalty(u,m)[0])
        for k in range(l):assert_allclose(penalty(np.eye(l)[k],m)[0],0,atol=1e-13)


def test_closed_form_global_optimum_including_ties():
    rng=np.random.default_rng(74);v=rng.normal(size=9)+1j*rng.normal(size=9)
    for kind in ['one_d','structured']:
        for lam in [0,.01,1,100]:
            best=-max(abs(v)**2)
            for _ in range(100):
                u=rng.dirichlet(np.ones(9))
                assert objective_gradient(u,v,3,lam,kind)[0]>=best-1e-10
            u=np.eye(9)[int(abs(v).argmax())]
            assert_allclose(objective_gradient(u,v,3,lam,kind)[0],best)
    u,r,_=locate(np.zeros(9),3,4,dict(kind='direct'))
    assert r['k']==0
    v=np.ones(9,dtype=complex)
    assert objective_gradient(np.ones(9)/9,v,3,0,'structured')[0]==-1
    assert objective_gradient(np.ones(9)/9,v,3,.1,'structured')[0]>-1


def test_indefinite_tangent_curvature_and_overlap_preference():
    d=np.r_[np.ones(6),-np.ones(6)];m=3
    assert d@gram_product(d,m)-2*m*(d@d)>0
    e=np.r_[1.,-1.,np.zeros(10)]
    assert e@gram_product(e,m)-2*m*(e@e)<0
    u=np.zeros(6);u[[0,1]]=.5
    z=np.zeros(6);z[[0,3]]=.5
    assert_allclose(penalty(u,3)[0],5/6)
    assert_allclose(penalty(z,3)[0],.5)
    assert_allclose(penalty(u,3,'one_d')[0],penalty(z,3,'one_d')[0])


def test_stci_and_correlation_against_independent_sliding_reference():
    rng=np.random.default_rng(75)
    for n,m in [(45,13),(180,100),(800,320)]:
        y=rng.normal(size=n)+1j*rng.normal(size=n);x=np.exp(1j*rng.normal(size=m))
        matrix=build_sliding_matrix(y,m)
        k,expected=stci_coarse(matrix,x,return_statistic=True)
        got,actual=stci_matrix_free(y,x)
        assert k==got
        assert_allclose(actual,expected,atol=1e-9,rtol=1e-11)
        mod=np.exp(1j*rng.normal(size=m))
        assert_allclose(correlations(y,x,mod),np.conj(matrix.conj().T@(x*mod)),atol=1e-12)


def test_matrix_free_pg_descent_and_direct_dominance():
    rng=np.random.default_rng(76);v=rng.normal(size=30)+1j*rng.normal(size=30)
    for kind in ['one_d','structured','half_structured','none']:
        for schedule in ['linear','fixed','negative_start']:
            u,r,tr=locate(v,5,9,dict(kind=kind,lambda_end=.1,schedule=schedule),True)
            assert_allclose(u.sum(),1,atol=1e-12);assert u.min()>=0
            assert r['global_data_gap']>=-1e-12
            assert len(tr)==6 and r['gradient_evaluations']==60


def test_projection_and_degenerate_equivalence():
    rng=np.random.default_rng(77);z=rng.normal(size=7)
    u=proj_simplex(z);assert_allclose(u.sum(),1);assert u.min()>=0
    assert_allclose(penalty(u,1)[0],penalty(u,1,'one_d')[0])
    assert_allclose(penalty(u,1)[1],penalty(u,1,'one_d')[1],atol=1e-14)
    v=rng.normal(size=7)+1j*rng.normal(size=7)
    # Ambient formulas are identical; the conservative step bounds also agree at M=1.
    assert_allclose(hessian_product(z,v,1,.2,'structured'),hessian_product(z,v,1,.2,'one_d'))


def test_nearest_ppm_is_a_legal_window_on_this_domain():
    from itertools import permutations
    rng=np.random.default_rng(78);n,m=5,3;p=dense_basis(n,m)
    for _ in range(10):
        u=rng.dirichlet(np.ones(len(p)));w=np.einsum('k,kij->ij',u,p)
        d_window=min(np.linalg.norm(w-a) for a in p)
        d_ppm=np.inf
        for selected in permutations(range(n),m):
            q=np.zeros((n,m));q[list(selected),np.arange(m)]=1
            d_ppm=min(d_ppm,np.linalg.norm(w-q))
        assert_allclose(d_window,d_ppm)
        assert_allclose(d_window,np.sqrt(m)*np.sqrt(1+u@u-2*u.max()))


def test_strength_controls_have_identical_updates_when_coefficients_match():
    rng=np.random.default_rng(80);v=rng.normal(size=30)+1j*rng.normal(size=30)
    a,_,_=locate(v,5,9,dict(kind='structured',lambda_end=.1))
    b,_,_=locate(v,5,9,dict(kind='half_structured',lambda_end=.2))
    assert_allclose(a,b,atol=1e-13)
    a,_,_=locate(v,5,9,dict(kind='one_d',lambda_end=.1))
    b,_,_=locate(v,5,9,dict(kind='double_one_d',lambda_end=.05))
    assert_allclose(a,b,atol=1e-13)
