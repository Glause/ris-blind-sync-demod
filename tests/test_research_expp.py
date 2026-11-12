"""Gates before any EXPP research validation/test runs."""
import itertools
import numpy as np
from research.expp_diagnostics.window import (components,project_columns,geometry,
    tv_value_gradient,majorizer_h,optimize)
from research.expp_diagnostics.modulation import solve,configurations
from ris_blind_sync import SimulationConfig,generate_synthetic_case
from ris_blind_sync.solver.core import ls_expp_i,m_sign_init


def test_w_all_component_gradients_finite_differences():
    rng=np.random.default_rng(37)
    for n,m in [(6,3),(9,4)]:
        y=rng.normal(size=n)+1j*rng.normal(size=n); t=rng.normal(size=m)+1j*rng.normal(size=m)
        w=project_columns(rng.normal(size=(n,m)))
        for name,(value,gradient) in components(w,y,t).items():
            for _ in range(4):
                direction=rng.normal(size=w.shape); direction/=np.linalg.norm(direction)
                eps=1e-6
                fd=(components(w+eps*direction,y,t)[name][0]-components(w-eps*direction,y,t)[name][0])/(2*eps)
                np.testing.assert_allclose(fd,np.sum(gradient*direction),rtol=2e-6,atol=2e-7)


def test_documented_data_gradient_is_not_silently_reused():
    rng=np.random.default_rng(37)
    y=rng.normal(size=6)+1j*rng.normal(size=6); t=rng.normal(size=3)+1j*rng.normal(size=3)
    w=rng.normal(size=(6,3)); c=np.vdot(y,w@t)
    correct=components(w,y,t)['data'][1]
    historical=-2*np.real(np.conj(c)*np.outer(y,np.conj(t)))
    assert np.linalg.norm(correct-historical)>np.linalg.norm(correct)*.1


def test_ppm_not_contiguous_and_not_ordered():
    n,m=7,3
    for rows in itertools.permutations(range(n),m):
        w=np.zeros((n,m)); w[list(rows),range(m)]=1
        info=geometry(w)
        assert info['ppm_penalty']==0 and info['collision_rate']==0
        if info['support_runs']==1 and info['hard_adjacent_order_violations']==0:
            assert np.all(np.diff(rows)==1)
    fragmented=np.zeros((n,m)); fragmented[[0,3,6],range(m)]=1
    permuted=np.zeros((n,m)); permuted[[3,2,1],range(m)]=1
    assert geometry(fragmented)['support_runs']==3
    assert geometry(permuted)['support_runs']==1 and geometry(permuted)['hard_adjacent_order_violations']==2


def test_tv_boundary_runs_and_simplex_projection_and_majorant():
    for a in range(6):
        support=np.zeros(9); support[a:a+3]=1
        assert tv_value_gradient(support)[0]==2
    rng=np.random.default_rng(19); w=project_columns(rng.normal(size=(8,4))); ref=project_columns(rng.normal(size=(8,4)))
    np.testing.assert_allclose(w.sum(0),1,atol=1e-14); assert np.min(w)>=0
    dummy_y=np.ones(8,complex); dummy_t=np.ones(4,complex)
    h=components(w,dummy_y,dummy_t)['ppm'][0]
    assert h>=-1e-12 and majorizer_h(w,ref)>=h-1e-12
    np.testing.assert_allclose(majorizer_h(w,w),h,atol=1e-12)


def test_legacy_modulation_matches_production_without_changing_it():
    case=generate_synthetic_case(SimulationConfig(seed=42)); k=case['n_delay_true_1based']-1
    y=case['y'][k:k+case['M']]; x=case['x']
    old,g=ls_expp_i(y,x,m_sign_init(y,x),6.,2,60)
    new=solve(y,x,configurations()['legacy_current_120'],trace=True)
    np.testing.assert_array_equal(new['m_cont'],old); assert new['gain']==g
    assert new['gradient_evaluations']==120 and len(new['trace'])==122


def test_normalized_w_solver_descent_and_feasibility():
    rng=np.random.default_rng(2); y=rng.normal(size=20)+1j*rng.normal(size=20)
    t=np.exp(1j*rng.normal(size=5))
    w,info=optimize(y,t,4,end_lambda=.1,tv=.001,order=.01,stages=3,inner=4,device='cpu',trace=True)
    np.testing.assert_allclose(w.sum(0),1,atol=1e-12); assert np.min(w)>=0
    assert info['gradient_evaluations']==12
    assert all(s['normalized_objective']<=s['normalized_objective_before']+1e-10 for s in info['trace'])


def test_contiguous_convex_hull_identity_and_curvature():
    from research.expp_diagnostics.window_runner import w_of_u
    from ris_blind_sync.solver.core import build_sliding_matrix
    rng=np.random.default_rng(3); n,m=14,5
    y=rng.normal(size=n)+1j*rng.normal(size=n); t=rng.normal(size=m)+1j*rng.normal(size=m)
    u=project_columns(rng.normal(size=(n-m+1,1)))[:,0]
    w=w_of_u(u,n,m); Y=build_sliding_matrix(y,m)
    np.testing.assert_allclose(w.T@y,Y@u,atol=1e-12)
    np.testing.assert_allclose(abs(np.vdot(y,w@t))**2,abs(np.vdot(Y.conj().T@t,u))**2,atol=1e-12)


def test_torch_geometry_matches_numpy():
    import torch
    from research.expp_diagnostics.window import geometry_torch
    rng=np.random.default_rng(9); w=project_columns(rng.normal(size=(12,4)))
    a,b=geometry(w),geometry_torch(torch.tensor(w.T.copy()))
    for key in a: np.testing.assert_allclose(a[key],b[key],atol=1e-11)


def test_order_penalty_is_not_zero_on_every_legal_window_mixture():
    from research.expp_diagnostics.window_runner import w_of_u
    from research.expp_diagnostics.window import order_value_gradient
    u=np.array([.5,0,0,.5]); w=w_of_u(u,5,2)
    # Both mixture components are legal globally ordered windows. Cross-products
    # of independent column marginals nevertheless incur the proposed penalty.
    assert order_value_gradient(w)[0]==.25


def test_unpenalized_free_gain_scaling_and_collision_counterexample():
    z=np.array([.1,.2j,-.1,-.2j])
    f=[]
    for eps in [.1,.01,.001]:
        m=eps*z; g=1/eps
        assert np.max(abs(m.real)+abs(m.imag))<=1
        np.testing.assert_allclose(g*m,z,atol=1e-15)
        f.append(float(np.linalg.norm(np.diff(m))**2))
    np.testing.assert_allclose(np.asarray(f[:-1])/np.asarray(f[1:]),100)
    y=np.array([1,0],complex); t=np.ones(2,complex)
    collided=np.array([[1.,1.],[0.,0.]])
    valid=np.eye(2)
    c=components(collided,y,t); v=components(valid,y,t)
    assert c['data'][0]+.1*c['ppm'][0]<v['data'][0]
    assert c['data'][0]+2*c['ppm'][0]>v['data'][0]


def test_native_delay_trace_is_exact_production_update():
    from research.expp_diagnostics import delay
    from ris_blind_sync.solver.core import build_sliding_matrix,expp_1d
    rng=np.random.default_rng(16)
    y=rng.normal(size=85)+1j*rng.normal(size=85); x=np.exp(1j*np.arange(17)**2*.04)
    m=np.tile([1,1j,-1,-1j],5)[:17]
    u,k=expp_1d(build_sliding_matrix(y,17),x,m,24,8,60)
    result=delay.solve(y,x,m,24,'native',trace=True)
    np.testing.assert_array_equal(u,result['u']); assert k==result['k']


def test_general_sam_projection_and_error_bound():
    from scipy.optimize import linear_sum_assignment
    from research.expp_diagnostics.window import project_sam_columns,sam_penalty
    rng=np.random.default_rng(10); z=rng.normal(size=(7,2)); kappa=np.array([2,1])
    w=project_sam_columns(z,kappa)
    np.testing.assert_allclose(w.sum(0),kappa,atol=1e-13)
    assert np.min(w)>=0 and np.max(w)<=1
    clone=np.repeat(np.arange(2),kappa); rows,cols=linear_sum_assignment(-w[:,clone])
    hard=np.zeros_like(w); hard[rows,clone[cols]]=1
    assert sam_penalty(hard,kappa)==0
    nu=3*np.sqrt(kappa.sum())*np.sum((1+2*kappa)*(1+np.sqrt(kappa)))
    assert np.linalg.norm(w-hard)<=nu*sam_penalty(w,kappa)+1e-12
    one=project_sam_columns(z,np.ones(2))
    np.testing.assert_allclose(one,project_columns(z),atol=1e-13)
