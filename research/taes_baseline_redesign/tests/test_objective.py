import json
import numpy as np
import pytest
from research.taes_baseline_redesign.objective import (Problem,Q,exact_gain,full_objective,
    window_plus_outside,evaluate_hard,window_objective,hard_sequence)
from research.taes_baseline_redesign.enumeration import enumerate_joint
from research.taes_baseline_redesign.interfaces import Ledger,Budget,BudgetStop,Status,result


@pytest.mark.parametrize('m,n',[(1,1),(1,4),(3,3),(4,7)])
@pytest.mark.parametrize('alpha',[0.,6.])
def test_three_objective_paths(m,n,alpha):
    rng=np.random.default_rng(21+m+n);x=(.2+rng.random(m))*np.exp(1j*rng.normal(size=m))
    y=rng.normal(size=n)+1j*rng.normal(size=n);p=Problem(y,x,alpha)
    for k in range(p.L):
        s=Q[rng.integers(4,size=m)];e=evaluate_hard(p,k,s)
        expected=np.linalg.lstsq((x*s)[:,None],y[k:k+m],rcond=None)[0][0]
        np.testing.assert_allclose(e.gain,expected,atol=1e-12)
        np.testing.assert_allclose([full_objective(p,k,e.gain,s),window_plus_outside(p,k,e.gain,s)],e.objective,atol=1e-12)
        g=.3+.8j
        assert np.isclose(full_objective(p,k,g,s),window_plus_outside(p,k,g,s))


def test_window_only_ranking_is_detectably_wrong():
    p=Problem(np.array([0,0,5,5],complex),np.ones(2),0.)
    s=np.ones(2,complex)
    assert window_objective(p.window(0),p.x,0,s,0)==0
    assert window_objective(p.window(2),p.x,5,s,0)==0
    assert evaluate_hard(p,2,s).objective < evaluate_hard(p,0,s).objective


def test_rotation_scope_and_zero_data():
    p=Problem(np.array([1,1j,2,1],complex),np.array([2,1,.5],complex),6.)
    s=Q[[1,3,2]];value=evaluate_hard(p,1,s).objective
    for phase in Q: assert np.isclose(evaluate_hard(p,1,s*phase).objective,value)
    assert not np.isclose(full_objective(p,1,1,s),full_objective(p,1,1,s*1j))
    z=Problem(np.zeros(4),np.ones(2),0.)
    assert evaluate_hard(z,0,Q[[0,1]]).gain==0
    assert evaluate_hard(z,0,Q[[0,1]]).objective==0


@pytest.mark.parametrize('length',range(1,8))
def test_exact_joint_reference_all_delays(length):
    rng=np.random.default_rng(130+length)
    y=rng.normal(size=length+1)+1j*rng.normal(size=length+1)
    x=(.3+rng.random(length))*np.exp(1j*rng.normal(size=length))
    a=enumerate_joint(y,x,.3);b=enumerate_joint(y,x,.3,symmetry_reduced=True)
    assert a['visited_delays']==b['visited_delays']==[0,1]
    assert a['evaluations']==2*4**length
    assert b['evaluations']==2*4**(length-1)
    assert np.isclose(a['objective'],b['objective'],atol=1e-10)


@pytest.mark.parametrize('y,x,alpha',[(np.ones(2),np.zeros(1),6.),([],[],6.),([1],[1,2],6.),([np.nan],[1],6.),([1],[1],-1)])
def test_invalid_problem(y,x,alpha):
    with pytest.raises(ValueError): Problem(y,x,alpha)


def test_interfaces_budget_and_json():
    ledger=Ledger(Budget(max_evaluations=1));p=Problem([1,2],[1],0.)
    e=ledger.evaluate(p,0,np.ones(1,complex))
    with pytest.raises(BudgetStop):ledger.evaluate(p,1,np.ones(1,complex))
    r=result('test',{'seed':0},ledger,(0,np.ones(1,complex),e),Status.BUDGET_EXHAUSTED,'max_evaluations')
    json.dumps(r.to_dict(),allow_nan=False)
    assert r.refit_gain==exact_gain(p,0,r.hard)
    for k in [-1,2,.5,True]:
        with pytest.raises(ValueError):p.window(k)
    with pytest.raises(ValueError):hard_sequence([1+1j],1)
    with pytest.raises(ValueError):Budget(max_evaluations=-1)
