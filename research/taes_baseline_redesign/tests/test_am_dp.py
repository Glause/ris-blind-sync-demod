from itertools import product
import numpy as np
import pytest
from research.taes_baseline_redesign.methods.am_dp import fixed_gain_dp,solve_window,AMConfig
from research.taes_baseline_redesign.objective import Q,Problem,window_objective,exact_gain,evaluate_hard
from research.taes_baseline_redesign.interfaces import Ledger,Budget,Status,BudgetStop


@pytest.mark.parametrize('length',range(1,8))
@pytest.mark.parametrize('alpha',[0.,6.])
def test_conditional_optimum(length,alpha):
    rng=np.random.default_rng(230+length);z=rng.normal(size=length)+1j*rng.normal(size=length)
    x=(.2+rng.random(length))*np.exp(1j*rng.normal(size=length))
    sequences=Q[np.array(list(product(range(4),repeat=length)))];g=.7-.3j
    costs=.5*np.sum(abs(z-g*x*sequences)**2,axis=1)+.5*alpha*np.sum(abs(np.diff(sequences,axis=1))**2,axis=1)
    ledger=Ledger();m,value=fixed_gain_dp(z,x,g,alpha,ledger=ledger)
    assert np.isclose(value,costs.min(),atol=1e-11)
    assert np.isclose(value,window_objective(z,x,g,m,alpha))
    assert ledger.work.dp_calls==1 and ledger.work.dp_transitions==16*(length-1)
    assert ledger.work.dp_states==4*length


@pytest.mark.parametrize('g',[0j,1j])
@pytest.mark.parametrize('length',[1,7])
def test_degenerate_and_ties(g,length):
    z=np.zeros(length);x=np.ones(length)
    m,value=fixed_gain_dp(z,x,g,0.)
    assert np.isin(m,Q).all() and value==.5*length*abs(g)**2
    np.testing.assert_array_equal(m,fixed_gain_dp(z,x,g,0.)[0])


def test_fixed_gain_does_not_fix_first_symbol():
    m,value=fixed_gain_dp(np.array([1j]),np.ones(1),1,6.)
    assert m[0]==1j and value==0


@pytest.mark.parametrize('seed',range(5))
def test_am_monotonic_and_final_gain(seed):
    rng=np.random.default_rng(seed);y=rng.normal(size=14)+1j*rng.normal(size=14)
    x=(.3+rng.random(8))*np.exp(1j*rng.normal(size=8));cfg=AMConfig(starts=3,max_iterations=8)
    r=solve_window(y,x,3,cfg,rng=np.random.default_rng(seed))
    assert r.status==Status.COMPLETED and r.work['initializations']==3
    for start in range(3):
        values=[t['objective'] for t in r.trace if t['start']==start]
        assert np.max(np.diff(values)) <= 1e-9
    p=Problem(y,x,6.);assert np.isclose(r.output_gain,exact_gain(p,3,r.hard))
    assert np.isclose(r.common_objective,evaluate_hard(p,3,r.hard).objective)
    assert r.output_gain==r.refit_gain


@pytest.mark.parametrize('limit',[0,1,4])
def test_am_budget_exit(limit):
    r=solve_window(np.arange(8)+1j,np.ones(4),0,AMConfig(starts=2),budget=Budget(max_evaluations=limit))
    assert r.work['objective_evaluations']<=limit
    assert r.status==(Status.NO_FEASIBLE if limit==0 else Status.BUDGET_EXHAUSTED)
    if limit: assert np.isin(r.hard,Q).all() and r.refit_gain is not None


def test_zero_observation_multistart_and_partial_dp_budget():
    r=solve_window(np.zeros(5),np.ones(3),1)
    assert r.status==Status.COMPLETED and r.common_objective==0 and r.output_gain==0
    assert r.work['initializations']==2
    ledger=Ledger(Budget(max_dp_transitions=17))
    with pytest.raises(BudgetStop):fixed_gain_dp(np.ones(4),np.ones(4),1,ledger=ledger)
    assert ledger.work.dp_transitions==16


def test_time_zero_and_numerical_failure_status():
    r=solve_window([1,2],[1],0,budget=Budget(max_seconds=0.))
    assert r.status==Status.NO_FEASIBLE and r.hard is None
    with pytest.raises(ValueError):fixed_gain_dp([1],[1],np.nan)


def test_internal_monotonicity_failure_is_not_hidden(monkeypatch):
    from research.taes_baseline_redesign.methods import am_dp
    monkeypatch.setattr(am_dp,'fixed_gain_dp',lambda *args,**kwargs:(np.array([1,-1],complex),0.))
    r=solve_window(np.ones(2),np.ones(2),0,AMConfig(starts=1))
    assert r.status==Status.NUMERICAL_FAILURE and r.hard is not None
