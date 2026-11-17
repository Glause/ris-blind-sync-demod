import numpy as np
import pytest
from research.taes_baseline_redesign.campaign_fast import dp,am,full_scan
from research.taes_baseline_redesign.methods.am_dp import fixed_gain_dp
from research.taes_baseline_redesign.objective import Problem,evaluate_hard


@pytest.mark.parametrize('m',[1,4,16,320])
def test_jit_conditional_equivalence(m):
    rng=np.random.default_rng(600+m);z=rng.normal(size=m)+1j*rng.normal(size=m);x=(.2+rng.random(m))*np.exp(1j*rng.normal(size=m))
    for g in [0j,.7+.2j]:
        a,v=fixed_gain_dp(z,x,g);b=dp(z,x,g,6.)
        np.testing.assert_array_equal(a,b)
    b,g,v,n,trace=am(z,x,np.ones(m,complex),12)
    assert np.max(np.diff(trace),initial=0)<1e-9
    assert np.isclose(evaluate_hard(Problem(z,x),0,b).objective,v,atol=1e-10)


def test_scan_full_size_api_and_coverage():
    r=full_scan(np.ones(12,complex),np.ones(4,complex),iterations=2)
    assert r['visited']==9 and r['complete_scan']
    t=full_scan(np.ones(3200,complex),np.ones(320,complex),seconds=.01,iterations=2)
    assert t['visited']<2881 and not t['complete_scan']


@pytest.mark.parametrize('m',[1,4,16,320])
def test_am_matches_reference_stopping_rules(m):
    from research.taes_baseline_redesign.methods.am_dp import solve_window,AMConfig
    from research.taes_baseline_redesign.initialization import observed_sequence
    rng=np.random.default_rng(700+m);y=rng.normal(size=m)+1j*rng.normal(size=m);x=np.exp(1j*rng.normal(size=m))
    p=Problem(y,x);s=observed_sequence(p,0)
    hard,g,v,_,_=am(y,x,s,12);r=solve_window(y,x,0,AMConfig(starts=1,max_iterations=12))
    assert np.isclose(v,r.common_objective,atol=1e-9)
    np.testing.assert_array_equal(hard,r.hard)
