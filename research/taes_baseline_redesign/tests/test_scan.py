import numpy as np
import pytest
from research.taes_baseline_redesign.methods.full_delay import solve,ScanConfig,expp_window,EXPPConfig
from research.taes_baseline_redesign.methods.am_dp import AMConfig
from research.taes_baseline_redesign.interfaces import Budget,Status,Ledger,BudgetStop
from research.taes_baseline_redesign.objective import Problem,evaluate_hard


def test_scan_and_truncation():
    y=np.array([0,2,1j,3,1]);x=np.array([1,2,1j])
    r=solve(y,x,ScanConfig(inner=AMConfig(starts=2,max_iterations=3)))
    assert r.diagnostics['visited_delays']==[0,1,2] and r.diagnostics['complete_scan']
    assert r.work['delays_completed']==3
    p=Problem(y,x)
    for row in r.diagnostics['windows']:assert np.isclose(row['objective'],evaluate_hard(p,row['delay'],row['hard']).objective)
    t=solve(y,x,budget=Budget(max_delays=1))
    assert t.status==Status.BUDGET_EXHAUSTED and not t.diagnostics['complete_scan']
    assert t.diagnostics['coverage']==1/3 and t.hard is not None


def test_order_and_no_output():
    with pytest.raises(ValueError):solve(np.ones(5),np.ones(2),ScanConfig(order=(0,1)))
    r=solve(np.ones(5),np.ones(2),budget=Budget(max_evaluations=0))
    assert r.status==Status.NO_FEASIBLE and r.hard is None


def test_scan_configuration_types():
    assert isinstance(ScanConfig().inner,AMConfig)
    assert isinstance(ScanConfig(method='expp').inner,EXPPConfig)
    with pytest.raises(TypeError,match='requires EXPPConfig'):ScanConfig(method='expp',inner=AMConfig())
    with pytest.raises(TypeError,match='requires AMConfig'):ScanConfig(method='am_dp',inner=EXPPConfig())
    with pytest.raises(ValueError,match='Scan method'):ScanConfig(method='unknown')


def test_native_adapter_exact_mapping():
    from ris_blind_sync.solver.core import ls_expp_i,m_sign_init,hard_quantize
    y=np.array([1,2j,.5,3j,2]);x=np.array([1,.5j,2])
    c=EXPPConfig(outer=1,inner=4);r=expp_window(y,x,1,c)
    m,g=ls_expp_i(y[1:4],x,m_sign_init(y[1:4],x),6.,1,4)
    np.testing.assert_array_equal(r.continuous,m)
    np.testing.assert_array_equal(r.hard,hard_quantize(m))
    assert r.diagnostics['native_gain']==g and r.work['gradients']==4
    assert np.isclose(r.common_objective,evaluate_hard(Problem(y,x),1,r.hard).objective)
    s=solve(y,x,ScanConfig(inner=c,method='expp'))
    assert s.diagnostics['complete_scan']


def test_timing_exclusive_and_time_limit():
    now=[0.];l=Ledger(Budget(max_seconds=10),clock=lambda:now[0])
    with l.phase('solve'):
        now[0]=1
        with l.phase('initialization'):now[0]=3
        now[0]=5
    assert l.timing()['initialization_seconds']==2 and l.timing()['solve_seconds']==3
    now[0]=11
    with pytest.raises(BudgetStop):l.check()
