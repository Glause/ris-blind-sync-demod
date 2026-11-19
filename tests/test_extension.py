import numpy as np
import pytest
from ris_blind_sync import SimulationConfig, generate_synthetic_case, solve_joint
from ris_blind_sync.solver.core import build_sliding_matrix, expp_1d, ls_expp_i, best_phase_acc
from ris_blind_sync.experiments.taes_extension import direct_slice


def test_trace_and_timing_preserve_original_estimator():
    case=generate_synthetic_case(SimulationConfig(seed=42))
    plain=solve_joint(case['y'],case['x'])
    detailed=solve_joint(case['y'],case['x'],trace=True,profile=True)
    assert plain['k_est']==detailed['k_est']==1540
    np.testing.assert_array_equal(plain['m_est_hard'],detailed['m_est_hard'])
    np.testing.assert_array_equal(plain['w_prob'],detailed['w_prob'])
    assert len(detailed['trace']['iterations'])==3
    for step in detailed['trace']['iterations']:
        assert len(step['selected'])==8 and len(step['refined_scores'])==8
    times=detailed['timings_seconds']
    assert times['mathematical_e2e']>=sum(v for k,v in times.items() if k!='mathematical_e2e')


def test_direct_slicer_recovers_four_phase_states_up_to_global_rotation():
    x=np.ones(40,dtype=complex)
    truth=np.tile([1,1j,-1,-1j],10)
    y=2*np.exp(.3j)*truth
    accuracy,_=best_phase_acc(direct_slice(y,x,0),truth)
    assert accuracy==100.


def test_penalty_ablations_remain_feasible():
    rng=np.random.default_rng(12)
    y=rng.normal(size=20)+1j*rng.normal(size=20)
    x=np.ones(8,dtype=complex)
    for mode in ('homotopy','none','fixed_terminal'):
        m,g=ls_expp_i(y[:8],x,np.ones(8,dtype=complex),6.,2,12,penalty_mode=mode)
        assert np.isfinite(m).all() and np.isfinite(g)
        assert np.all(abs(m.real)+abs(m.imag)<=1+1e-12)
    windows=build_sliding_matrix(y,8)
    distribution,k=expp_1d(windows,x,np.ones(8),3,4,12,extreme_point=False)
    assert np.isclose(distribution.sum(),1) and np.min(distribution)>=0 and 0<=k<13
    with pytest.raises(ValueError):
        ls_expp_i(y[:8],x,x,6.,1,2,penalty_mode='unregistered')
