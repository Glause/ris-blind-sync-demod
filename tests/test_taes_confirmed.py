import numpy as np
from ris_blind_sync import TAES_FINAL_PRESET,SimulationConfig,generate_synthetic_case,solve_joint
from ris_blind_sync.solver.core import gated_correlation_argmax,score_candidate,build_sliding_matrix

def test_direct_gate_exclusion_and_zero_energy_fallback():
    Y=np.zeros((2,9),complex);Y[:,0]=100;Y[:,5]=2
    _,k=gated_correlation_argmax(Y,np.ones(2),np.ones(2),5,1)
    assert k==5
    _,k=gated_correlation_argmax(np.zeros_like(Y),np.ones(2),np.ones(2),5,1)
    assert k==5

def test_release_profile_scores_match_exact_residual():
    rng=np.random.default_rng(17);z=rng.normal(size=20)+1j*rng.normal(size=20);m=rng.normal(size=20)+1j*rng.normal(size=20);x=np.ones(20)
    g=np.vdot(m,z)/np.vdot(m,m)
    expected=-.5*np.sum(abs(z-g*m)**2)-3*np.sum(abs(np.diff(m))**2)
    np.testing.assert_allclose(score_candidate(z,x,m,mode='regularized',record_energy=float(np.vdot(z,z).real)),expected)

def test_confirmed_preset_returns_legal_delay_and_alphabet():
    c=generate_synthetic_case(SimulationConfig(seed=18,snr_db=-4));r=solve_joint(c['y'],c['x'],**TAES_FINAL_PRESET)
    assert 0<=r['k_est']<=len(c['y'])-len(c['x'])
    assert set(r['m_est_hard'])<={1,1j,-1,-1j}
    assert r['w_prob'].sum()==1
