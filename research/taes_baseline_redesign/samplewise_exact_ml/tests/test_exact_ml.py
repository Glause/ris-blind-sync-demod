import numpy as np
import pytest
from research.taes_baseline_redesign.samplewise_exact_ml.solver import (
    Q,phase_sweep,positive_gain,full_window,canonical)
from research.taes_baseline_redesign.samplewise_exact_ml.correctness import (
    exhaustive,instances,interval_reference)


@pytest.mark.parametrize('model',['complex','positive'])
@pytest.mark.parametrize('name,m,c',list(instances()))
def test_every_instance_against_all_qpsk(name,m,c,model):
    r=phase_sweep(c,m,trace=True) if model=='complex' else positive_gain(c,m)
    e=exhaustive(c,m,model)
    assert e['evaluated']==4**m
    assert np.isin(r.hard,Q).all()
    assert np.any(np.all(e['optimal_sequences']==r.indices,axis=1)),(name,m,model,r.indices,e['indices'])
    np.testing.assert_allclose(r.explained_energy,e['best_score'],rtol=3e-12,atol=1e-310)
    if model=='complex':assert np.array_equal(canonical(r.indices,c!=0),r.indices)
    again=phase_sweep(c,m) if model=='complex' else positive_gain(c,m)
    assert np.array_equal(r.indices,again.indices)


@pytest.mark.parametrize('m',range(1,9))
def test_dense_insertion_gain_residual_and_delay_ranking(m):
    rng=np.random.default_rng(930000+m);n=m+3
    x=(.3+rng.random(m))*np.exp(1j*rng.normal(size=m))
    y=rng.normal(size=n)+1j*rng.normal(size=n);E=np.vdot(x,x).real
    for model in ['complex','positive']:
        values=[]
        for k in range(n-m+1):
            P=np.eye(n,dtype=complex)[:,k:k+m];c=np.diag(x).conj().T@P.conj().T@y
            np.testing.assert_array_equal(P.conj().T@y,y[k:k+m])
            oracle=exhaustive(c,E,model);values.append(oracle['best_score'])
            r=phase_sweep(c,E) if model=='complex' else positive_gain(c,E)
            g=np.linalg.lstsq((P@(x*r.hard))[:,None],y,rcond=None)[0][0]
            if model=='positive':g=max(0.,float(g.real))
            np.testing.assert_allclose(r.gain,g,atol=1e-12)
            residual=y-r.gain*(P@(x*r.hard))
            np.testing.assert_allclose(np.vdot(residual,residual).real,np.vdot(y,y).real-r.explained_energy,atol=1e-11)
            if model=='complex':
                for q in Q:
                    rotated=q*r.hard; rg=np.vdot(rotated,c)/E
                    np.testing.assert_allclose(rg*q,r.gain,atol=1e-12)
        scan=full_window(y,x,model)
        np.testing.assert_allclose(scan['scores'],values,rtol=1e-12,atol=1e-11)
        assert scan['k']==int(np.argmax(values))
        assert scan['visited_delays']==n-m+1 and scan['coverage']==1.
        assert scan['phase_sweep_calls']==(n-m+1 if model=='complex' else 0)


@pytest.mark.parametrize('m',[2,4,17,160,320])
def test_event_updates_against_independent_interval_reference(m):
    for seed in range(5):
        rng=np.random.default_rng(780000+m+seed);c=rng.normal(size=m)+1j*rng.normal(size=m)
        r=phase_sweep(c,1,trace=True)
        np.testing.assert_allclose(r.explained_energy,interval_reference(c),rtol=3e-12)
        assert len(r.trace['interval_edges'])==r.trace['intervals']+1


def test_ties_zero_and_positive_gain_scope():
    for model in ['complex','positive']:
        r=full_window(np.zeros(7),np.ones(3),model)
        assert r['k']==0 and r['gain']==0 and np.all(r['hard']==1)
        assert r['visited_delays']==5
    # Positive-real gain cannot absorb an arbitrary common alphabet rotation.
    c=np.array([1+2j,3-1j]);r=positive_gain(c,2)
    assert r.gain>=0
    assert max(0.,np.vdot(1j*r.hard,c).real)**2/2<r.explained_energy
    # Boundary coordinate ties use alphabet order 1,j,-1,-j.
    assert np.array_equal(positive_gain([1+1j,-1+1j,0],3).indices,[0,1,0])


@pytest.mark.parametrize('c,energy',[([],1),([np.nan],1),([np.inf],1),([1],0),([1],-1),([1],np.inf)])
def test_invalid_inputs(c,energy):
    for fun in [phase_sweep,positive_gain]:
        with pytest.raises(ValueError):fun(c,energy)


def test_window_only_residual_is_not_a_delay_score():
    r=full_window([0,0,5,5],[1,1],'positive')
    assert r['k']==2
    np.testing.assert_allclose(r['explained_energy'],50.,rtol=1e-14)
    assert r['residual_squared']==0
