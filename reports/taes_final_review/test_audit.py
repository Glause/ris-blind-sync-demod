import numpy as np
from reports.taes_final_review.engine import candidate_scores,demod
from reports.taes_final_review.run import case

def test_block_gradient_hessian_finite_difference():
    rng=np.random.default_rng(14);q=rng.normal(size=16)+1j*rng.normal(size=16);y=rng.normal(size=320)+1j*rng.normal(size=320);x=np.exp(1j*rng.normal(size=320));g=.7+.4j;lam=2.
    d=rng.normal(size=16)+1j*rng.normal(size=16);eps=1e-6
    D=np.diff(np.eye(16),axis=0);a=(abs(x)**2).reshape(16,20).sum(1);b=(np.conj(x)*y).reshape(16,20).sum(1)
    H=abs(g)**2*np.diag(a)+6*D.T@D-lam*np.eye(16)
    gradient=H@q-np.conj(g)*b
    def f(z):return .5*np.sum(abs(y-g*x*np.repeat(z,20))**2)+3*np.sum(abs(np.diff(z))**2)-lam/2*np.vdot(z,z).real
    np.testing.assert_allclose((f(q+eps*d)-f(q-eps*d))/(2*eps),np.vdot(gradient,d).real,rtol=1e-7)
    np.testing.assert_allclose(np.sum(abs(np.diff(np.repeat(q,20)))**2),np.sum(abs(np.diff(q))**2))

def test_complex_phase_pairing_preserves_noise_and_magnitude():
    a=case(-4,15,'positive_real');b=case(-4,15,'uniform_phase');clean=np.zeros(3200,complex);k=a['k_true'];clean[k:k+320]=10**(-4/20)*a['x']*a['truth']
    np.testing.assert_allclose(a['y']-clean,b['y']-np.exp(1j*b['phi'])*clean,atol=1e-14)
    np.testing.assert_array_equal(a['truth'],b['truth']);assert a['k_true']==b['k_true']

def test_profile_score_and_hard_gain_refit_match_full_record_residual():
    rng=np.random.default_rng(16);y=rng.normal(size=320)+1j*rng.normal(size=320);x=np.ones(320);m=rng.normal(size=320)+1j*rng.normal(size=320)
    scores,d=candidate_scores(y,x,m,np.vdot(y,y).real)
    g=np.vdot(m,y)/d
    np.testing.assert_allclose(scores['regularized'],-.5*np.sum(abs(y-g*m)**2)-3*np.sum(abs(np.diff(m))**2))
