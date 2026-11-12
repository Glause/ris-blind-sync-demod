import numpy as np
from ris_blind_sync.solver.core import hard_quantize, proj_simplex, build_sliding_matrix
from ris_blind_sync.learning.features import build_iq_context

def test_simplex_projection():
    x=proj_simplex(np.array([-.4,.2,1.7,.1]))
    assert np.all(x>=-1e-12) and np.isclose(x.sum(),1.)

def test_qpsk_hard_quantizer():
    x=hard_quantize(np.array([.8+.1j,-.2+.9j,-.7-.1j,.1-.8j]))
    q=np.array([1,1j,-1,-1j])
    assert np.all(np.min(np.abs(x[:,None]-q[None,:]),axis=1)<1e-12)

def test_sliding_window_shape():
    assert build_sliding_matrix(np.arange(10,dtype=np.complex128),4).shape==(4,7)

def test_iq_feature_shape():
    f=build_iq_context(np.zeros(32,dtype=np.complex128),np.ones(8,dtype=np.complex128),5)
    assert f.shape==(2,321) and np.isfinite(f).all()
