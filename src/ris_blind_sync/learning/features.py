"""Identical feature construction for training and inference."""
import numpy as np
from .cnn import CONTEXT_RADIUS

def build_iq_context(y, x, k_center):
    y = np.asarray(y, dtype=np.complex128)
    x = np.asarray(x, dtype=np.complex128)
    n_windows = len(y) - len(x) + 1
    if n_windows <= 0:
        raise ValueError("Received record is shorter than the reference pulse.")
    k_center = int(np.clip(k_center, 0, n_windows - 1))
    reference = np.zeros(len(y), dtype=np.complex128)
    right = min(len(y), k_center + len(x))
    reference[k_center:right] = x[:right-k_center]
    z = y * np.conj(reference)
    center = k_center + len(x)//2
    radius = CONTEXT_RADIUS
    segment = np.zeros(2*radius+1, dtype=np.complex128)
    left, right = max(0, center-radius), min(len(y), center+radius+1)
    offset = left - (center-radius)
    segment[offset:offset+right-left] = z[left:right]
    feature = np.stack((segment.real, segment.imag)).astype(np.float32)
    return (feature-feature.mean())/(feature.std()+1e-12)
