import numpy as np


def proj_simplex_vector(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    idx = np.where(u > (cssv - 1) / (np.arange(len(v)) + 1))[0]
    rho = idx[-1]
    theta = (cssv[rho] - 1) / (rho + 1)
    return np.maximum(v - theta, 0.0)


def hard_quantize_2bit(m: np.ndarray) -> np.ndarray:
    out = np.zeros_like(m, dtype=np.complex128)
    real_dom = np.abs(np.real(m)) >= np.abs(np.imag(m))
    imag_dom = ~real_dom

    real_sign = np.sign(np.real(m[real_dom]))
    real_sign[real_sign == 0] = 1
    out[real_dom] = real_sign.astype(np.complex128)

    imag_sign = np.sign(np.imag(m[imag_dom]))
    imag_sign[imag_sign == 0] = 1
    out[imag_dom] = 1j * imag_sign.astype(np.complex128)

    return out


def best_global_phase_alignment(m_hat: np.ndarray, m_true: np.ndarray):
    best_acc = 0.0
    best_m = m_hat.copy()
    for ph in [1, 1j, -1, -1j]:
        test = m_hat * ph
        acc = np.mean(np.abs(test - m_true) < 1e-3) * 100
        if acc > best_acc:
            best_acc = acc
            best_m = test
    return best_m, best_acc


def build_difference_matrix(M: int) -> np.ndarray:
    D1 = np.eye(M, dtype=np.float64)
    D1 = D1[1:, :]
    D1 = np.vstack([D1, np.zeros((1, M), dtype=np.float64)])
    Dm = -np.eye(M, dtype=np.float64) + D1
    return Dm
