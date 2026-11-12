import numpy as np
from numpy.lib.stride_tricks import as_strided
from .math_utils_v2 import proj_simplex_vector, build_difference_matrix


def build_sliding_matrix(y: np.ndarray, M: int) -> np.ndarray:
    """Build [M x L] sliding window matrix. Vectorized via stride tricks."""
    N = len(y)
    L = N - M + 1
    # strides trick: safe copy to ensure C-contiguous complex128
    y_c = np.ascontiguousarray(y, dtype=np.complex128)
    shape = (M, L)
    strides = (y_c.strides[0], y_c.strides[0])
    Y = as_strided(y_c, shape=shape, strides=strides).copy()
    return Y


def stci_coarse_localization(Y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, int]:
    """Vectorized STCI: one matrix multiply + 1D correlation."""
    M, L = Y.shape
    win = max(1, int(np.fix(M / 50)))

    # dechirp all windows at once: [L x M]
    Z = (Y * np.conj(x)[:, None]).T  # [L, M]

    # moving sum along M axis using cumsum (win-length box filter)
    cs = np.cumsum(Z, axis=1)
    if win <= M:
        Zmov = cs[:, win - 1:]
        if win > 1:
            Zmov = Zmov - np.concatenate([np.zeros((L, 1), dtype=cs.dtype), cs[:, :-(win)]], axis=1)
    else:
        Zmov = cs

    J = np.sum(np.abs(Zmov) ** 2, axis=1).real
    return J.astype(np.float64), int(np.argmax(J))


def one_dim_expp(Y: np.ndarray, x: np.ndarray, m_opt: np.ndarray, k_center: int, gate_half_width: int,
                 inner_iter: int = 60):
    M, L = Y.shape
    t = x * m_opt
    v = Y.conj().T @ t  # [L] complex

    gate = np.abs(np.arange(L) - k_center) > gate_half_width
    v = v.copy()
    v[gate] = 0

    w = np.zeros(L, dtype=np.float64)
    w[k_center] = 1.0
    z = w.copy()
    t_fista = 1.0

    v_norm2 = float(np.linalg.norm(v) ** 2)
    lam = 1e-4 * v_norm2
    Lf = 2 * v_norm2

    for _ in range(inner_iter):
        vHz = np.real(np.vdot(v, z))
        grad_f = -2 * np.real(v) * vHz - 2 * np.imag(v) * np.imag(np.vdot(v, z))
        # correct formula: grad_f = -2 * Re(v * (v^H z)) = -2 * Re(v) * Re(v^H z) + 2*Im(v)*Im(v^H z)
        # simpler: grad_f = -2 * np.real(v * (np.conj(v) @ z))  but v^H z is scalar
        grad_f = -2 * np.real(v * np.conj(np.vdot(z, v)))
        grad_expp = -2 * z
        grad = grad_f + lam * grad_expp

        step = 1.0 / (Lf + 2 * lam + 1e-8)
        w_next = proj_simplex_vector(z - step * grad)

        t_next = (1 + np.sqrt(1 + 4 * t_fista**2)) / 2
        alpha = (t_fista - 1) / t_next
        z = w_next + alpha * (w_next - w)

        w = w_next
        t_fista = t_next
        lam = min(lam * 1.5, 10 * v_norm2)

    return w, int(np.argmax(w))


def refine_window_position(
    w_prob: np.ndarray,
    Y: np.ndarray,
    x: np.ndarray,
    m_opt: np.ndarray,
    k_raw: int,
    centroid_half_width: int,
    local_search_half_width: int,
    coherence_mix_weight: float,
):
    L = len(w_prob)

    # centroid refine
    l0 = max(0, k_raw - centroid_half_width)
    r0 = min(L - 1, k_raw + centroid_half_width)
    idx = np.arange(l0, r0 + 1)
    ww = w_prob[l0:r0 + 1]
    k_center = int(np.round((idx * ww).sum() / (ww.sum() + 1e-12)))

    # local rescoring (vectorized)
    low = max(0, k_center - local_search_half_width)
    high = min(L - 1, k_center + local_search_half_width)

    Y_local = Y[:, low:high + 1]          # [M, W]
    t = x * m_opt

    s1 = np.abs(Y_local.conj().T @ t) ** 2  # [W]
    Z_local = Y_local * np.conj(x)[:, None]  # [M, W]
    num = np.abs(np.sum(Z_local, axis=0)) ** 2  # [W]
    den = np.sum(np.abs(Z_local) ** 2, axis=0) + 1e-12  # [W]
    s2 = num / den

    scores = s1 + coherence_mix_weight * s2
    return int(low + int(np.argmax(scores)))


# Precomputed matrices cache (same x for all samples)
_LS_CACHE: dict = {}


def _get_ls_matrices(x: np.ndarray, alpha_tv: float):
    """Cache X1, DDm, per (x hash, alpha_tv). x is the reference LFM signal."""
    key = (id(x), alpha_tv)
    if key not in _LS_CACHE:
        M = len(x)
        absx2 = np.abs(x) ** 2
        X1 = np.diag(absx2)  # X^H X = diag(|x|^2) since X=diag(x)
        Dm = build_difference_matrix(M)
        DDm = Dm.T @ Dm
        _LS_CACHE[key] = (X1, DDm, absx2)
    return _LS_CACHE[key]


def ls_expp_i(y_aligned: np.ndarray, x: np.ndarray, m_init: np.ndarray,
              alpha_tv: float, outer_iter: int, inner_iter: int):
    """
    Fast LS-EXPP-I.
    Key changes vs original:
    - X1 = diag(|x|^2): avoids dense M^2 diag-mat-mul and eigvals
    - Lmax computed once per outer iter analytically from diag + DDm
    - Inner step: direct closed-form beta using Lmax only (no eigvals)
    - No repeated eig per inner iter
    """
    M = len(x)
    X1, DDm, absx2 = _get_ls_matrices(x, alpha_tv)
    Xy = np.conj(x) * y_aligned  # X^H y = conj(x) .* y_aligned (element-wise)

    m = m_init.copy().astype(np.complex128)
    k_scalar = np.vdot(m, Xy) / (np.vdot(m, absx2 * m) + 1e-8)

    rho = np.linspace(-1, 5, inner_iter)

    for _ in range(outer_iter):
        ks2 = float(np.abs(k_scalar) ** 2)
        # H = ks2 * diag(|x|^2) + alpha_tv * DDm
        # Lmax: use spectral norm. For diag part: max eigenvalue = ks2 * max(|x|^2)
        # DDm eigenvalues in [0, 4] (standard diff mat spectral radius)
        # Use power-iteration-free safe upper bound:
        Lmax = ks2 * float(np.max(absx2)) + alpha_tv * 4.0 + 1e-8

        for ii in range(inner_iter):
            lam = rho[ii] * Lmax / 2 - 1
            # safe step size: H2 = H - lam*I, beta = 1 / ||H2||_2_ub
            # upper bound: Lmax + |lam|
            beta = 1.0 / (Lmax + abs(lam) + 1e-8)

            grad = (
                ks2 * (absx2 * m)
                - np.conj(k_scalar) * Xy
                + alpha_tv * (DDm @ m)
                - lam * m
            )
            m = m - beta * grad

            m_rot = np.exp(1j * np.pi / 4) * m
            m_r = np.clip(np.real(m_rot), -np.sqrt(2) / 2, np.sqrt(2) / 2)
            m_i = np.clip(np.imag(m_rot), -np.sqrt(2) / 2, np.sqrt(2) / 2)
            m = np.exp(-1j * np.pi / 4) * (m_r + 1j * m_i)

        k_scalar = np.vdot(m, Xy) / (np.vdot(m, absx2 * m) + 1e-8)

    return m, k_scalar
