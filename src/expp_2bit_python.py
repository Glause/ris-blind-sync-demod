"""
Python复刻版：expp_2bit.m

功能：
1) 复现 Matlab 纯优化联合求解流程（EXPP + AM + LS-EXPP-I）
2) 增强窗位置估计精度（解决 W 偏差几个点的问题）

说明：
- 代码尽量按原始 Matlab 逻辑等价翻译
- 在“窗位置定位”处增加了两级精修：
  A. 峰值邻域质心修正（centroid refine）
  B. 局部离散重搜索（local rescoring）
"""

from dataclasses import dataclass
import numpy as np


# ============================================================================
# 参数定义
# ============================================================================

@dataclass
class ExpParams:
    c: float = 3e8
    prt: float = 80e-6
    tp: float = 8e-6
    B: float = 10e6
    snr_db: float = 0.0
    lambda_radar: float = 3e-2
    vr: float = 0.0

    f_modulation: float = 1e6
    module_type: int = 1  # 0 周期, 1 随机, 2 复合

    alpha_tv: float = 5.0
    max_am_iter: int = 4
    iter_num_outer: int = 5
    iter_num_inner: int = 60

    # 窗位置精修相关
    refine_half_width: int = 4      # 局部重搜索半宽
    centroid_half_width: int = 2    # 峰值质心半宽

    seed: int = 1234


# ============================================================================
# 工具函数
# ============================================================================

def proj_simplex_vector(v: np.ndarray) -> np.ndarray:
    """向量投影到概率单纯形 {x>=0, sum(x)=1}"""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho_candidates = np.where(u > (cssv - 1) / (np.arange(len(v)) + 1))[0]
    rho = rho_candidates[-1]
    theta = (cssv[rho] - 1) / (rho + 1)
    return np.maximum(v - theta, 0.0)


def hard_quantize_2bit(m: np.ndarray) -> np.ndarray:
    """最终硬判决到 {1, j, -1, -j}"""
    out = np.zeros_like(m, dtype=np.complex128)
    idx_real = np.abs(np.real(m)) >= np.abs(np.imag(m))
    idx_imag = ~idx_real
    out[idx_real] = np.sign(np.real(m[idx_real])) + 0j
    out[idx_imag] = 1j * np.sign(np.imag(m[idx_imag]))

    # 避免 sign(0)=0
    out[np.real(out) == 0 + 0j] = 1 + 0j
    out[np.imag(out) == 0 + 0j] = out[np.imag(out) == 0 + 0j]
    return out


def best_quadrant_alignment(m_hat: np.ndarray, m_true: np.ndarray):
    """消除四象限整体相位模糊"""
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
    """等价 Matlab: D1=eye(M); D1(1,:)=[]; D1(end+1,:)=0; D_m=-eye(M)+D1"""
    D1 = np.eye(M, dtype=np.float64)
    D1 = D1[1:, :]
    D1 = np.vstack([D1, np.zeros((1, M), dtype=np.float64)])
    Dm = -np.eye(M, dtype=np.float64) + D1
    return Dm


# ============================================================================
# 信号生成（等价 Matlab）
# ============================================================================

def generate_signal(p: ExpParams):
    rng = np.random.default_rng(p.seed)

    prf = 1.0 / p.prt
    mu = p.B / p.tp
    fs = 4 * p.B
    ts = 1 / fs
    M = int(np.fix(p.tp / ts))
    N = int(np.fix(p.prt / ts))

    t0 = np.arange(M) / M * p.tp
    t = np.arange(N) * ts

    fc = p.c / p.lambda_radar
    R = (rng.random() + 5) * 1e3
    fd = 2 * p.vr / p.lambda_radar
    delay_time = 2 * R / p.c
    n_delay = int(np.round(delay_time / ts))

    st_lfm = np.exp(1j * np.pi * mu * t0**2)

    sr = np.zeros(N, dtype=np.complex128)
    if n_delay + M <= N:
        sr[n_delay:n_delay + M] = st_lfm * np.exp(1j * 2 * np.pi * fd * t0)

    # 调制
    ms = np.array([0, np.pi / 2, np.pi, 1.5 * np.pi])
    N_split = int(2 * p.tp * p.f_modulation)
    N_meta = int(M / N_split)
    rd = np.tile(ms, int(M / N_meta / 2))

    m = np.zeros(M, dtype=np.complex128)
    ind = 0
    temp_phase = 0.0
    for i in range(M):
        if (i % N_meta) == 0:
            ind += 1
            if p.module_type == 1:
                temp_phase = ms[rng.integers(0, len(ms))]
            elif p.module_type == 0:
                temp_phase = rd[ind - 1]
            else:
                temp_phase = ms[rng.integers(0, len(ms))] + rd[ind - 1]
        m[i] = np.exp(1j * temp_phase)

    if n_delay + M <= N:
        sr[n_delay:n_delay + M] *= m

    # 加噪
    gs = 10 ** (p.snr_db / 20)
    noise = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    y = gs * sr + noise

    return {
        "y": y,
        "x": st_lfm,
        "true_m": m,
        "N": N,
        "M": M,
        "n_delay_true_1based": n_delay + 1,
        "prf": prf,
        "fc": fc,
    }


# ============================================================================
# 核心算法
# ============================================================================

def stci_coarse_localization(y: np.ndarray, x: np.ndarray):
    N = len(y)
    M = len(x)
    L = N - M + 1

    Y_mat = np.zeros((M, L), dtype=np.complex128)
    for k in range(L):
        Y_mat[:, k] = y[k:k + M]

    W_stci = max(1, int(np.fix(M / 50)))
    J = np.zeros(L, dtype=np.float64)

    # movsum 等价
    for k in range(L):
        z = Y_mat[:, k] * np.conj(x)
        csum = np.convolve(z, np.ones(W_stci), mode="same")
        J[k] = np.sum(np.abs(csum) ** 2)

    k_init = int(np.argmax(J))
    return Y_mat, J, k_init


def one_dim_expp_location(Y_mat: np.ndarray, x: np.ndarray, m_opt: np.ndarray, k_init: int):
    M, L = Y_mat.shape

    t = x * m_opt
    v_corr = Y_mat.conj().T @ t

    gate_mask = np.abs(np.arange(L) - k_init) > (M / 2)
    v_corr = v_corr.copy()
    v_corr[gate_mask] = 0

    w = np.zeros(L, dtype=np.float64)
    w[k_init] = 1.0
    z_w = w.copy()
    t_fista = 1.0

    lambda_w = 1e-4 * np.linalg.norm(v_corr) ** 2
    L_fw = 2 * np.linalg.norm(v_corr) ** 2

    for _ in range(60):
        # grad f(w) = -2 Re( v .* (v^H z) )
        grad_f = -2 * np.real(v_corr * np.vdot(v_corr, z_w))
        grad_expp = -2 * z_w
        grad = grad_f + lambda_w * grad_expp

        eta = 1.0 / (L_fw + 2 * lambda_w + 1e-8)
        w_next = proj_simplex_vector(z_w - eta * grad)

        t_next = (1 + np.sqrt(1 + 4 * t_fista**2)) / 2
        alpha = (t_fista - 1) / t_next
        z_w = w_next + alpha * (w_next - w)

        w = w_next
        t_fista = t_next
        lambda_w = min(lambda_w * 1.5, 10 * np.linalg.norm(v_corr) ** 2)

    k_est = int(np.argmax(w))
    return w, k_est, v_corr


def refine_window_position(w_prob: np.ndarray,
                           Y_mat: np.ndarray,
                           x: np.ndarray,
                           m_opt: np.ndarray,
                           k_est: int,
                           centroid_half_width: int = 2,
                           refine_half_width: int = 4):
    """
    窗位置精修（针对“偏几个点”）

    Step A: 质心修正
      在峰值附近做加权质心得到更稳定中心
    Step B: 局部重搜索
      在 [k_center-r, k_center+r] 内，用相干评分重新选离散最佳点
    """
    L = len(w_prob)

    # A) 邻域质心
    l = max(0, k_est - centroid_half_width)
    r = min(L - 1, k_est + centroid_half_width)
    idx = np.arange(l, r + 1)
    ww = w_prob[l:r + 1]
    if np.sum(ww) > 1e-12:
        k_center = int(np.round(np.sum(idx * ww) / np.sum(ww)))
    else:
        k_center = k_est

    # B) 局部重搜索（评分更贴近最终任务）
    M = len(x)
    low = max(0, k_center - refine_half_width)
    high = min(L - 1, k_center + refine_half_width)

    t = x * m_opt

    best_k = k_center
    best_score = -np.inf
    for k in range(low, high + 1):
        yk = Y_mat[:, k]
        # 混合评分：
        # 1) coherent corr with x*m
        s1 = np.abs(np.vdot(yk, t)) ** 2
        # 2) dechirp energy concentration with x
        z = yk * np.conj(x)
        s2 = np.abs(np.sum(z)) ** 2 / (np.sum(np.abs(z) ** 2) + 1e-12)
        score = s1 + 0.2 * s2
        if score > best_score:
            best_score = score
            best_k = k

    return int(best_k)


def ls_expp_i_recover(y1: np.ndarray,
                      x: np.ndarray,
                      m_init: np.ndarray,
                      alpha_tv: float,
                      iter_num_outer: int,
                      iter_num_inner: int):
    M = len(x)

    Dm = build_difference_matrix(M)
    DDm = Dm.T @ Dm

    X_mat = np.diag(x)
    X1 = X_mat.conj().T @ X_mat
    Xy1 = X_mat.conj().T @ y1

    m1 = m_init.copy()
    k_scalar = (np.vdot(m1, Xy1)) / (np.vdot(m1, X1 @ m1) + 1e-8)

    rho = np.linspace(-1, 5, iter_num_inner)

    for _ in range(iter_num_outer):
        H = (np.abs(k_scalar) ** 2) * X1 + alpha_tv * DDm
        Lmax = np.max(np.linalg.eigvals(H).real)

        for ii in range(iter_num_inner):
            lam = rho[ii] * Lmax / 2 - 1
            H2 = (np.abs(k_scalar) ** 2) * X1 + alpha_tv * DDm - lam * np.eye(M)
            eig_abs_max = np.max(np.abs(np.linalg.eigvals(H2)))
            beta = 1.0 / (eig_abs_max + 1e-12)

            partial = (
                (np.abs(k_scalar) ** 2) * (X1 @ m1)
                - np.conj(k_scalar) * Xy1
                + alpha_tv * (DDm @ m1)
                - lam * m1
            )
            m1 = m1 - beta * partial

            # 旋转投影（严格对应 Matlab）
            m1 = np.exp(1j * np.pi / 4) * m1
            m1_real = np.clip(np.real(m1), -np.sqrt(2) / 2, np.sqrt(2) / 2)
            m1_imag = np.clip(np.imag(m1), -np.sqrt(2) / 2, np.sqrt(2) / 2)
            m1 = np.exp(-1j * np.pi / 4) * (m1_real + 1j * m1_imag)

        k_scalar = (np.vdot(m1, Xy1)) / (np.vdot(m1, X1 @ m1) + 1e-8)

    return m1, k_scalar


def expp_2bit_solver(p: ExpParams):
    data = generate_signal(p)
    y = data["y"]
    x = data["x"]
    true_m = data["true_m"]
    N = data["N"]
    M = data["M"]

    print("--- 开始联合求解 (Python EXPP + AM + LS-EXPP-I) ---")

    # 粗定位
    Y_mat, J_energy, k_init = stci_coarse_localization(y, x)

    # 初始化 m
    s_init = Y_mat[:, k_init] * np.conj(x)
    phi_init = np.angle(np.sum(s_init**4)) / 4
    s_rot = s_init * np.exp(-1j * phi_init)
    m_opt = np.sign(np.real(s_rot)) + 1j * np.sign(np.imag(s_rot))
    m_opt[np.real(m_opt) == 0] = 1 + 1j

    current_k_est = k_init
    w_tilde = np.zeros(N - M + 1)

    for it in range(p.max_am_iter):
        print(f"\n>>> 全局 AM 第 {it + 1} 轮 <<<")

        # 阶段1：固定m做1D-EXPP定位
        w_tilde, k_raw, _ = one_dim_expp_location(Y_mat, x, m_opt, current_k_est)

        # 精修（新增）
        current_k_est = refine_window_position(
            w_prob=w_tilde,
            Y_mat=Y_mat,
            x=x,
            m_opt=m_opt,
            k_est=k_raw,
            centroid_half_width=p.centroid_half_width,
            refine_half_width=p.refine_half_width,
        )
        print(f"  定位: raw={k_raw + 1} -> refined={current_k_est + 1} (1-based)")

        # 阶段2：固定窗做LS-EXPP-I恢复
        y1 = Y_mat[:, current_k_est]
        m_opt, _ = ls_expp_i_recover(
            y1=y1,
            x=x,
            m_init=m_opt,
            alpha_tv=p.alpha_tv,
            iter_num_outer=p.iter_num_outer,
            iter_num_inner=p.iter_num_inner,
        )

    # 最终判决
    m_hard = hard_quantize_2bit(m_opt)
    best_m, best_acc = best_quadrant_alignment(m_hard, true_m)

    print("\n>>> 联合优化完成 <<<")
    print(f"真实延迟点(1-based): {data['n_delay_true_1based']}")
    print(f"估计延迟点(1-based): {current_k_est + 1}")
    print(f"2-bit正确率: {best_acc:.2f}%")

    return {
        "data": data,
        "Y_mat": Y_mat,
        "J_energy": J_energy,
        "w_tilde": w_tilde,
        "k_est_1based": current_k_est + 1,
        "m_est": best_m,
        "m_cont": m_opt,
        "acc_percent": best_acc,
    }


if __name__ == "__main__":
    params = ExpParams(
        snr_db=0.0,
        module_type=1,
        max_am_iter=4,
        refine_half_width=4,
        centroid_half_width=2,
    )
    out = expp_2bit_solver(params)
