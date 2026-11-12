import numpy as np

from .config_v2 import V2Config
from .signal_model_v2 import generate_synthetic_case
from .optimization_core_v2 import (
    build_sliding_matrix,
    stci_coarse_localization,
    one_dim_expp,
    refine_window_position,
    ls_expp_i,
)
from .math_utils_v2 import hard_quantize_2bit, best_global_phase_alignment


def run_optimization_v2(cfg: V2Config):
    data = generate_synthetic_case(cfg)
    y = data["y"]
    x = data["x"]
    m_true = data["m_true"]
    M = data["M"]

    Y = build_sliding_matrix(y, M)
    J, k_init = stci_coarse_localization(Y, x)

    # init m
    s_init = Y[:, k_init] * np.conj(x)
    phi_init = np.angle(np.sum(s_init**4)) / 4
    s_rot = s_init * np.exp(-1j * phi_init)
    m_opt = np.sign(np.real(s_rot)) + 1j * np.sign(np.imag(s_rot))
    zero_mask = (np.real(m_opt) == 0) & (np.imag(m_opt) == 0)
    m_opt[zero_mask] = 1 + 1j

    k_est = k_init
    w_prob = np.zeros(Y.shape[1], dtype=np.float64)

    for _ in range(cfg.max_am_iter):
        gate_half_width = max(1, int(M * cfg.gate_half_width_ratio))
        w_prob, k_raw = one_dim_expp(
            Y=Y,
            x=x,
            m_opt=m_opt,
            k_center=k_est,
            gate_half_width=gate_half_width,
            inner_iter=cfg.expp_inner_iter,
        )

        k_est = refine_window_position(
            w_prob=w_prob,
            Y=Y,
            x=x,
            m_opt=m_opt,
            k_raw=k_raw,
            centroid_half_width=cfg.centroid_half_width,
            local_search_half_width=cfg.local_search_half_width,
            coherence_mix_weight=cfg.coherence_mix_weight,
        )

        y_aligned = Y[:, k_est]
        m_opt, _ = ls_expp_i(
            y_aligned=y_aligned,
            x=x,
            m_init=m_opt,
            alpha_tv=cfg.alpha_tv,
            outer_iter=cfg.ls_outer_iter,
            inner_iter=cfg.ls_inner_iter,
        )

    m_hard = hard_quantize_2bit(m_opt)
    m_best, acc = best_global_phase_alignment(m_hard, m_true)

    return {
        "k_est_1based": k_est + 1,
        "k_true_1based": data["n_delay_true_1based"],
        "m_est": m_best,
        "m_cont": m_opt,
        "m_true": m_true,
        "acc_percent": acc,
        "w_prob": w_prob,
        "coarse_energy": J,
        "meta": data,
    }
