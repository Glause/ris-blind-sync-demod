"""solve_window_v3_net.py  -- Part 3: deep-unfolded EXPP-1D window locator

设计思路（对齐 EXPP Part-II 论文）：

  EXPP-1D 的每步 FISTA 迭代有两个可学习参数：
    - step_size（步长 eta，决定梯度下降幅度）
    - lam_scale  （正则化 lambda 的缩放，决定单纯形压缩强度）

  把每次 FISTA 迭代展开成一个网络层（EXPPLayer），
  网络输入：v（相关向量，只在门控区域非零），w_init（初始分布）
  网络输出：w_final（概率分布，argmax即窗估计位置）

  关键设计：
  1. 不改变数学结构，只学步长和正则化系数
  2. 全程保持单纯形投影，输出物理可解释
  3. 训练目标：让 argmax(w) 尽量等于真实窗位置 k_true

整体流程（推理）：
  STCI粗定位 → 门控相关向量v → UnfoldedEXPP网络 → w_prob
  → 候选遍历sweep(w概率峰值附近) → LS-EXPP-I → 综合打分 → 最优(k,m)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict, List


# ---------------------------------------------------------------------------
# 单纯形投影（torch版）
# ---------------------------------------------------------------------------

def _proj_simplex_torch(v: torch.Tensor) -> torch.Tensor:
    """Batch simplex projection [B, L] -> [B, L]."""
    B, L = v.shape
    u, _ = torch.sort(v, dim=1, descending=True)
    cssv = torch.cumsum(u, dim=1)
    idx  = torch.arange(1, L+1, device=v.device, dtype=v.dtype).unsqueeze(0)
    cond = u > (cssv - 1) / idx               # [B, L]
    rho  = (cond.float() * idx).max(dim=1).values.long() - 1   # [B]
    theta = (cssv[torch.arange(B), rho] - 1) / (rho.float() + 1)  # [B]
    return torch.clamp(v - theta.unsqueeze(1), min=0.0)


# ---------------------------------------------------------------------------
# 单层展开（对应 EXPP-1D 的一次 FISTA 迭代）
# ---------------------------------------------------------------------------

class EXPPWindowLayer(nn.Module):
    """
    One unrolled FISTA step for 1D-EXPP window localization.

    Given v (gate-masked correlation, real), w, z:
      grad  = -2 * v * (v @ z) - 2 * lam * z
      w_new = simplex_proj(z - eta * grad)

    Learnable: log_eta (step size), log_lam_scale (regularization scale)
    """

    def __init__(self, v_norm2_init: float = 1.0):
        super().__init__()
        # initialise to values that match FISTA: eta=1/(Lf+2*lam), lam=1e-4*v_n2
        self.log_eta       = nn.Parameter(torch.tensor(-3.0))   # exp(-3)~0.05
        self.log_lam_scale = nn.Parameter(torch.tensor(-9.0))   # small init

    def forward(
        self,
        v:  torch.Tensor,   # [B, L] real
        w:  torch.Tensor,   # [B, L] real (current w)
        z:  torch.Tensor,   # [B, L] real (momentum point)
        v_n2: torch.Tensor, # [B]   real
    ) -> Tuple[torch.Tensor, torch.Tensor]:  # (w_new, z_new)
        eta = torch.exp(self.log_eta)
        lam = torch.exp(self.log_lam_scale) * v_n2  # [B]

        # gradient: -2*v*(v^T z) - 2*lam*z   [B,L]
        vTz  = (v * z).sum(dim=1, keepdim=True)    # [B,1]
        grad = -2.0 * v * vTz - 2.0 * lam.unsqueeze(1) * z

        w_new = _proj_simplex_torch(z - eta * grad)
        return w_new


# ---------------------------------------------------------------------------
# 展开网络（堆叠 N_layers 个 EXPPWindowLayer）
# ---------------------------------------------------------------------------

class UnfoldedEXPPWindow(nn.Module):
    """
    Unrolled EXPP-1D window locator.

    Input:  v_real [B, L]  (real-valued gate-masked correlation)
    Output: w_prob [B, L]  (probability distribution over window positions)
    """

    def __init__(self, n_layers: int = 10):
        super().__init__()
        self.layers = nn.ModuleList(
            [EXPPWindowLayer() for _ in range(n_layers)])

    def forward(self, v: torch.Tensor, k_center: torch.Tensor) -> torch.Tensor:
        """
        v        : [B, L] real-valued correlation (already gate-masked)
        k_center : [B]   int64 initial center position
        Returns  : [B, L] probability distribution w
        """
        B, L = v.shape
        device = v.device

        v_n2 = (v * v).sum(dim=1)  # [B]

        # initialise w at k_center
        w = torch.zeros(B, L, device=device)
        w.scatter_(1, k_center.unsqueeze(1), 1.0)
        z = w.clone()

        for layer in self.layers:
            w_new = layer(v, w, z, v_n2)
            # FISTA momentum (fixed t schedule not learnable here — keep simple)
            # We use z = w_new (no momentum) to keep gradient flow stable
            z = w_new
            w = w_new

        return w   # [B, L]


# ---------------------------------------------------------------------------
# 训练损失：窗定位的 soft cross-entropy
# ---------------------------------------------------------------------------

def window_localization_loss(
    w_pred: torch.Tensor,   # [B, L] predicted probability distribution
    k_true: torch.Tensor,   # [B]    true window index (long)
    temperature: float = 5.0,
) -> torch.Tensor:
    """
    Soft cross-entropy loss.
    Encourages argmax(w_pred) == k_true.

    We use log-softmax on w_pred*temperature for numerical stability.
    """
    logits = w_pred * temperature
    return nn.functional.cross_entropy(logits, k_true)


# ---------------------------------------------------------------------------
# 完整推理（网络 + 候选遍历 + LS-EXPP-I）
# ---------------------------------------------------------------------------

def infer_with_network(
    model: UnfoldedEXPPWindow,
    y: np.ndarray,
    x: np.ndarray,
    device: torch.device,
    *,
    alpha_tv: float   = 4.0,
    gate_ratio: float = 0.5,
    search_half: int  = 6,
    ls_outer: int     = 3,
    ls_inner: int     = 40,
) -> Dict:
    """
    Full inference pipeline:
      STCI → build v → UnfoldedEXPP → w_prob → sweep → LS-EXPP-I → (k, m)
    """
    from solve_window_v3_core import (
        build_sliding_matrix, stci_coarse,
        m_sign_init, ls_expp_i, score_window,
        hard_quantize, best_phase_acc,
    )
    from solve_window_v3_solver import sweep_candidates

    M = len(x)
    Y = build_sliding_matrix(y, M)
    L = Y.shape[1]
    gate_half = max(1, int(M * gate_ratio))

    k_init = stci_coarse(Y, x)
    m_cur  = m_sign_init(Y[:, k_init], x)

    t      = x * m_cur
    v_full = Y.conj().T @ t                # [L] complex
    v_gate = v_full.copy()
    v_gate[np.abs(np.arange(L) - k_init) > gate_half] = 0
    v_real = np.abs(v_gate).astype(np.float32)   # network sees |v|

    v_t      = torch.from_numpy(v_real).unsqueeze(0).to(device)   # [1, L]
    k_init_t = torch.tensor([k_init], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        w_pred = model(v_t, k_init_t)  # [1, L]
    w_prob_np = w_pred[0].cpu().numpy().astype(np.float64)
    k_raw     = int(np.argmax(w_prob_np))

    k_best, m_best, sc = sweep_candidates(
        Y=Y, x=x, m_cur=m_cur,
        k_raw=k_raw,
        search_half=search_half,
        alpha_tv=alpha_tv,
        ls_outer=ls_outer,
        ls_inner=ls_inner,
    )

    m_hard = hard_quantize(m_best)
    return {
        "k_est":      k_best,
        "m_est_cont": m_best,
        "m_est_hard": m_hard,
        "w_prob":     w_prob_np,
        "score":      sc,
    }
