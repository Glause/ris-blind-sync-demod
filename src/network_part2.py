"""
PC-DRLU 核心网络模块 - 第二部分
包含: 特征值自适应展开、完整PC-DRLU网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict
from config import SystemConfig, NetworkConfig


# ============================================================================
# 模块D: 特征值自适应展开
# ============================================================================

class EigenvalueAdaptiveUnfolding(nn.Module):
    """展开Stage 3的LS-EXPP-I迭代"""
    
    def __init__(self, sys_cfg: SystemConfig, net_cfg: NetworkConfig):
        super().__init__()
        self.sys_cfg = sys_cfg
        self.net_cfg = net_cfg
        self.M = sys_cfg.M
        self.num_layers = net_cfg.evau_num_layers
        self.temperature = net_cfg.evau_temperature
        
        # 自适应步长网络
        self.step_size_net = nn.Sequential(
            nn.Linear(2 * self.M + 2, net_cfg.evau_hidden_dim),
            nn.ReLU(),
            nn.Linear(net_cfg.evau_hidden_dim, self.num_layers),
            nn.Softplus()
        )
        
        # 极化推力网络
        self.polarization_net = nn.Sequential(
            nn.Linear(2 * self.M + 2, net_cfg.evau_hidden_dim),
            nn.ReLU(),
            nn.Linear(net_cfg.evau_hidden_dim, self.num_layers),
            nn.Softplus()
        )
    
    def initialize_m(self, y_ext: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """初始化m"""
        XH_X = torch.sum(X.conj() * X, dim=-1, keepdim=True)
        XH_y = torch.sum(X.conj() * y_ext, dim=-1, keepdim=True)
        m = (XH_y / (XH_X + 1e-8)) * X
        return m
    
    def compute_gradient(self, m: torch.Tensor, y_ext: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """计算梯度"""
        residual = torch.sum(X * m, dim=-1, keepdim=True) - y_ext
        grad = 2 * X.conj() * residual
        return grad
    
    def compute_hessian_eigenvalue(self, y_ext: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """计算海森矩阵最大特征值"""
        L_max = 2 * torch.sum(torch.abs(X) ** 2, dim=-1) / self.M
        return L_max
    
    def project_to_rhombus(self, m: torch.Tensor) -> torch.Tensor:
        """投影到菱形凸包"""
        m_real = m.real
        m_imag = m.imag
        
        l1_norm = torch.abs(m_real) + torch.abs(m_imag)
        scale = torch.clamp(1.0 / (l1_norm + 1e-8), max=1.0)
        
        m_real_proj = m_real * scale
        m_imag_proj = m_imag * scale
        
        m_proj = torch.complex(m_real_proj, m_imag_proj)
        return m_proj
    
    def discretize_with_ste(self, m: torch.Tensor) -> torch.Tensor:
        """使用Gumbel-Softmax + STE离散化"""
        batch_size = m.shape[0]
        device = m.device
        
        m_real = m.real
        m_imag = m.imag
        
        constellation = torch.tensor([
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0]
        ], dtype=torch.float32, device=device)
        
        m_coords = torch.stack([m_real, m_imag], dim=-1)
        distances = torch.cdist(m_coords, constellation)
        logits = -distances / self.temperature
        
        probs = F.gumbel_softmax(logits, tau=self.temperature, hard=False, dim=-1)
        
        m_hard = torch.zeros_like(probs)
        m_hard.scatter_(-1, probs.argmax(dim=-1, keepdim=True), 1.0)
        m_soft = probs + (m_hard - probs).detach()
        
        m_discrete = torch.zeros_like(m)
        constellation_complex = torch.tensor([1+0j, 0+1j, -1+0j, 0-1j], dtype=torch.complex64, device=device)
        for i in range(4):
            m_discrete += m_soft[..., i] * constellation_complex[i]
        
        return m_discrete
    
    def forward(self, y_ext: torch.Tensor, X: torch.Tensor, snr_est: torch.Tensor) -> torch.Tensor:
        """展开迭代"""
        batch_size = y_ext.shape[0]
        device = y_ext.device
        
        m = self.initialize_m(y_ext, X)
        
        snr_db = 10 * torch.log10(snr_est + 1e-8)
        net_input = torch.cat([
            y_ext.real, y_ext.imag,
            snr_db.unsqueeze(-1),
            torch.zeros(batch_size, 1, device=device)
        ], dim=-1)
        
        step_sizes = self.step_size_net(net_input)
        polarizations = self.polarization_net(net_input)
        
        for t in range(self.num_layers):
            grad = self.compute_gradient(m, y_ext, X)
            L_max = self.compute_hessian_eigenvalue(y_ext, X)
            
            alpha_t = step_sizes[:, t] / (L_max + 1e-8)
            lambda_t = polarizations[:, t]
            
            m = m - alpha_t.unsqueeze(-1) * grad - lambda_t.unsqueeze(-1) * m
            m = self.project_to_rhombus(m)
        
        m_discrete = self.discretize_with_ste(m)
        return m_discrete


# ============================================================================
# 完整PC-DRLU网络
# ============================================================================

class PCDRLU(nn.Module):
    """Physics-Constrained Deep RL Unfolding Network"""
    
    def __init__(self, sys_cfg: SystemConfig, net_cfg: NetworkConfig):
        super().__init__()
        self.sys_cfg = sys_cfg
        self.net_cfg = net_cfg
        
        from network_part1 import MacroLocalizationUnfolding, HardTruncationRLPolicy, PhysicalConstraintLayer
        
        self.macro_localization = MacroLocalizationUnfolding(sys_cfg, net_cfg)
        self.rl_policy = HardTruncationRLPolicy(sys_cfg, net_cfg)
        self.physical_constraint = PhysicalConstraintLayer(sys_cfg)
        self.evau = EigenvalueAdaptiveUnfolding(sys_cfg, net_cfg)
    
    def forward(self, y: torch.Tensor, X: torch.Tensor, m_init: torch.Tensor = None,
                epsilon: float = 0.0) -> Dict:
        """前向传播"""
        if m_init is None:
            m_init = torch.ones_like(X) / torch.sqrt(torch.tensor(self.sys_cfg.M, dtype=torch.float32))
        
        W_soft = self.macro_localization(y, X, m_init)
        k_est = self.rl_policy(W_soft, y, epsilon=epsilon)
        
        constraints = self.physical_constraint(y, W_soft, k_est, X)
        y_ext = constraints['y_ext']
        coherence = constraints['coherence']
        snr_est = constraints['snr_est']
        
        m_est = self.evau(y_ext, X, snr_est)
        
        return {
            'k_est': k_est,
            'm_est': m_est,
            'W_soft': W_soft,
            'coherence': coherence,
            'snr_est': snr_est,
            'y_ext': y_ext
        }
