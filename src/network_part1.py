"""
PC-DRLU 核心网络模块 - 第一部分
包含: 宏观定位展开、硬截断RL策略、物理约束层
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional
from config import SystemConfig, NetworkConfig


# ============================================================================
# 模块A: 宏观定位展开网络
# ============================================================================

class MacroLocalizationUnfolding(nn.Module):
    """
    展开FISTA求解Stage 1的列单纯形松弛问题
    """
    
    def __init__(self, sys_cfg: SystemConfig, net_cfg: NetworkConfig):
        super().__init__()
        self.sys_cfg = sys_cfg
        self.net_cfg = net_cfg
        self.N = sys_cfg.N
        self.M = sys_cfg.M
        self.num_layers = net_cfg.macro_num_layers
        
        # 可学习参数
        self.step_size = nn.Parameter(torch.ones(self.num_layers) * 0.1)
        self.penalty_weight = nn.Parameter(torch.ones(self.num_layers) * 0.01)
        self.momentum_coeff = nn.Parameter(torch.ones(self.num_layers) * 0.9)
    
    def project_to_column_simplex(self, W: torch.Tensor) -> torch.Tensor:
        """投影到列单纯形"""
        W = torch.clamp(W, min=0)
        col_sum = W.sum(dim=-2, keepdim=True) + 1e-8
        W_proj = W / col_sum
        return W_proj
    
    def compute_tv_penalty(self, W: torch.Tensor) -> torch.Tensor:
        """计算总变差惩罚"""
        w_sum = W.sum(dim=-1)
        diff = w_sum[..., 1:] - w_sum[..., :-1]
        penalty = torch.sum(diff ** 2)
        return penalty
    
    def forward(self, y: torch.Tensor, X: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """展开FISTA迭代"""
        batch_size = y.shape[0]
        device = y.device
        
        W = torch.ones(batch_size, self.N, self.M, device=device) / self.N
        W_prev = W.clone()
        
        for t in range(self.num_layers):
            Xm = X.unsqueeze(1) * m.unsqueeze(1)
            residual = y.unsqueeze(-1) - torch.sum(W * Xm, dim=-1, keepdim=True)
            grad = -2 * torch.real(Xm.conj() * residual)
            
            W_new = W - self.step_size[t] * grad
            W_new = self.project_to_column_simplex(W_new)
            
            momentum = self.momentum_coeff[t]
            W = W_new + momentum * (W_new - W_prev)
            W_prev = W_new.clone()
        
        return W


# ============================================================================
# 模块B: 硬截断RL策略
# ============================================================================

class HardTruncationRLPolicy(nn.Module):
    """用RL学习最优截断位置"""
    
    def __init__(self, sys_cfg: SystemConfig, net_cfg: NetworkConfig):
        super().__init__()
        self.sys_cfg = sys_cfg
        self.net_cfg = net_cfg
        self.N = sys_cfg.N
        self.M = sys_cfg.M
        self.num_actions = net_cfg.rl_num_actions
        
        # 状态编码器
        self.state_encoder = nn.Sequential(
            nn.Linear(3 * self.N + self.M, net_cfg.rl_hidden_dim),
            nn.ReLU(),
            nn.Linear(net_cfg.rl_hidden_dim, net_cfg.rl_hidden_dim),
            nn.ReLU()
        )
        
        # Q网络
        self.q_network = nn.Sequential(
            nn.Linear(net_cfg.rl_hidden_dim, net_cfg.rl_hidden_dim),
            nn.ReLU(),
            nn.Linear(net_cfg.rl_hidden_dim, self.num_actions)
        )
        
        # 目标Q网络
        self.target_q_network = nn.Sequential(
            nn.Linear(net_cfg.rl_hidden_dim, net_cfg.rl_hidden_dim),
            nn.ReLU(),
            nn.Linear(net_cfg.rl_hidden_dim, self.num_actions)
        )
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        self.target_q_network.eval()
    
    def encode_state(self, W_soft: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """编码状态为特征向量"""
        batch_size = y.shape[0]
        device = y.device
        
        w_row_sum = W_soft.sum(dim=-1)
        y_real = y.real
        y_imag = y.imag
        
        autocorr = torch.abs(torch.fft.fft(y, dim=-1)) ** 2
        autocorr_peak = torch.max(autocorr, dim=-1)[0]
        
        state_feature = torch.cat([
            y_real,
            y_imag,
            w_row_sum,
            autocorr_peak.unsqueeze(-1).expand(-1, self.M)
        ], dim=-1)
        
        state_encoded = self.state_encoder(state_feature)
        return state_encoded
    
    def select_action(self, state_feature: torch.Tensor, epsilon: float = 0.0) -> torch.Tensor:
        """选择动作 (ε-greedy)"""
        batch_size = state_feature.shape[0]
        device = state_feature.device
        
        q_values = self.q_network(state_feature)
        
        if np.random.random() < epsilon:
            actions = torch.randint(0, self.num_actions, (batch_size,), device=device)
        else:
            actions = torch.argmax(q_values, dim=-1)
        
        return actions
    
    def compute_q_values(self, state_feature: torch.Tensor) -> torch.Tensor:
        """计算Q值"""
        return self.q_network(state_feature)
    
    def compute_target_q_values(self, state_feature: torch.Tensor) -> torch.Tensor:
        """计算目标Q值"""
        with torch.no_grad():
            return self.target_q_network(state_feature)
    
    def update_target_network(self):
        """更新目标网络"""
        self.target_q_network.load_state_dict(self.q_network.state_dict())
    
    def forward(self, W_soft: torch.Tensor, y: torch.Tensor, epsilon: float = 0.0) -> torch.Tensor:
        """前向传播: 选择截断位置"""
        state_feature = self.encode_state(W_soft, y)
        actions = self.select_action(state_feature, epsilon)
        return actions


# ============================================================================
# 模块C: 物理约束层
# ============================================================================

class PhysicalConstraintLayer(nn.Module):
    """显式编码物理约束"""
    
    def __init__(self, sys_cfg: SystemConfig):
        super().__init__()
        self.sys_cfg = sys_cfg
        self.N = sys_cfg.N
        self.M = sys_cfg.M
    
    def extract_signal(self, y: torch.Tensor, k_est: torch.Tensor) -> torch.Tensor:
        """硬截断: 提取信号"""
        batch_size = y.shape[0]
        device = y.device
        
        y_ext = torch.zeros(batch_size, self.M, dtype=y.dtype, device=device)
        
        for i in range(batch_size):
            k = k_est[i].item()
            y_ext[i] = y[i, k : k + self.M]
        
        return y_ext
    
    def compute_coherence(self, y_ext: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """计算LFM相干性"""
        matched_filter = torch.sum(X.conj() * y_ext, dim=-1)
        
        numerator = torch.abs(matched_filter) ** 2
        denominator = torch.sum(torch.abs(X) ** 2, dim=-1) * torch.sum(torch.abs(y_ext) ** 2, dim=-1)
        coherence = numerator / (denominator + 1e-8)
        
        return coherence
    
    def estimate_snr(self, y: torch.Tensor, W_soft: torch.Tensor) -> torch.Tensor:
        """估计SNR"""
        w_row_sum = W_soft.sum(dim=-1)
        signal_power = torch.max(w_row_sum, dim=-1)[0] ** 2
        noise_power = torch.mean(w_row_sum ** 2, dim=-1)
        snr_est = signal_power / (noise_power + 1e-8)
        
        return snr_est
    
    def forward(self, y: torch.Tensor, W_soft: torch.Tensor, k_est: torch.Tensor, 
                X: torch.Tensor) -> Dict:
        """应用物理约束"""
        y_ext = self.extract_signal(y, k_est)
        coherence = self.compute_coherence(y_ext, X)
        snr_est = self.estimate_snr(y, W_soft)
        
        return {
            'y_ext': y_ext,
            'coherence': coherence,
            'snr_est': snr_est
        }
