"""
Loss函数和训练工具
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
from config import NetworkConfig, CONSTELLATION_2BIT


class PCDRLULoss(nn.Module):
    """PC-DRLU多任务Loss函数"""
    
    def __init__(self, net_cfg: NetworkConfig):
        super().__init__()
        self.net_cfg = net_cfg
        self.constellation = CONSTELLATION_2BIT
    
    def compute_reconstruction_loss(self, y_ext: torch.Tensor, X: torch.Tensor, 
                                    m_est: torch.Tensor, k_s: torch.Tensor) -> torch.Tensor:
        """重构误差Loss"""
        # y_ext ≈ k_s * X * m_est
        reconstructed = k_s.unsqueeze(-1) * X * m_est
        recon_error = torch.mean(torch.abs(y_ext - reconstructed) ** 2)
        return recon_error
    
    def compute_coherence_loss(self, coherence: torch.Tensor) -> torch.Tensor:
        """相干性约束Loss (最大化相干性)"""
        # 最小化 -coherence
        coherence_loss = -torch.mean(coherence)
        return coherence_loss
    
    def compute_phase_consistency_loss(self, m_est: torch.Tensor) -> torch.Tensor:
        """相位一致性Loss"""
        # 计算m_est的相位
        phases = torch.angle(m_est)  # (batch, M)
        
        # 期望的相位 (4象限)
        expected_phases = torch.tensor([0.0, np.pi/2, np.pi, 3*np.pi/2], dtype=torch.float32)
        
        # 找最近的期望相位
        batch_size, M = m_est.shape
        device = m_est.device
        
        phase_loss = 0.0
        for i in range(batch_size):
            for j in range(M):
                phase = phases[i, j]
                # 找最近的期望相位
                min_dist = min([torch.abs(phase - ep) for ep in expected_phases])
                phase_loss += min_dist
        
        phase_loss = phase_loss / (batch_size * M)
        return phase_loss
    
    def compute_regularization_loss(self, m_est: torch.Tensor, W_soft: torch.Tensor) -> torch.Tensor:
        """正则化Loss"""
        m_reg = torch.mean(torch.abs(m_est) ** 2)
        W_reg = torch.mean(W_soft ** 2)
        return m_reg + W_reg
    
    def compute_supervised_loss(self, m_est: torch.Tensor, m_true: torch.Tensor,
                               k_est: torch.Tensor, k_true: torch.Tensor) -> torch.Tensor:
        """监督学习Loss"""
        m_loss = torch.mean(torch.abs(m_est - m_true) ** 2)
        k_loss = torch.mean((k_est.float() - k_true.float()) ** 2)
        return m_loss + k_loss
    
    def forward(self, output: Dict, batch: Dict, use_supervised: bool = False) -> Tuple[torch.Tensor, Dict]:
        """
        计算总Loss
        
        Args:
            output: 网络输出
            batch: 输入批次
            use_supervised: 是否使用监督学习
        
        Returns:
            loss: 总Loss
            loss_dict: 各项Loss的字典
        """
        y_ext = output['y_ext']
        m_est = output['m_est']
        coherence = output['coherence']
        W_soft = output['W_soft']
        
        X = batch['x']
        k_s = batch['k_s']
        
        # 计算各项Loss
        loss_recon = self.compute_reconstruction_loss(y_ext, X, m_est, k_s)
        loss_coherence = self.compute_coherence_loss(coherence)
        loss_phase = self.compute_phase_consistency_loss(m_est)
        loss_reg = self.compute_regularization_loss(m_est, W_soft)
        
        # 综合Loss
        loss = (self.net_cfg.loss_weight_recon * loss_recon +
                self.net_cfg.loss_weight_coherence * loss_coherence +
                self.net_cfg.loss_weight_phase * loss_phase +
                self.net_cfg.loss_weight_reg * loss_reg)
        
        # 监督学习Loss
        if use_supervised and 'm_indices' in batch and 'k_est' in batch:
            m_true = self.constellation[batch['m_indices']]
            k_true = batch['k_est']
            loss_supervised = self.compute_supervised_loss(m_est, m_true, output['k_est'], k_true)
            loss += self.net_cfg.loss_weight_supervised * loss_supervised
        
        loss_dict = {
            'total': loss.item(),
            'recon': loss_recon.item(),
            'coherence': loss_coherence.item(),
            'phase': loss_phase.item(),
            'reg': loss_reg.item()
        }
        
        return loss, loss_dict


class RLRewardFunction:
    """RL奖励函数"""
    
    def __init__(self, sys_cfg):
        self.sys_cfg = sys_cfg
    
    def compute_reward(self, y: torch.Tensor, k_est: torch.Tensor, X: torch.Tensor,
                      m_est: torch.Tensor, k_s: torch.Tensor) -> torch.Tensor:
        """
        计算RL奖励
        
        奖励 = -重构误差 + β·相干性 + γ·相位一致性
        """
        batch_size = y.shape[0]
        device = y.device
        
        # 提取信号
        y_ext = torch.zeros(batch_size, self.sys_cfg.M, dtype=y.dtype, device=device)
        for i in range(batch_size):
            k = k_est[i].item()
            y_ext[i] = y[i, k : k + self.sys_cfg.M]
        
        # 目标1: 重构误差
        reconstructed = k_s.unsqueeze(-1) * X * m_est
        recon_error = torch.mean(torch.abs(y_ext - reconstructed) ** 2, dim=-1)
        r_recon = -recon_error
        
        # 目标2: LFM相干性
        matched_filter = torch.sum(X.conj() * y_ext, dim=-1)
        numerator = torch.abs(matched_filter) ** 2
        denominator = torch.sum(torch.abs(X) ** 2, dim=-1) * torch.sum(torch.abs(y_ext) ** 2, dim=-1)
        coherence = numerator / (denominator + 1e-8)
        r_coherence = coherence
        
        # 目标3: 相位一致性
        phases = torch.angle(m_est)
        expected_phases = torch.tensor([0.0, np.pi/2, np.pi, 3*np.pi/2], dtype=torch.float32, device=device)
        
        phase_consistency = torch.zeros(batch_size, device=device)
        for i in range(batch_size):
            for j in range(self.sys_cfg.M):
                phase = phases[i, j]
                min_dist = min([torch.abs(phase - ep) for ep in expected_phases])
                phase_consistency[i] += min_dist
        phase_consistency = phase_consistency / self.sys_cfg.M
        r_phase = 1.0 - torch.clamp(phase_consistency / np.pi, 0, 1)
        
        # 综合奖励
        reward = r_recon + 0.5 * r_coherence + 0.3 * r_phase
        
        return reward


class ReplayBuffer:
    """经验回放缓冲区"""
    
    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.buffer = []
        self.position = 0
    
    def push(self, state, action, reward, next_state, done):
        """添加经验"""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int):
        """采样一批经验"""
        import random
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            torch.stack(states).to(self.device),
            torch.tensor(actions, dtype=torch.long, device=self.device),
            torch.tensor(rewards, dtype=torch.float32, device=self.device),
            torch.stack(next_states).to(self.device),
            torch.tensor(dones, dtype=torch.float32, device=self.device)
        )
    
    def __len__(self):
        return len(self.buffer)


class Trainer:
    """训练器"""
    
    def __init__(self, model, optimizer, loss_fn, device):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
    
    def train_step(self, batch: Dict) -> Dict:
        """单个训练步骤"""
        self.optimizer.zero_grad()
        
        # 前向传播
        y = batch['y'].to(self.device)
        X = batch['x'].to(self.device)
        
        output = self.model(y, X, epsilon=0.1)
        
        # 计算Loss
        loss, loss_dict = self.loss_fn(output, batch, use_supervised=True)
        
        # 反向传播
        loss.backward()
        self.optimizer.step()
        
        return loss_dict
    
    def eval_step(self, batch: Dict) -> Dict:
        """评估步骤"""
        with torch.no_grad():
            y = batch['y'].to(self.device)
            X = batch['x'].to(self.device)
            
            output = self.model(y, X, epsilon=0.0)
            
            loss, loss_dict = self.loss_fn(output, batch, use_supervised=True)
        
        return loss_dict


import numpy as np
