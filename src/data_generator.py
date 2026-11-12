"""
合成数据生成器
生成RIS-AmBC盲同步与2-bit盲解调的训练数据
"""

import torch
import numpy as np
from typing import Tuple, Dict
from config import SystemConfig, CONSTELLATION_2BIT


class LFMSignalGenerator:
    """LFM (Linear Frequency Modulation) 参考信号生成器"""
    
    def __init__(self, sys_cfg: SystemConfig):
        self.sys_cfg = sys_cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def generate_lfm(self) -> torch.Tensor:
        """
        生成LFM参考信号
        
        LFM信号: x(t) = exp(j * π * μ * t^2)
        其中 μ = B / T (频率扫描率)
        
        Returns:
            x: shape (M,), 复数LFM信号
        """
        M = self.sys_cfg.M
        T = self.sys_cfg.T
        B = self.sys_cfg.B
        
        # 时间轴
        t = torch.arange(M, dtype=torch.float32, device=self.device) / self.sys_cfg.fs
        
        # 频率扫描率
        mu = B / T
        
        # LFM信号
        phase = np.pi * mu * t ** 2
        x = torch.exp(1j * phase)
        
        # 归一化
        x = x / torch.norm(x)
        
        return x
    
    def generate_lfm_batch(self, batch_size: int) -> torch.Tensor:
        """
        生成一批LFM信号 (所有样本相同)
        
        Returns:
            x_batch: shape (batch_size, M), 复数LFM信号
        """
        x = self.generate_lfm()
        x_batch = x.unsqueeze(0).repeat(batch_size, 1)
        return x_batch


class RISModulationGenerator:
    """RIS 2-bit调制信号生成器"""
    
    def __init__(self, sys_cfg: SystemConfig):
        self.sys_cfg = sys_cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.constellation = CONSTELLATION_2BIT.to(self.device)
    
    def generate_modulation(self, batch_size: int = 1) -> torch.Tensor:
        """
        随机生成2-bit RIS调制序列
        
        Returns:
            m: shape (batch_size, M), 复数调制信号 m ∈ {1, j, -1, -j}
        """
        M = self.sys_cfg.M
        
        # 随机选择4个星座点
        indices = torch.randint(0, 4, (batch_size, M), device=self.device)
        m = self.constellation[indices]
        
        return m
    
    def generate_modulation_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        生成一批调制信号及其索引
        
        Returns:
            m: shape (batch_size, M), 复数调制信号
            m_indices: shape (batch_size, M), 星座点索引 {0,1,2,3}
        """
        M = self.sys_cfg.M
        m_indices = torch.randint(0, 4, (batch_size, M), device=self.device)
        m = self.constellation[m_indices]
        return m, m_indices


class ChannelSimulator:
    """信道模拟器"""
    
    def __init__(self, sys_cfg: SystemConfig):
        self.sys_cfg = sys_cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def generate_cascade_channel(self, batch_size: int = 1) -> torch.Tensor:
        """
        生成级联信道衰落系数 k_s
        
        k_s = |k_s| * exp(j * φ)
        
        Returns:
            k_s: shape (batch_size,), 复数信道系数
        """
        magnitude = self.sys_cfg.k_s_magnitude
        phase = self.sys_cfg.k_s_phase
        
        # 可以添加随机相位变化
        phase_noise = torch.randn(batch_size, device=self.device) * 0.1
        phase_total = phase + phase_noise
        
        k_s = magnitude * torch.exp(1j * phase_total)
        return k_s
    
    def add_awgn(self, signal: torch.Tensor, snr_db: float) -> torch.Tensor:
        """
        添加高斯白噪声
        
        Args:
            signal: 输入信号
            snr_db: 信噪比 (dB)
        
        Returns:
            noisy_signal: 加噪后的信号
        """
        # 计算信号功率
        signal_power = torch.mean(torch.abs(signal) ** 2)
        
        # 计算噪声功率
        snr_linear = 10 ** (snr_db / 10)
        noise_power = signal_power / snr_linear
        
        # 生成高斯噪声
        noise = torch.sqrt(noise_power / 2) * (
            torch.randn_like(signal) + 1j * torch.randn_like(signal)
        )
        
        noisy_signal = signal + noise
        return noisy_signal


class SyntheticDataGenerator:
    """综合数据生成器"""
    
    def __init__(self, sys_cfg: SystemConfig):
        self.sys_cfg = sys_cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.lfm_gen = LFMSignalGenerator(sys_cfg)
        self.ris_gen = RISModulationGenerator(sys_cfg)
        self.channel_sim = ChannelSimulator(sys_cfg)
    
    def generate_sample(self, snr_db: float = None) -> Dict:
        """
        生成单个训练样本
        
        Returns:
            sample: {
                'y': 接收信号 (N,)
                'x': LFM参考信号 (M,)
                'm': RIS调制信号 (M,)
                'm_indices': 星座点索引 (M,)
                'k_s': 级联信道系数 (标量)
                'k_est': 真实截断位置 (标量)
                'snr_db': 信噪比
            }
        """
        if snr_db is None:
            snr_db = self.sys_cfg.SNR_dB
        
        N = self.sys_cfg.N
        M = self.sys_cfg.M
        
        # 1. 生成LFM参考信号
        x = self.lfm_gen.generate_lfm()  # (M,)
        
        # 2. 生成RIS调制信号
        m, m_indices = self.ris_gen.generate_modulation_batch(batch_size=1)
        m = m.squeeze(0)  # (M,)
        m_indices = m_indices.squeeze(0)  # (M,)
        
        # 3. 生成级联信道系数
        k_s = self.channel_sim.generate_cascade_channel(batch_size=1).squeeze(0)
        
        # 4. 生成截断位置 (随机)
        k_est = torch.randint(0, N - M + 1, (1,), device=self.device).item()
        
        # 5. 构造接收信号
        # y = W(k_s * X * m) + noise
        # 其中 W 是部分排列矩阵 (在位置k_est处截取)
        
        # 先生成完整信号
        modulated = k_s * x * m  # (M,)
        
        # 创建完整长度的信号 (在k_est处放置)
        y_clean = torch.zeros(N, dtype=torch.complex64, device=self.device)
        y_clean[k_est : k_est + M] = modulated
        
        # 6. 添加噪声
        y = self.channel_sim.add_awgn(y_clean, snr_db)
        
        return {
            'y': y,
            'x': x,
            'm': m,
            'm_indices': m_indices,
            'k_s': k_s,
            'k_est': torch.tensor(k_est, dtype=torch.long, device=self.device),
            'snr_db': snr_db
        }
    
    def generate_batch(self, batch_size: int, snr_db: float = None) -> Dict:
        """
        生成一批训练样本
        
        Returns:
            batch: {
                'y': (batch_size, N)
                'x': (batch_size, M)
                'm': (batch_size, M)
                'm_indices': (batch_size, M)
                'k_s': (batch_size,)
                'k_est': (batch_size,)
                'snr_db': (batch_size,)
            }
        """
        if snr_db is None:
            snr_db = self.sys_cfg.SNR_dB
        
        batch = {
            'y': [],
            'x': [],
            'm': [],
            'm_indices': [],
            'k_s': [],
            'k_est': [],
            'snr_db': []
        }
        
        for _ in range(batch_size):
            sample = self.generate_sample(snr_db)
            for key in batch.keys():
                batch[key].append(sample[key])
        
        # 转换为张量
        for key in batch.keys():
            if key == 'snr_db':
                batch[key] = torch.tensor(batch[key], dtype=torch.float32, device=self.device)
            else:
                batch[key] = torch.stack(batch[key])
        
        return batch
    
    def generate_dataset(self, num_samples: int, snr_db: float = None) -> Dict:
        """
        生成完整数据集
        
        Returns:
            dataset: {
                'y': (num_samples, N)
                'x': (num_samples, M)
                'm': (num_samples, M)
                'm_indices': (num_samples, M)
                'k_s': (num_samples,)
                'k_est': (num_samples,)
                'snr_db': (num_samples,)
            }
        """
        print(f"生成 {num_samples} 个训练样本...")
        
        dataset = {
            'y': [],
            'x': [],
            'm': [],
            'm_indices': [],
            'k_s': [],
            'k_est': [],
            'snr_db': []
        }
        
        for i in range(num_samples):
            if (i + 1) % 1000 == 0:
                print(f"  已生成 {i + 1}/{num_samples} 样本")
            
            sample = self.generate_sample(snr_db)
            for key in dataset.keys():
                dataset[key].append(sample[key])
        
        # 转换为张量
        for key in dataset.keys():
            if key == 'snr_db':
                dataset[key] = torch.tensor(dataset[key], dtype=torch.float32, device=self.device)
            else:
                dataset[key] = torch.stack(dataset[key])
        
        print(f"✓ 数据集生成完成")
        return dataset


if __name__ == "__main__":
    from config import SystemConfig
    
    sys_cfg = SystemConfig()
    gen = SyntheticDataGenerator(sys_cfg)
    
    # 生成单个样本
    print("生成单个样本...")
    sample = gen.generate_sample(snr_db=0.0)
    print(f"  y shape: {sample['y'].shape}")
    print(f"  x shape: {sample['x'].shape}")
    print(f"  m shape: {sample['m'].shape}")
    print(f"  k_est: {sample['k_est'].item()}")
    
    # 生成一批样本
    print("\n生成一批样本...")
    batch = gen.generate_batch(batch_size=4, snr_db=0.0)
    print(f"  y shape: {batch['y'].shape}")
    print(f"  x shape: {batch['x'].shape}")
    print(f"  m shape: {batch['m'].shape}")
    print(f"  k_est shape: {batch['k_est'].shape}")
    
    # 生成完整数据集
    print("\n生成完整数据集...")
    dataset = gen.generate_dataset(num_samples=100, snr_db=0.0)
    print(f"  y shape: {dataset['y'].shape}")
    print(f"  x shape: {dataset['x'].shape}")
    print(f"  m shape: {dataset['m'].shape}")
    print(f"  k_est shape: {dataset['k_est'].shape}")
