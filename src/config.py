"""
RIS-AmBC 盲同步与2-bit盲解调 AI求解框架
Physics-Constrained Deep RL Unfolding Network (PC-DRLU)

核心配置文件
"""

import torch
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple

# ============================================================================
# 系统参数
# ============================================================================

@dataclass
class SystemConfig:
    """系统物理参数"""
    N: int = 256  # 接收信号长度
    M: int = 64   # LFM参考信号长度
    SNR_dB: float = 0.0  # 信噪比 (dB)
    fc: float = 2.4e9  # 载波频率 (Hz)
    fs: float = 1e9   # 采样率 (Hz)
    B: float = 100e6  # LFM带宽 (Hz)
    T: float = 64e-9  # LFM脉冲宽度 (s)
    
    # RIS参数
    num_ris_elements: int = 64
    ris_phase_bits: int = 2  # 2-bit相位量化
    
    # 信道参数
    k_s_magnitude: float = 1.0  # 级联信道衰落幅度
    k_s_phase: float = 0.0      # 级联信道相位
    
    @property
    def SNR_linear(self) -> float:
        """线性SNR"""
        return 10 ** (self.SNR_dB / 10)
    
    @property
    def noise_power(self) -> float:
        """噪声功率"""
        return 1.0 / self.SNR_linear


@dataclass
class NetworkConfig:
    """网络架构参数"""
    # 宏观定位展开网络
    macro_num_layers: int = 5
    macro_hidden_dim: int = 128
    
    # 硬截断RL策略
    rl_hidden_dim: int = 256
    rl_num_actions: int = None  # 动态设置为 N - M + 1
    rl_learning_rate: float = 1e-4
    rl_gamma: float = 0.99  # 折扣因子
    rl_epsilon_start: float = 1.0
    rl_epsilon_end: float = 0.01
    rl_epsilon_decay: float = 0.995
    
    # 特征值自适应展开
    evau_num_layers: int = 8
    evau_hidden_dim: int = 128
    evau_temperature: float = 1.0  # Gumbel-Softmax温度
    
    # 训练参数
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    
    # Loss权重
    loss_weight_recon: float = 1.0
    loss_weight_coherence: float = 0.5
    loss_weight_phase: float = 0.3
    loss_weight_reg: float = 0.1
    loss_weight_supervised: float = 1.0
    
    # 数据增强
    num_train_samples: int = 10000
    num_val_samples: int = 1000
    num_test_samples: int = 1000


@dataclass
class TrainingConfig:
    """训练策略参数"""
    # 两阶段训练
    stage1_epochs: int = 50  # 预训练 (有标签)
    stage2_epochs: int = 50  # 微调 (无标签 + 自监督)
    
    # RL训练
    rl_update_frequency: int = 100
    rl_replay_buffer_size: int = 10000
    rl_target_update_frequency: int = 1000
    
    # 学习率调度
    lr_scheduler: str = "cosine"  # "cosine" or "exponential"
    lr_warmup_epochs: int = 5
    
    # 早停
    early_stopping_patience: int = 10
    early_stopping_metric: str = "val_loss"
    
    # 日志
    log_frequency: int = 100
    checkpoint_frequency: int = 500
    tensorboard_dir: str = "./logs"
    checkpoint_dir: str = "./checkpoints"


# ============================================================================
# 常量定义
# ============================================================================

# 2-bit RIS星座点 (QPSK)
CONSTELLATION_2BIT = torch.tensor([
    1.0 + 0.0j,
    0.0 + 1.0j,
    -1.0 + 0.0j,
    0.0 - 1.0j
], dtype=torch.complex64)

# 星座点对应的相位
CONSTELLATION_PHASES = torch.tensor([
    0.0,           # 1
    np.pi / 2,     # j
    np.pi,         # -1
    3 * np.pi / 2  # -j
], dtype=torch.float32)

# 菱形凸包的顶点 (用于m的投影)
RHOMBUS_VERTICES = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [-1.0, 0.0],
    [0.0, -1.0]
], dtype=torch.float32)


# ============================================================================
# 工具函数
# ============================================================================

def get_device() -> torch.device:
    """获取计算设备"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42):
    """设置随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def db_to_linear(db: float) -> float:
    """dB转线性"""
    return 10 ** (db / 10)


def linear_to_db(linear: float) -> float:
    """线性转dB"""
    return 10 * np.log10(linear)


def complex_to_real(x: torch.Tensor) -> torch.Tensor:
    """复数转实数 [real, imag]"""
    return torch.stack([x.real, x.imag], dim=-1)


def real_to_complex(x: torch.Tensor) -> torch.Tensor:
    """实数转复数"""
    return torch.complex(x[..., 0], x[..., 1])


# ============================================================================
# 验证配置
# ============================================================================

def validate_config(sys_cfg: SystemConfig, net_cfg: NetworkConfig):
    """验证配置的合理性"""
    assert sys_cfg.N > sys_cfg.M, "接收信号长度必须大于参考信号长度"
    assert sys_cfg.M > 0, "参考信号长度必须为正"
    assert sys_cfg.SNR_dB >= -20, "SNR过低"
    assert net_cfg.batch_size > 0, "批大小必须为正"
    
    # 动态设置RL动作空间
    net_cfg.rl_num_actions = sys_cfg.N - sys_cfg.M + 1
    
    print(f"[OK] 配置验证通过")
    print(f"  系统: N={sys_cfg.N}, M={sys_cfg.M}, SNR={sys_cfg.SNR_dB}dB")
    print(f"  网络: macro_layers={net_cfg.macro_num_layers}, "
          f"evau_layers={net_cfg.evau_num_layers}, "
          f"rl_actions={net_cfg.rl_num_actions}")


if __name__ == "__main__":
    sys_cfg = SystemConfig()
    net_cfg = NetworkConfig()
    train_cfg = TrainingConfig()
    
    validate_config(sys_cfg, net_cfg)
    
    print(f"\n系统配置:")
    print(sys_cfg)
    print(f"\n网络配置:")
    print(net_cfg)
    print(f"\n训练配置:")
    print(train_cfg)
