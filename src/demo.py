"""
快速开始脚本 - 演示如何使用PC-DRLU框架
"""

import torch
import numpy as np
from config import SystemConfig, NetworkConfig, set_seed
from data_generator import SyntheticDataGenerator
from network_part2 import PCDRLU


def demo_basic_inference():
    """演示基础推理"""
    print("\n" + "="*70)
    print("演示1: 基础推理")
    print("="*70)
    
    # 配置
    sys_cfg = SystemConfig()
    net_cfg = NetworkConfig()
    set_seed(42)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建模型
    print("\n创建PC-DRLU模型...")
    model = PCDRLU(sys_cfg, net_cfg).to(device)
    print(f"✓ 模型创建完成")
    print(f"  参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 生成测试数据
    print("\n生成测试数据...")
    gen = SyntheticDataGenerator(sys_cfg)
    sample = gen.generate_sample(snr_db=0.0)
    
    y = sample['y'].unsqueeze(0).to(device)
    X = sample['x'].unsqueeze(0).to(device)
    k_true = sample['k_est'].item()
    m_true = sample['m']
    
    print(f"✓ 测试数据生成完成")
    print(f"  接收信号长度: {y.shape[1]}")
    print(f"  参考信号长度: {X.shape[1]}")
    print(f"  真实截断位置: {k_true}")
    
    # 推理
    print("\n执行推理...")
    with torch.no_grad():
        output = model(y, X, epsilon=0.0)
    
    k_est = output['k_est'][0].item()
    m_est = output['m_est'][0]
    coherence = output['coherence'][0].item()
    snr_est = output['snr_est'][0].item()
    
    print(f"✓ 推理完成")
    print(f"  估计截断位置: {k_est}")
    print(f"  截断位置误差: {abs(k_est - k_true)}")
    print(f"  LFM相干性: {coherence:.4f}")
    print(f"  估计SNR: {10*np.log10(snr_est.item()):.2f} dB")
    
    # 调制信号准确率
    constellation = torch.tensor([1+0j, 0+1j, -1+0j, 0-1j], dtype=torch.complex64)
    m_true_idx = torch.argmin(torch.abs(m_true.unsqueeze(-1) - constellation.unsqueeze(0)), dim=-1)
    m_est_idx = torch.argmin(torch.abs(m_est.unsqueeze(-1) - constellation.unsqueeze(0)), dim=-1)
    m_accuracy = (m_true_idx == m_est_idx).float().mean().item()
    
    print(f"  调制信号准确率: {m_accuracy:.4f}")


def demo_batch_inference():
    """演示批量推理"""
    print("\n" + "="*70)
    print("演示2: 批量推理")
    print("="*70)
    
    sys_cfg = SystemConfig()
    net_cfg = NetworkConfig()
    set_seed(42)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建模型
    model = PCDRLU(sys_cfg, net_cfg).to(device)
    
    # 生成批量数据
    print("\n生成批量测试数据...")
    gen = SyntheticDataGenerator(sys_cfg)
    batch = gen.generate_batch(batch_size=8, snr_db=0.0)
    
    y = batch['y'].to(device)
    X = batch['x'].to(device)
    k_true = batch['k_est']
    
    print(f"✓ 批量数据生成完成")
    print(f"  批大小: {y.shape[0]}")
    print(f"  接收信号长度: {y.shape[1]}")
    
    # 推理
    print("\n执行批量推理...")
    with torch.no_grad():
        output = model(y, X, epsilon=0.0)
    
    k_est = output['k_est']
    coherence = output['coherence']
    
    # 计算准确率
    k_accuracy = (k_est == k_true).float().mean().item()
    
    print(f"✓ 批量推理完成")
    print(f"  截断位置准确率: {k_accuracy:.4f}")
    print(f"  平均相干性: {coherence.mean().item():.4f}")


def demo_snr_variation():
    """演示不同SNR下的性能"""
    print("\n" + "="*70)
    print("演示3: 不同SNR下的性能")
    print("="*70)
    
    sys_cfg = SystemConfig()
    net_cfg = NetworkConfig()
    set_seed(42)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建模型
    model = PCDRLU(sys_cfg, net_cfg).to(device)
    
    # 测试不同SNR
    snr_range = [-5, 0, 5, 10]
    
    print("\n测试不同SNR下的性能...")
    print(f"{'SNR (dB)':<12} {'相干性':<12} {'推理时间 (ms)':<15}")
    print("-" * 40)
    
    import time
    
    for snr_db in snr_range:
        gen = SyntheticDataGenerator(sys_cfg)
        batch = gen.generate_batch(batch_size=10, snr_db=snr_db)
        
        y = batch['y'].to(device)
        X = batch['x'].to(device)
        
        # 计时
        start_time = time.time()
        with torch.no_grad():
            output = model(y, X, epsilon=0.0)
        end_time = time.time()
        
        coherence = output['coherence'].mean().item()
        inference_time = (end_time - start_time) * 1000 / 10
        
        print(f"{snr_db:<12} {coherence:<12.4f} {inference_time:<15.2f}")


def demo_network_components():
    """演示各个网络组件"""
    print("\n" + "="*70)
    print("演示4: 网络组件详解")
    print("="*70)
    
    sys_cfg = SystemConfig()
    net_cfg = NetworkConfig()
    set_seed(42)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    from network_part1 import MacroLocalizationUnfolding, HardTruncationRLPolicy, PhysicalConstraintLayer
    from network_part2 import EigenvalueAdaptiveUnfolding
    
    # 生成测试数据
    gen = SyntheticDataGenerator(sys_cfg)
    batch = gen.generate_batch(batch_size=2, snr_db=0.0)
    
    y = batch['y'].to(device)
    X = batch['x'].to(device)
    m = batch['m'].to(device)
    k_true = batch['k_est'].to(device)
    
    print("\n组件1: 宏观定位展开网络")
    print("-" * 40)
    macro_loc = MacroLocalizationUnfolding(sys_cfg, net_cfg).to(device)
    W_soft = macro_loc(y, X, m)
    print(f"✓ 输出形状: {W_soft.shape}")
    print(f"  列单纯形约束满足: {torch.allclose(W_soft.sum(dim=0), torch.ones(sys_cfg.M, device=device))}")
    
    print("\n组件2: 硬截断RL策略")
    print("-" * 40)
    rl_policy = HardTruncationRLPolicy(sys_cfg, net_cfg).to(device)
    k_est = rl_policy(W_soft, y, epsilon=0.0)
    print(f"✓ 输出形状: {k_est.shape}")
    print(f"  估计截断位置: {k_est.tolist()}")
    print(f"  真实截断位置: {k_true.tolist()}")
    
    print("\n组件3: 物理约束层")
    print("-" * 40)
    phys_constraint = PhysicalConstraintLayer(sys_cfg).to(device)
    constraints = phys_constraint(y, W_soft, k_est, X)
    print(f"✓ 提取信号形状: {constraints['y_ext'].shape}")
    print(f"  相干性: {constraints['coherence'].tolist()}")
    print(f"  估计SNR: {constraints['snr_est'].tolist()}")
    
    print("\n组件4: 特征值自适应展开")
    print("-" * 40)
    evau = EigenvalueAdaptiveUnfolding(sys_cfg, net_cfg).to(device)
    m_est = evau(constraints['y_ext'], X, constraints['snr_est'])
    print(f"✓ 输出形状: {m_est.shape}")
    print(f"  调制信号范数: {torch.abs(m_est).mean().item():.4f}")


def main():
    """主函数"""
    print("\n" + "="*70)
    print("PC-DRLU 框架快速演示")
    print("="*70)
    
    # 演示1: 基础推理
    demo_basic_inference()
    
    # 演示2: 批量推理
    demo_batch_inference()
    
    # 演示3: SNR变化
    demo_snr_variation()
    
    # 演示4: 网络组件
    demo_network_components()
    
    print("\n" + "="*70)
    print("✓ 所有演示完成!")
    print("="*70)


if __name__ == "__main__":
    main()
