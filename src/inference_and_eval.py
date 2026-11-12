"""
推理和性能评估脚本
"""

import torch
import numpy as np
from typing import Dict, Tuple
import matplotlib.pyplot as plt
from config import SystemConfig, NetworkConfig
from data_generator import SyntheticDataGenerator
from network_part2 import PCDRLU


class Inference:
    """推理引擎"""
    
    def __init__(self, model_path: str, sys_cfg: SystemConfig, net_cfg: NetworkConfig, device: torch.device):
        self.sys_cfg = sys_cfg
        self.net_cfg = net_cfg
        self.device = device
        
        # 加载模型
        self.model = PCDRLU(sys_cfg, net_cfg).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()
        
        print(f"✓ 模型已加载: {model_path}")
    
    def infer(self, y: torch.Tensor, X: torch.Tensor) -> Dict:
        """
        推理
        
        Args:
            y: shape (batch_size, N) 或 (N,)
            X: shape (batch_size, M) 或 (M,)
        
        Returns:
            results: {
                'k_est': 估计的截断位置
                'm_est': 估计的调制信号
                'coherence': 相干性指标
                'snr_est': 估计的SNR
            }
        """
        # 处理单个样本
        if y.dim() == 1:
            y = y.unsqueeze(0)
        if X.dim() == 1:
            X = X.unsqueeze(0)
        
        y = y.to(self.device)
        X = X.to(self.device)
        
        with torch.no_grad():
            output = self.model(y, X, epsilon=0.0)
        
        return {
            'k_est': output['k_est'].cpu(),
            'm_est': output['m_est'].cpu(),
            'coherence': output['coherence'].cpu(),
            'snr_est': output['snr_est'].cpu()
        }


class PerformanceEvaluator:
    """性能评估器"""
    
    def __init__(self, sys_cfg: SystemConfig, net_cfg: NetworkConfig, device: torch.device):
        self.sys_cfg = sys_cfg
        self.net_cfg = net_cfg
        self.device = device
        self.data_gen = SyntheticDataGenerator(sys_cfg)
    
    def evaluate_snr_robustness(self, model_path: str, snr_range: list) -> Dict:
        """
        评估不同SNR下的性能
        
        Args:
            model_path: 模型路径
            snr_range: SNR范围 (dB)
        
        Returns:
            results: {
                'snr_db': SNR列表
                'k_accuracy': 截断位置准确率列表
                'm_accuracy': 调制信号准确率列表
            }
        """
        inference = Inference(model_path, self.sys_cfg, self.net_cfg, self.device)
        
        results = {
            'snr_db': [],
            'k_accuracy': [],
            'm_accuracy': []
        }
        
        for snr_db in snr_range:
            print(f"\n评估 SNR = {snr_db} dB...")
            
            # 生成测试数据
            num_test = 100
            dataset = self.data_gen.generate_dataset(num_test, snr_db=snr_db)
            
            k_correct = 0
            m_correct = 0
            total_m = 0
            
            for i in range(num_test):
                y = dataset['y'][i:i+1]
                X = dataset['x'][i:i+1]
                m_true = dataset['m'][i]
                k_true = dataset['k_est'][i]
                
                # 推理
                output = inference.infer(y, X)
                k_est = output['k_est'].item()
                m_est = output['m_est'][0]
                
                # 计算准确率
                if k_est == k_true.item():
                    k_correct += 1
                
                # 调制信号准确率
                m_true_indices = torch.argmin(
                    torch.abs(m_true.unsqueeze(-1) - torch.tensor([1+0j, 0+1j, -1+0j, 0-1j], dtype=torch.complex64).unsqueeze(0)),
                    dim=-1
                )
                m_est_indices = torch.argmin(
                    torch.abs(m_est.unsqueeze(-1) - torch.tensor([1+0j, 0+1j, -1+0j, 0-1j], dtype=torch.complex64).unsqueeze(0)),
                    dim=-1
                )
                m_correct += (m_true_indices == m_est_indices).sum().item()
                total_m += self.sys_cfg.M
            
            k_accuracy = k_correct / num_test
            m_accuracy = m_correct / total_m
            
            results['snr_db'].append(snr_db)
            results['k_accuracy'].append(k_accuracy)
            results['m_accuracy'].append(m_accuracy)
            
            print(f"  截断位置准确率: {k_accuracy:.4f}")
            print(f"  调制信号准确率: {m_accuracy:.4f}")
        
        return results
    
    def evaluate_convergence_speed(self, model_path: str, num_samples: int = 100) -> Dict:
        """
        评估收敛速度
        
        Args:
            model_path: 模型路径
            num_samples: 测试样本数
        
        Returns:
            results: {
                'inference_time': 平均推理时间 (ms)
                'throughput': 吞吐量 (samples/s)
            }
        """
        import time
        
        inference = Inference(model_path, self.sys_cfg, self.net_cfg, self.device)
        
        # 生成测试数据
        dataset = self.data_gen.generate_dataset(num_samples, snr_db=self.sys_cfg.SNR_dB)
        
        # 预热
        y = dataset['y'][:10]
        X = dataset['x'][:10]
        inference.infer(y, X)
        
        # 计时
        start_time = time.time()
        for i in range(num_samples):
            y = dataset['y'][i:i+1]
            X = dataset['x'][i:i+1]
            inference.infer(y, X)
        end_time = time.time()
        
        total_time = end_time - start_time
        avg_time = total_time / num_samples * 1000  # ms
        throughput = num_samples / total_time
        
        return {
            'inference_time_ms': avg_time,
            'throughput_samples_per_sec': throughput
        }
    
    def evaluate_coherence_preservation(self, model_path: str, num_samples: int = 100) -> Dict:
        """
        评估LFM相干性保护
        
        Returns:
            results: {
                'avg_coherence': 平均相干性
                'min_coherence': 最小相干性
                'max_coherence': 最大相干性
            }
        """
        inference = Inference(model_path, self.sys_cfg, self.net_cfg, self.device)
        
        dataset = self.data_gen.generate_dataset(num_samples, snr_db=self.sys_cfg.SNR_dB)
        
        coherences = []
        
        for i in range(num_samples):
            y = dataset['y'][i:i+1]
            X = dataset['x'][i:i+1]
            
            output = inference.infer(y, X)
            coherence = output['coherence'].item()
            coherences.append(coherence)
        
        coherences = np.array(coherences)
        
        return {
            'avg_coherence': np.mean(coherences),
            'min_coherence': np.min(coherences),
            'max_coherence': np.max(coherences),
            'std_coherence': np.std(coherences)
        }


def plot_snr_robustness(results: Dict, save_path: str = None):
    """绘制SNR鲁棒性曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    snr_db = results['snr_db']
    k_accuracy = results['k_accuracy']
    m_accuracy = results['m_accuracy']
    
    ax1.plot(snr_db, k_accuracy, 'o-', linewidth=2, markersize=8, label='截断位置准确率')
    ax1.set_xlabel('SNR (dB)', fontsize=12)
    ax1.set_ylabel('准确率', fontsize=12)
    ax1.set_title('截断位置准确率 vs SNR', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.plot(snr_db, m_accuracy, 's-', linewidth=2, markersize=8, label='调制信号准确率', color='orange')
    ax2.set_xlabel('SNR (dB)', fontsize=12)
    ax2.set_ylabel('准确率', fontsize=12)
    ax2.set_title('调制信号准确率 vs SNR', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 图表已保存到 {save_path}")
    
    plt.show()


def main():
    """主函数"""
    # 配置
    sys_cfg = SystemConfig()
    net_cfg = NetworkConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"使用设备: {device}")
    
    # 模型路径
    model_path = "./checkpoints/best_model.pth"
    
    # 创建评估器
    evaluator = PerformanceEvaluator(sys_cfg, net_cfg, device)
    
    # 1. 评估SNR鲁棒性
    print("\n" + "="*60)
    print("评估SNR鲁棒性...")
    print("="*60)
    snr_range = [-5, -3, 0, 3, 5, 10]
    snr_results = evaluator.evaluate_snr_robustness(model_path, snr_range)
    
    print("\nSNR鲁棒性结果:")
    for snr, k_acc, m_acc in zip(snr_results['snr_db'], snr_results['k_accuracy'], snr_results['m_accuracy']):
        print(f"  SNR={snr:3d}dB: k_acc={k_acc:.4f}, m_acc={m_acc:.4f}")
    
    # 绘制曲线
    plot_snr_robustness(snr_results, save_path="./results/snr_robustness.png")
    
    # 2. 评估收敛速度
    print("\n" + "="*60)
    print("评估收敛速度...")
    print("="*60)
    speed_results = evaluator.evaluate_convergence_speed(model_path, num_samples=100)
    print(f"平均推理时间: {speed_results['inference_time_ms']:.2f} ms")
    print(f"吞吐量: {speed_results['throughput_samples_per_sec']:.2f} samples/s")
    
    # 3. 评估相干性保护
    print("\n" + "="*60)
    print("评估LFM相干性保护...")
    print("="*60)
    coherence_results = evaluator.evaluate_coherence_preservation(model_path, num_samples=100)
    print(f"平均相干性: {coherence_results['avg_coherence']:.4f}")
    print(f"最小相干性: {coherence_results['min_coherence']:.4f}")
    print(f"最大相干性: {coherence_results['max_coherence']:.4f}")
    print(f"相干性标准差: {coherence_results['std_coherence']:.4f}")
    
    print("\n✓ 评估完成!")


if __name__ == "__main__":
    main()
