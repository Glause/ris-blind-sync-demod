"""
主训练脚本
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import os
from datetime import datetime

from config import SystemConfig, NetworkConfig, TrainingConfig, validate_config, set_seed
from data_generator import SyntheticDataGenerator
from network_part1 import MacroLocalizationUnfolding, HardTruncationRLPolicy, PhysicalConstraintLayer
from network_part2 import EigenvalueAdaptiveUnfolding, PCDRLU
from loss_and_training import PCDRLULoss, Trainer


def create_dataloaders(sys_cfg: SystemConfig, net_cfg: NetworkConfig, 
                       train_cfg: TrainingConfig, device: torch.device):
    """创建数据加载器"""
    print("生成训练数据...")
    
    gen = SyntheticDataGenerator(sys_cfg)
    
    # 生成训练集
    train_dataset = gen.generate_dataset(net_cfg.num_train_samples, snr_db=sys_cfg.SNR_dB)
    
    # 生成验证集
    val_dataset = gen.generate_dataset(net_cfg.num_val_samples, snr_db=sys_cfg.SNR_dB)
    
    # 生成测试集
    test_dataset = gen.generate_dataset(net_cfg.num_test_samples, snr_db=sys_cfg.SNR_dB)
    
    # 创建DataLoader
    train_loader = DataLoader(
        TensorDataset(
            train_dataset['y'], train_dataset['x'], train_dataset['m'],
            train_dataset['m_indices'], train_dataset['k_s'], train_dataset['k_est']
        ),
        batch_size=net_cfg.batch_size,
        shuffle=True
    )
    
    val_loader = DataLoader(
        TensorDataset(
            val_dataset['y'], val_dataset['x'], val_dataset['m'],
            val_dataset['m_indices'], val_dataset['k_s'], val_dataset['k_est']
        ),
        batch_size=net_cfg.batch_size,
        shuffle=False
    )
    
    test_loader = DataLoader(
        TensorDataset(
            test_dataset['y'], test_dataset['x'], test_dataset['m'],
            test_dataset['m_indices'], test_dataset['k_s'], test_dataset['k_est']
        ),
        batch_size=net_cfg.batch_size,
        shuffle=False
    )
    
    print(f"✓ 数据加载器创建完成")
    print(f"  训练集: {len(train_loader)} batches")
    print(f"  验证集: {len(val_loader)} batches")
    print(f"  测试集: {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader


def train_epoch(model, train_loader, optimizer, loss_fn, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    loss_components = {'recon': 0.0, 'coherence': 0.0, 'phase': 0.0, 'reg': 0.0}
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
    
    for batch_idx, (y, X, m, m_indices, k_s, k_est) in enumerate(pbar):
        y = y.to(device)
        X = X.to(device)
        m = m.to(device)
        m_indices = m_indices.to(device)
        k_s = k_s.to(device)
        k_est = k_est.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        output = model(y, X, epsilon=0.1)
        
        # 构建batch字典
        batch = {
            'y': y,
            'x': X,
            'm': m,
            'm_indices': m_indices,
            'k_s': k_s,
            'k_est': k_est
        }
        
        # 计算Loss
        loss, loss_dict = loss_fn(output, batch, use_supervised=True)
        
        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # 累积Loss
        total_loss += loss.item()
        for key in loss_components:
            if key in loss_dict:
                loss_components[key] += loss_dict[key]
        
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(train_loader)
    for key in loss_components:
        loss_components[key] /= len(train_loader)
    
    return avg_loss, loss_components


def validate(model, val_loader, loss_fn, device):
    """验证"""
    model.eval()
    total_loss = 0.0
    loss_components = {'recon': 0.0, 'coherence': 0.0, 'phase': 0.0, 'reg': 0.0}
    
    with torch.no_grad():
        for y, X, m, m_indices, k_s, k_est in val_loader:
            y = y.to(device)
            X = X.to(device)
            m = m.to(device)
            m_indices = m_indices.to(device)
            k_s = k_s.to(device)
            k_est = k_est.to(device)
            
            output = model(y, X, epsilon=0.0)
            
            batch = {
                'y': y,
                'x': X,
                'm': m,
                'm_indices': m_indices,
                'k_s': k_s,
                'k_est': k_est
            }
            
            loss, loss_dict = loss_fn(output, batch, use_supervised=True)
            
            total_loss += loss.item()
            for key in loss_components:
                if key in loss_dict:
                    loss_components[key] += loss_dict[key]
    
    avg_loss = total_loss / len(val_loader)
    for key in loss_components:
        loss_components[key] /= len(val_loader)
    
    return avg_loss, loss_components


def evaluate_metrics(model, test_loader, device, sys_cfg):
    """评估指标"""
    model.eval()
    
    k_est_correct = 0
    m_est_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for y, X, m, m_indices, k_s, k_est in test_loader:
            y = y.to(device)
            X = X.to(device)
            m = m.to(device)
            m_indices = m_indices.to(device)
            k_s = k_s.to(device)
            k_est = k_est.to(device)
            
            output = model(y, X, epsilon=0.0)
            
            k_est_pred = output['k_est']
            m_est_pred = output['m_est']
            
            # 计算截断位置准确率
            k_correct = (k_est_pred == k_est).sum().item()
            k_est_correct += k_correct
            
            # 计算调制信号准确率
            m_pred_indices = torch.argmin(
                torch.abs(m_est_pred.unsqueeze(-1) - m.unsqueeze(-1)),
                dim=-1
            )
            m_correct = (m_pred_indices == m_indices).sum().item()
            m_est_correct += m_correct
            
            total_samples += y.shape[0] * sys_cfg.M
    
    k_accuracy = k_est_correct / (len(test_loader.dataset))
    m_accuracy = m_est_correct / total_samples
    
    return {
        'k_accuracy': k_accuracy,
        'm_accuracy': m_accuracy
    }


def main():
    """主函数"""
    # 配置
    sys_cfg = SystemConfig()
    net_cfg = NetworkConfig()
    train_cfg = TrainingConfig()
    
    validate_config(sys_cfg, net_cfg)
    set_seed(42)
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建模型
    print("\n创建模型...")
    model = PCDRLU(sys_cfg, net_cfg).to(device)
    print(f"✓ 模型创建完成")
    print(f"  参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建优化器
    optimizer = optim.Adam(model.parameters(), lr=net_cfg.learning_rate, weight_decay=net_cfg.weight_decay)
    
    # 创建Loss函数
    loss_fn = PCDRLULoss(net_cfg)
    
    # 创建数据加载器
    print("\n创建数据加载器...")
    train_loader, val_loader, test_loader = create_dataloaders(sys_cfg, net_cfg, train_cfg, device)
    
    # 训练
    print("\n开始训练...")
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(train_cfg.stage1_epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{train_cfg.stage1_epochs}")
        print(f"{'='*60}")
        
        # 训练
        train_loss, train_components = train_epoch(model, train_loader, optimizer, loss_fn, device, epoch)
        print(f"训练Loss: {train_loss:.6f}")
        for key, val in train_components.items():
            print(f"  {key}: {val:.6f}")
        
        # 验证
        val_loss, val_components = validate(model, val_loader, loss_fn, device)
        print(f"验证Loss: {val_loss:.6f}")
        for key, val in val_components.items():
            print(f"  {key}: {val:.6f}")
        
        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            # 保存最佳模型
            os.makedirs(train_cfg.checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(train_cfg.checkpoint_dir, 'best_model.pth')
            torch.save(model.state_dict(), checkpoint_path)
            print(f"✓ 最佳模型已保存到 {checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= train_cfg.early_stopping_patience:
                print(f"早停: 验证Loss在{train_cfg.early_stopping_patience}个epoch内未改进")
                break
    
    # 加载最佳模型
    print("\n加载最佳模型...")
    checkpoint_path = os.path.join(train_cfg.checkpoint_dir, 'best_model.pth')
    model.load_state_dict(torch.load(checkpoint_path))
    
    # 测试
    print("\n评估测试集...")
    metrics = evaluate_metrics(model, test_loader, device, sys_cfg)
    print(f"截断位置准确率: {metrics['k_accuracy']:.4f}")
    print(f"调制信号准确率: {metrics['m_accuracy']:.4f}")
    
    print("\n✓ 训练完成!")


if __name__ == "__main__":
    main()
