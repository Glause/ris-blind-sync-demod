"""
系统验证脚本 - 检查所有模块是否正常工作
"""

import torch
import sys
import traceback
from config import SystemConfig, NetworkConfig, validate_config, set_seed


def check_imports():
    """检查所有必要的导入"""
    print("\n" + "="*70)
    print("检查1: 模块导入")
    print("="*70)
    
    try:
        print("导入 config...", end=" ")
        from config import SystemConfig, NetworkConfig, TrainingConfig
        print("[OK]")
        
        print("导入 data_generator...", end=" ")
        from data_generator import SyntheticDataGenerator
        print("[OK]")
        
        print("导入 network_part1...", end=" ")
        from network_part1 import MacroLocalizationUnfolding, HardTruncationRLPolicy, PhysicalConstraintLayer
        print("[OK]")
        
        print("导入 network_part2...", end=" ")
        from network_part2 import EigenvalueAdaptiveUnfolding, PCDRLU
        print("[OK]")
        
        print("导入 loss_and_training...", end=" ")
        from loss_and_training import PCDRLULoss, Trainer
        print("[OK]")
        
        print("\n[OK] 所有模块导入成功")
        return True
    except Exception as e:
        print(f"\n[FAIL] 导入失败: {e}")
        traceback.print_exc()
        return False


def check_config():
    """检查配置"""
    print("\n" + "="*70)
    print("检查2: 配置验证")
    print("="*70)
    
    try:
        sys_cfg = SystemConfig()
        net_cfg = NetworkConfig()
        
        print(f"系统配置:")
        print(f"  N={sys_cfg.N}, M={sys_cfg.M}")
        print(f"  SNR={sys_cfg.SNR_dB}dB")
        print(f"  LFM: B={sys_cfg.B/1e6:.0f}MHz, T={sys_cfg.T*1e9:.0f}ns")
        
        print(f"\n网络配置:")
        print(f"  macro_layers={net_cfg.macro_num_layers}")
        print(f"  evau_layers={net_cfg.evau_num_layers}")
        print(f"  rl_hidden_dim={net_cfg.rl_hidden_dim}")
        
        validate_config(sys_cfg, net_cfg)
        print("\n[OK] 配置验证通过")
        return True, sys_cfg, net_cfg
    except Exception as e:
        print(f"\n[FAIL] 配置验证失败: {e}")
        traceback.print_exc()
        return False, None, None


def check_data_generation(sys_cfg):
    """检查数据生成"""
    print("\n" + "="*70)
    print("检查3: 数据生成")
    print("="*70)
    
    try:
        from data_generator import SyntheticDataGenerator
        
        print("创建数据生成器...", end=" ")
        gen = SyntheticDataGenerator(sys_cfg)
        print("[OK]")
        
        print("生成单个样本...", end=" ")
        sample = gen.generate_sample(snr_db=0.0)
        assert sample['y'].shape == (sys_cfg.N,), f"y shape错误: {sample['y'].shape}"
        assert sample['x'].shape == (sys_cfg.M,), f"x shape错误: {sample['x'].shape}"
        assert sample['m'].shape == (sys_cfg.M,), f"m shape错误: {sample['m'].shape}"
        print("[OK]")
        
        print("生成批量样本...", end=" ")
        batch = gen.generate_batch(batch_size=4, snr_db=0.0)
        assert batch['y'].shape == (4, sys_cfg.N), f"batch y shape错误: {batch['y'].shape}"
        assert batch['x'].shape == (4, sys_cfg.M), f"batch x shape错误: {batch['x'].shape}"
        print("[OK]")
        
        print("\n[OK] 数据生成检查通过")
        return True
    except Exception as e:
        print(f"\n[FAIL] 数据生成检查失败: {e}")
        traceback.print_exc()
        return False


def check_network_modules(sys_cfg, net_cfg):
    """检查网络模块"""
    print("\n" + "="*70)
    print("检查4: 网络模块")
    print("="*70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    try:
        from network_part1 import MacroLocalizationUnfolding, HardTruncationRLPolicy, PhysicalConstraintLayer
        from network_part2 import EigenvalueAdaptiveUnfolding, PCDRLU
        from data_generator import SyntheticDataGenerator
        
        gen = SyntheticDataGenerator(sys_cfg)
        batch = gen.generate_batch(batch_size=2, snr_db=0.0)
        
        y = batch['y'].to(device)
        X = batch['x'].to(device)
        m = batch['m'].to(device)
        k_true = batch['k_est'].to(device)
        
        # 模块A: 宏观定位
        print("测试模块A (宏观定位展开)...", end=" ")
        macro_loc = MacroLocalizationUnfolding(sys_cfg, net_cfg).to(device)
        W_soft = macro_loc(y, X, m)
        assert W_soft.shape == (2, sys_cfg.N, sys_cfg.M), f"W_soft shape错误: {W_soft.shape}"
        print("[OK]")
        
        # 模块B: RL策略
        print("测试模块B (硬截断RL策略)...", end=" ")
        rl_policy = HardTruncationRLPolicy(sys_cfg, net_cfg).to(device)
        k_est = rl_policy(W_soft, y, epsilon=0.0)
        assert k_est.shape == (2,), f"k_est shape错误: {k_est.shape}"
        print("[OK]")
        
        # 模块C: 物理约束
        print("测试模块C (物理约束层)...", end=" ")
        phys_constraint = PhysicalConstraintLayer(sys_cfg).to(device)
        constraints = phys_constraint(y, W_soft, k_est, X)
        assert constraints['y_ext'].shape == (2, sys_cfg.M), f"y_ext shape错误: {constraints['y_ext'].shape}"
        print("[OK]")
        
        # 模块D: 特征值自适应展开
        print("测试模块D (特征值自适应展开)...", end=" ")
        evau = EigenvalueAdaptiveUnfolding(sys_cfg, net_cfg).to(device)
        m_est = evau(constraints['y_ext'], X, constraints['snr_est'])
        assert m_est.shape == (2, sys_cfg.M), f"m_est shape错误: {m_est.shape}"
        print("[OK]")
        
        # 完整网络
        print("测试完整PC-DRLU网络...", end=" ")
        model = PCDRLU(sys_cfg, net_cfg).to(device)
        output = model(y, X, epsilon=0.0)
        assert 'k_est' in output, "输出缺少k_est"
        assert 'm_est' in output, "输出缺少m_est"
        assert 'coherence' in output, "输出缺少coherence"
        print("[OK]")
        
        print("\n[OK] 网络模块检查通过")
        return True
    except Exception as e:
        print(f"\n[FAIL] 网络模块检查失败: {e}")
        traceback.print_exc()
        return False


def check_loss_function(sys_cfg, net_cfg):
    """检查Loss函数"""
    print("\n" + "="*70)
    print("检查5: Loss函数")
    print("="*70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        from loss_and_training import PCDRLULoss
        from network_part2 import PCDRLU
        from data_generator import SyntheticDataGenerator
        
        gen = SyntheticDataGenerator(sys_cfg)
        batch = gen.generate_batch(batch_size=2, snr_db=0.0)
        
        y = batch['y'].to(device)
        X = batch['x'].to(device)
        m = batch['m'].to(device)
        m_indices = batch['m_indices'].to(device)
        k_s = batch['k_s'].to(device)
        k_est = batch['k_est'].to(device)
        
        print("创建Loss函数...", end=" ")
        loss_fn = PCDRLULoss(net_cfg)
        print("[OK]")
        
        print("创建模型...", end=" ")
        model = PCDRLU(sys_cfg, net_cfg).to(device)
        print("[OK]")
        
        print("前向传播...", end=" ")
        output = model(y, X, epsilon=0.0)
        print("[OK]")
        
        print("计算Loss...", end=" ")
        batch_dict = {
            'y': y,
            'x': X,
            'm': m,
            'm_indices': m_indices,
            'k_s': k_s,
            'k_est': k_est
        }
        loss, loss_dict = loss_fn(output, batch_dict, use_supervised=True)
        assert loss.item() > 0, "Loss应该为正"
        print("[OK]")
        
        print(f"Loss值: {loss.item():.6f}")
        print(f"Loss分量: {loss_dict}")
        
        print("\n[OK] Loss函数检查通过")
        return True
    except Exception as e:
        print(f"\n[FAIL] Loss函数检查失败: {e}")
        traceback.print_exc()
        return False


def check_backward_pass(sys_cfg, net_cfg):
    """检查反向传播"""
    print("\n" + "="*70)
    print("检查6: 反向传播")
    print("="*70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        from loss_and_training import PCDRLULoss
        from network_part2 import PCDRLU
        from data_generator import SyntheticDataGenerator
        import torch.optim as optim
        
        gen = SyntheticDataGenerator(sys_cfg)
        batch = gen.generate_batch(batch_size=2, snr_db=0.0)
        
        y = batch['y'].to(device)
        X = batch['x'].to(device)
        m = batch['m'].to(device)
        m_indices = batch['m_indices'].to(device)
        k_s = batch['k_s'].to(device)
        k_est = batch['k_est'].to(device)
        
        print("创建模型和优化器...", end=" ")
        model = PCDRLU(sys_cfg, net_cfg).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = PCDRLULoss(net_cfg)
        print("[OK]")
        
        print("执行训练步骤...", end=" ")
        optimizer.zero_grad()
        output = model(y, X, epsilon=0.1)
        batch_dict = {
            'y': y,
            'x': X,
            'm': m,
            'm_indices': m_indices,
            'k_s': k_s,
            'k_est': k_est
        }
        loss, _ = loss_fn(output, batch_dict, use_supervised=True)
        loss.backward()
        optimizer.step()
        print("[OK]")
        
        print("检查梯度...", end=" ")
        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad = True
                break
        assert has_grad, "没有检测到梯度"
        print("[OK]")
        
        print("\n[OK] 反向传播检查通过")
        return True
    except Exception as e:
        print(f"\n[FAIL] 反向传播检查失败: {e}")
        traceback.print_exc()
        return False


def check_inference_speed(sys_cfg, net_cfg):
    """检查推理速度"""
    print("\n" + "="*70)
    print("检查7: 推理速度")
    print("="*70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        import time
        from network_part2 import PCDRLU
        from data_generator import SyntheticDataGenerator
        
        gen = SyntheticDataGenerator(sys_cfg)
        batch = gen.generate_batch(batch_size=32, snr_db=0.0)
        
        y = batch['y'].to(device)
        X = batch['x'].to(device)
        
        print("创建模型...", end=" ")
        model = PCDRLU(sys_cfg, net_cfg).to(device)
        model.eval()
        print("[OK]")
        
        print("预热GPU...", end=" ")
        with torch.no_grad():
            for _ in range(5):
                _ = model(y[:4], X[:4], epsilon=0.0)
        print("[OK]")
        
        print("测量推理时间...", end=" ")
        start_time = time.time()
        with torch.no_grad():
            for _ in range(10):
                _ = model(y, X, epsilon=0.0)
        end_time = time.time()
        
        total_time = end_time - start_time
        avg_time_per_batch = total_time / 10 * 1000  # ms
        avg_time_per_sample = avg_time_per_batch / 32  # ms
        
        print("[OK]")
        print(f"平均推理时间 (批大小32): {avg_time_per_batch:.2f} ms")
        print(f"平均推理时间 (单个样本): {avg_time_per_sample:.2f} ms")
        
        print("\n[OK] 推理速度检查通过")
        return True
    except Exception as e:
        print(f"\n[FAIL] 推理速度检查失败: {e}")
        traceback.print_exc()
        return False


def main():
    """主函数"""
    print("\n" + "="*70)
    print("PC-DRLU 系统验证")
    print("="*70)
    
    set_seed(42)
    
    # 检查列表
    checks = [
        ("模块导入", check_imports),
        ("配置验证", lambda: check_config()),
    ]
    
    # 执行前两个检查
    results = {}
    for name, check_fn in checks:
        if name == "配置验证":
            success, sys_cfg, net_cfg = check_fn()
            results[name] = success
            if not success:
                print("\n[FAIL] 系统验证失败")
                return
        else:
            results[name] = check_fn()
            if not results[name]:
                print("\n[FAIL] 系统验证失败")
                return
    
    # 执行后续检查
    remaining_checks = [
        ("数据生成", lambda: check_data_generation(sys_cfg)),
        ("网络模块", lambda: check_network_modules(sys_cfg, net_cfg)),
        ("Loss函数", lambda: check_loss_function(sys_cfg, net_cfg)),
        ("反向传播", lambda: check_backward_pass(sys_cfg, net_cfg)),
        ("推理速度", lambda: check_inference_speed(sys_cfg, net_cfg)),
    ]
    
    for name, check_fn in remaining_checks:
        results[name] = check_fn()
        if not results[name]:
            print(f"\n[FAIL] 系统验证失败 (在 {name} 处)")
            return
    
    # 总结
    print("\n" + "="*70)
    print("验证总结")
    print("="*70)
    
    for name, success in results.items():
        status = "[OK]" if success else "[FAIL]"
        print(f"{status} {name}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n[OK] 所有检查通过! 系统已准备好使用")
        print("\n下一步:")
        print("  1. 运行演示: python demo.py")
        print("  2. 训练模型: python train.py")
        print("  3. 评估性能: python inference_and_eval.py")
    else:
        print("\n[FAIL] 某些检查失败，请查看上面的错误信息")
        sys.exit(1)


if __name__ == "__main__":
    main()
