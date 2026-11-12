# PC-DRLU: RIS-AmBC盲同步与2-bit盲解调AI求解框架

## 项目概述

本项目实现了一套创新的**物理约束深度强化学习展开网络（Physics-Constrained Deep RL Unfolding Network, PC-DRLU）**，用于解决极低信噪比（0dB及以下）下的RIS赋能环保反向散射（AmBC）盲同步与2-bit盲解调联合优化问题。

### 核心创新点

1. **硬截断RL策略**：用离散动作空间的RL替代Softmax软截取，直接学习时域窗口位置，避免LFM相干性破坏
2. **物理约束层（PCL）**：在网络中显式编码LFM相干性约束和2-bit星座图约束
3. **特征值自适应展开（EVAU）**：将海森矩阵特征值自适应机制展开为可微的神经网络模块
4. **Straight-Through Estimator + Gumbel-Softmax混合**：在保留梯度的同时实现离散化
5. **多任务学习框架**：同时优化同步精度、解调准确率和相位一致性

## 项目结构

```
RL_cbm_extract/
├── main.py                         # 唯一仓库根目录 Python 入口
├── src/                            # 算法实现与历史实验代码
│   ├── solve_window_v3_core.py     # V3 数学核心
│   ├── solve_window_v3_solver.py   # V3 联合求解器
│   ├── v2_expp_unfolding/          # V2 数学求解与 unfolding
│   └── experiments/                # 对比、CNN 训练与测试脚本
├── Decov_of_unknown_location/      # Matlab 基线
├── manuscript/                     # TAES 模板、论文和 EPS 图
├── results/plots/                  # 统一入口导出的对比 EPS 图
├── checkpoints_dk/                 # 学习模型权重（如已训练）
└── requirements.txt
```

## 统一运行入口

所有 Python 算法通过根目录的 `main.py` 调度，不需要从 `src/` 单独运行脚本：

```bash
python main.py --task demo --snr 0
python main.py --task math --samples 100
python main.py --task v2
python main.py --task compare
python main.py --task all
python main.py --task plots
```

`--task all` 运行 V3 数学演示、V2 数学基线、同步/解调基线对比、Matlab 启发式对比，并导出 EPS 图；如果 CNN 权重存在，也会运行 CNN 端到端评估。CNN 训练、旧 MLP 负结果实验和 V2 unfolding 训练分别通过 `--task cnn-train`、`--task mlp`、`--task unfold` 显式启动。训练/全量 Monte Carlo 可能耗时较长，且 unfolding 训练要求先生成离线数据。

安装依赖：

```bash
pip install -r requirements.txt
```
- 自动保存最佳模型到 `checkpoints/best_model.pth`

### 4. 推理和评估

```bash
python inference_and_eval.py
```

评估内容包括：
- SNR鲁棒性（-5dB 到 10dB）
- 收敛速度（推理时间、吞吐量）
- LFM相干性保护

## 系统配置

编辑 `config.py` 修改系统参数：

```python
sys_cfg = SystemConfig(
    N=256,              # 接收信号长度
    M=64,               # LFM参考信号长度
    SNR_dB=0.0,         # 信噪比 (dB)
    fc=2.4e9,           # 载波频率 (Hz)
    fs=1e9,             # 采样率 (Hz)
    B=100e6,            # LFM带宽 (Hz)
    T=64e-9,            # LFM脉冲宽度 (s)
)
```

## 网络架构

### 四阶段架构

```
输入: y ∈ ℂ^N
  ↓
┌─────────────────────────────────────────────────────┐
│ 模块A: 宏观定位展开网络 (5层FISTA展开)
│ 输出: W_soft ∈ [0,1]^{N×M} (列单纯形松弛)
└─────────────────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────────────────┐
│ 模块B: 硬截断RL策略 (DQN)
│ 动作空间: {0, 1, ..., N-M} (截断位置)
│ 输出: k_est (最优截断位置)
└─────────────────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────────────────┐
│ 模块C: 物理约束层
│ 操作: 硬截断 + 相干性验证 + SNR估计
│ 输出: y_ext, coherence, snr_est
└─────────────────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────────────────┐
│ 模块D: 特征值自适应展开 (8层LS-EXPP-I展开)
│ 输出: m_est ∈ {1, j, -1, -j}^M (2-bit调制信号)
└─────────────────────────────────────────────────────┘
  ↓
输出: (k_est, m_est)
```

## 关键特性

### 1. 物理相干性保护

- **LFM相干性约束**：通过物理约束层显式验证匹配滤波器输出
- **硬截断策略**：避免Softmax软截取导致的相位泄漏
- **相干性指标**：实时监测信号质量

### 2. 极低SNR鲁棒性

- **自适应特征值**：根据SNR自动调整步长和极化推力
- **多任务学习**：同时优化多个目标函数
- **TV平滑先验**：防止过拟合和噪声放大

### 3. 快速推理

- **固定网络深度**：无需迭代收敛判断
- **GPU优化**：支持批量推理
- **预期推理时间**：5-10ms（相比纯数学方案的50-100ms）

### 4. 可解释性

- **物理约束层**：所有约束显式编码
- **特征值自适应**：学习参数与数学模型对应
- **模块化设计**：各阶段独立可验证

## 性能指标

### 预期性能

| 指标 | 纯数学方案 | PC-DRLU方案 | 改进 |
|------|----------|-----------|------|
| **推理速度** | 50-100ms | 5-10ms | **5-10倍** |
| **准确率 (SNR=0dB)** | 98% | 95-97% | 略低但可接受 |
| **准确率 (SNR=-5dB)** | 60-70% | 75-85% | **显著提升** |
| **抗噪鲁棒性** | 对初值敏感 | 学习鲁棒初值 | **更稳定** |

## 使用示例

### 基础推理

```python
from config import SystemConfig, NetworkConfig
from network_part2 import PCDRLU
from data_generator import SyntheticDataGenerator
import torch

# 配置
sys_cfg = SystemConfig()
net_cfg = NetworkConfig()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建模型
model = PCDRLU(sys_cfg, net_cfg).to(device)

# 生成测试数据
gen = SyntheticDataGenerator(sys_cfg)
sample = gen.generate_sample(snr_db=0.0)

y = sample['y'].unsqueeze(0).to(device)
X = sample['x'].unsqueeze(0).to(device)

# 推理
with torch.no_grad():
    output = model(y, X, epsilon=0.0)

k_est = output['k_est']
m_est = output['m_est']
coherence = output['coherence']
```

### 批量推理

```python
# 生成批量数据
batch = gen.generate_batch(batch_size=32, snr_db=0.0)

y = batch['y'].to(device)
X = batch['x'].to(device)

# 推理
with torch.no_grad():
    output = model(y, X, epsilon=0.0)

k_est = output['k_est']  # shape: (32,)
m_est = output['m_est']  # shape: (32, M)
```

### 模型训练

```python
from loss_and_training import PCDRLULoss
import torch.optim as optim

# 创建Loss和优化器
loss_fn = PCDRLULoss(net_cfg)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 训练循环
for epoch in range(100):
    for batch in train_loader:
        optimizer.zero_grad()
        
        y = batch['y'].to(device)
        X = batch['x'].to(device)
        
        output = model(y, X, epsilon=0.1)
        loss, loss_dict = loss_fn(output, batch, use_supervised=True)
        
        loss.backward()
        optimizer.step()
```

## 文件说明

### config.py
- `SystemConfig`：系统物理参数（N, M, SNR, LFM参数等）
- `NetworkConfig`：网络架构参数（层数、隐藏维度、Loss权重等）
- `TrainingConfig`：训练策略参数（epoch数、学习率、早停等）

### data_generator.py
- `LFMSignalGenerator`：生成LFM参考信号
- `RISModulationGenerator`：生成2-bit RIS调制信号
- `ChannelSimulator`：模拟信道和噪声
- `SyntheticDataGenerator`：综合数据生成器

### network_part1.py
- `MacroLocalizationUnfolding`：宏观定位展开网络
- `HardTruncationRLPolicy`：硬截断RL策略
- `PhysicalConstraintLayer`：物理约束层

### network_part2.py
- `EigenvalueAdaptiveUnfolding`：特征值自适应展开
- `PCDRLU`：完整PC-DRLU网络

### loss_and_training.py
- `PCDRLULoss`：多任务Loss函数
- `RLRewardFunction`：RL奖励函数
- `ReplayBuffer`：经验回放缓冲区
- `Trainer`：训练器

### train.py
- 完整的训练管道
- 两阶段训练（预训练 + 微调）
- 自动保存最佳模型

### inference_and_eval.py
- `Inference`：推理引擎
- `PerformanceEvaluator`：性能评估器
- SNR鲁棒性评估
- 收敛速度评估
- 相干性保护评估

### demo.py
- 4个演示脚本
- 快速验证框架功能

## 技术细节

### 1. 硬截断RL策略

**问题**：标准Deep Unfolding使用Softmax软截取，导致LFM信号混入多径相位泄漏

**解决方案**：
- 状态空间：(W_soft, y) → 特征向量
- 动作空间：{0, 1, ..., N-M}（离散截断位置）
- 奖励函数：-重构误差 + β·相干性 + γ·相位一致性
- 算法：DQN或PPO

### 2. 特征值自适应展开

**原理**：
```
m_{t+1} = Π_Δ(m_t - α_t ∇f(m_t) - λ_t m_t)
```

其中：
- α_t：自适应下降步长（由网络学习）
- λ_t：自适应极化推力（由网络学习）
- L_max：海森矩阵最大特征值（显式计算）
- Π_Δ：菱形凸包投影

### 3. Gumbel-Softmax + STE离散化

**前向**：硬离散化（argmax）
**反向**：Gumbel-Softmax梯度

这样既保证了离散性，又保留了梯度用于反向传播。

## 参考文献

- Monga et al., "Algorithm Unrolling", IEEE SPM 2021
- Bengio et al., "Estimating or Propagating Gradients Through Stochastic Neurons", arXiv 2013
- Jang et al., "Categorical Reparameterization with Gumbel-Softmax", ICLR 2017
- Vinyals et al., "Pointer Networks", NeurIPS 2015
- Raissi et al., "Physics-informed neural networks", SIAM 2019

## 常见问题

### Q1: 如何修改SNR范围？
编辑 `config.py` 中的 `SystemConfig.SNR_dB`，或在生成数据时指定 `snr_db` 参数。

### Q2: 如何加速训练？
- 使用GPU：确保CUDA可用
- 增加批大小：编辑 `NetworkConfig.batch_size`
- 减少网络深度：编辑 `macro_num_layers` 和 `evau_num_layers`

### Q3: 如何改进准确率？
- 增加训练数据：编辑 `NetworkConfig.num_train_samples`
- 调整Loss权重：编辑 `NetworkConfig.loss_weight_*`
- 增加网络深度：编辑 `macro_num_layers` 和 `evau_num_layers`

### Q4: 如何部署到生产环境？
```python
# 导出模型
torch.onnx.export(model, (y, X), "model.onnx")

# 或使用TorchScript
scripted_model = torch.jit.script(model)
scripted_model.save("model.pt")
```

## 许可证

MIT License

## 联系方式

如有问题或建议，欢迎提出Issue或Pull Request。

---

**最后更新**：2026年3月26日

---

## Agent工作日志（2026-10-13 v3调优）

### 现状结论
- 瓶颈100%在窗位置：窗对时 m 准确率 96~99%，窗错1~2点直接掉到 65%。
- v2（`v2_unfolding_eval_metrics.json`）0dB：win_MAE=1.37，hit=29%，m=65.8%。
- v3基线（`run_solver_v3.py --eval 100`，am=3/expp=60/ls=3x40，search_half=8）0dB：MAE=1.15，hit=65%，m=76.3%。v3候选窗遍历有效，v1/v2归档不再投入。

### 本次改动（`solve_window_v3_core.py` + `solve_window_v3_solver.py`）
1. `expp_1d`：`lam` 增长 `1.5x/上限10*v_n2 → 1.2x/上限2*v_n2`，防止低SNR提前塌到单点。
2. `score_window_fast`：加 `w_coh` 参数（默认0.2，最优区间0.15~0.3），残差打分已验证更差、已回滚。
3. `sweep_candidates`：`top_k` 默认 `3 → 5`（17候选窗，top3在k_raw偏3格时丢真值）。

### 调优后实测（`python run_solver_v3.py --eval 100 --search_half 8`）
```
-4dB: MAE=3.45 hit=17% m=50.6% （相对基线2.84/53.7% 变差，低SNR待治）
-2dB: MAE=1.79 hit=41% m=64.7% （基线1.59/63.0%，持平偏好）
 0dB: MAE=1.02 hit=76% m=82.4% （基线1.15/76.3%，+6.1pt）
 2dB: MAE=0.33 hit=93% m=93.5% （基线0.60/86.8%，+6.7pt）
 4dB: MAE=0.10 hit=98% m=97.8% （基线0.33/92.0%，+5.8pt）
 6dB: MAE=0.13 hit=97% m=97.7% （基线0.22/95.2%，+2.5pt）
```

### 下一步（给后续Agent）
- [ ] `w_coh` 一维扫描 `0~1 step 0.05` 在val集选joint最优（预期+1~2pt）。
- [x] 低SNR多起点（2026-10-13第二轮）：`stci_topk` + `n_starts=3` + `search_half=12/top_k=8`，40样本实测 -4dB m 50.6%→54.4%/hit 17%→28%，0dB 82.4%→87.2%。归一化打分已证伪（MAE直接崩到~10，已回滚，能量尺度本身就是判别信息）。
- [x] 打分权重扫描（第三轮，40样本/-4dB）：发现 `s1≈4e4` 而 `s2,s3≤320`，线性权重天然无效；改对数域后权重生效但最优仅 -4dB 50.0%/0dB 83.4%，不如线性原版（-4dB 54.4%/0dB 87.2%），已回滚线性。`alpha_tv=2.0` 更差（46.9%）。全窗跑LS（top_k=99去预筛）反而掉到42%——说明LS本身在-4dB就会选错窗，不是预筛的锅。结论：**纯数学在-4dB见顶约55%，必须上ML窗修正头**。
- 低SNR推荐预设：`solve_joint(..., search_half=12, top_k=8, n_starts=3, alpha_tv=4.0, am_iter=3, expp_inner=60, ls_outer=3, ls_inner=40)`；默认参数保持快速档（n_starts=1）以免拖慢高SNR。
- [ ] 低SNR专项剩余：`gate_ratio 0.5→0.7` 仅在SNR<0时放宽；`expp n_iter 30→60` 回调；考虑非相干多lag联合打分。
- [ ] 新思路（未做）：只训 `Δk∈[-8,+8]` 17分类窗修正头，输入STCI/EXPP概率+局部波形；不要再训m展开（oracle窗下m已99%，浪费）。
- [ ] 复现命令：`python run_solver_v3.py --snr 0.0` / `python run_solver_v3.py --eval 100 --search_half 8`
