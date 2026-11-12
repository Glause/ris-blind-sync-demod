# V2 子项目：EXPP纯优化 + 深度展开骨架

本子目录用于你要求的“第2版”：
- 把原始 Matlab 纯优化算法做成模块化 Python
- 重点增强窗位置估计精度（修复 W 偏差几个点）
- 给出可直接训练的深度展开骨架

## 目录结构

- `config_v2.py`：统一参数配置
- `signal_model_v2.py`：信号与数据构造（LFM + 2-bit调制 + AWGN）
- `math_utils_v2.py`：单纯形投影、2-bit硬判决、四象限对齐、差分矩阵
- `optimization_core_v2.py`：核心优化算子
  - STCI粗定位
  - 一维EXPP定位
  - **窗位置精修（新增）**
  - LS-EXPP-I恢复
- `solver_optimization_v2.py`：纯优化端到端求解入口
- `unfolding_model_v2.py`：深度展开网络骨架（物理结构保持）

项目根目录提供两个入口：
- `run_v2_optimization.py`：运行纯优化v2
- `train_unfolding_v2.py`：训练深度展开v2骨架

## 窗位置精修（W偏差优化）

在 `optimization_core_v2.py` 的 `refine_window_position` 中实现：

1. 峰值邻域质心修正：
   - 在 EXPP 概率峰附近取局部质心，抑制单点噪声跳变。
2. 局部重搜索：
   - 在质心附近小范围离散搜索，
   - 打分 = 主相干项 + 次相干集中项，进一步修正偏移几个点的问题。

可调参数（`V2Config`）：
- `centroid_half_width`
- `local_search_half_width`
- `coherence_mix_weight`
- `gate_half_width_ratio`

## 使用方式

### 1) 运行纯优化 V2

在项目根目录运行：

```bash
python run_v2_optimization.py
```

输出包括：
- 真实延迟点
- 估计延迟点
- 2-bit 恢复正确率

### 2) 训练深度展开 V2 骨架

```bash
python train_unfolding_v2.py
```

训练完成后会保存：
- `v2_expp_unfolding_weights.pth`

## 深度展开设计说明

`unfolding_model_v2.py` 里：
- 每层 `EXPPILayer` 对应一次“物理可解释”迭代更新：
  - 梯度步（可学习步长）
  - 正则权重（可学习）
  - 旋转+裁剪投影
  - 菱形域投影
- 层间更新复标量 `k_scalar`
- 保持 LS-EXPP-I 的结构先验，不做黑盒替换

这保证了：
- 可解释
- 与你原公式一致
- 可平滑升级到端到端（定位网络 + 展开恢复）
