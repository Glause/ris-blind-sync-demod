# W–m 研究成果向 TAES 主线的迁移审查

基于 W–m 分支 HEAD 9d27698 的 Stage 1–3A 审查。本文只定义可迁移内容和验证任务，不代表 W–m 分支的分段模型或结果已经成为 TAES 结果。

## 1. 迁移原则

- TAES 的主模型保持 samplewise：y = g P_k X m + w，m 属于 QPSK^M。
- 不引入已知分段数、固定段长或分段边界作为 TAES 的先验。
- W–m 分支的分段模型 y = g P_k X S b + w 仅用于推导来源；samplewise 对应 S=I_M、B=M。必须在 TAES 仿真器和小尺寸穷举上重新验证，不能复制 W–m 的 B=16/32 性能结果。
- TAES 当前 Proposed 使用 alpha=6 的正则化目标；W–m Exact Profile-ML 使用未正则化离散似然（alpha=0）。两者目标不同，必须标为 ML reference / diagnostic，而不是同目标求解器对照。
- 本迁移不改变 TAES 已锁定的 Proposed、参数、数据、checkpoint 和已有结论。新增结果完成并审查前，不修改论文主张。

## 2. 可迁移推导

### 2.1 完整记录 Profile Likelihood

对 samplewise m，定义 c_k = X^H P_k^H y_k（实现中按统一完整记录嵌入/窗口算子计算）。在单位模 QPSK、固定窗口和复增益模型下，参考能量 d = ||X m||^2 = ||x||^2 = E_x。消去复增益得到与完整记录最小二乘等价的解释能量排序：

    g_hat(k,m) = (m^H c_k) / E_x
    J_k(m) = |m^H c_k|^2 / E_x
    J_k^* = max_{m in Q^M} J_k(m)

完整记录常数项 ||y||^2 对所有 k 相同，因此可以从排序目标中消去。实现必须核对 X、P_k 的维度和共轭转置方向，不能仅凭公式抄写。

正实增益对应的 profile score 为：

    J_k^+(m) = [Re(m^H c_k)]_+^2 / E_x

应单独实现并验证，不与未知复增益版本混用。

### 2.2 Exact QPSK Phase Sweep

复增益下，固定 k 的精确离散子问题为 max_{m in Q^M} |m^H c_k|。利用公共相位变量 phi，将其转为一维分段函数最大化：

    psi(phi) = sum_i max(|Re(exp(-j phi)c_i)|, |Im(exp(-j phi)c_i)|)

切换事件位于每个 c_i 的相位减 pi/4 后模 pi/2 的位置。排序全部事件，并在每个区间内检查端点和驻点，可获得精确最大值。TAES 迁移时必须使用 M=320 的 samplewise 版本，并先与小尺寸 4^M 穷举逐实例核对。

### 2.3 B1 Safe Upper Bound

对任意 QPSK m，有 |m^H c_k| <= sum_i |c_{k,i}|，因此：

    U_1(k) = (sum_i |c_{k,i}|)^2 / E_x >= J_k^*

按 U_1(k) 降序访问窗口；每处理一个窗口计算精确 J_k^* 并更新 incumbent。若剩余最大上界不超过 incumbent，则可停止，且已证明全局最优。注意所有合法窗口的 c_k 和 U_1(k) 仍需计算；剪枝减少的是昂贵的精确 QPSK phase sweep 数量，而不是所有相关计算。

### 2.4 真实窗口上界紧致性

在无噪声真实窗口 y_k = g X m_true 下，各 c_{k,i} 具有可由同一公共 QPSK 旋转对齐的相位结构，因此 B1 在理想模型下可达到等号。需要将这一结论写成严格命题，明确非零分量、增益非零、采样能量和插入算子条件；噪声下只讨论上界差距和经验剪枝率，不声称仍然取等。

## 3. 建议新增 TAES 实验

1. Samplewise Exact-ML + B1：设置 S=I_M、B=M，仅作为 samplewise 模型下的未正则化 ML 参考。
2. Full-window Exact-ML：在小尺寸 M 上对所有时延和全部 QPSK 序列穷举，作为 Exact-ML/B1 的正确性 oracle。
3. B1 vs Full-window Exact-ML：逐记录核对最优 delay、QPSK 序列（按公共旋转等价）和 profile score 完全一致。
4. M=320 性能：报告全部合法时延 L=N-M+1、精确 phase sweep 次数、剪枝率、相关计算时间、phase-sweep 时间、总运行时间和内存。
5. SNR 分析：沿用已锁定的新测试集或另建预注册测试协议；不得在现有 TAES campaign 测试集上选择参数或挑选有利结果。
6. 正实与复增益分开报告。B1 在正实增益下的收益可能较小，不能把 W–m complex-gain 的加速数字直接移植。

## 4. 结果解释边界

- Exact-ML 优化的是 alpha=0 的离散似然；Proposed 优化包含 alpha=6 的正则化目标。两者性能差异同时反映目标差异和求解策略差异。
- B1 的全局最优性是对 samplewise 离散 ML 目标的数学保证，不等于真实调制序列必然正确，也不等于带正则 Proposed 的目标全局最优。
- W–m 分支 Stage 3A 的 B=8/12/14/16/32、非等长分段和长脉冲结果只能留在独立研究报告中，不能作为 TAES samplewise 结果。
- 不把 W 连续松弛、未知分段边界估计或 Joint W–m MM 写成 TAES 已完成方法。

## 5. 执行顺序

先实现 samplewise 代数核与穷举测试，再实现 Exact Phase Sweep 和 B1，最后在 TAES 新独立结果目录运行配对实验。所有阶段通过后再决定是否把该基线写入 TAES。不要先改论文正文。