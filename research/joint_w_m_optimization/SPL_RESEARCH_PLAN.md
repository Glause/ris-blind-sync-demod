# 独立短文研究计划：Exact Profile-ML and Safe Branch-and-Bound

基于当前 W–m 分支 HEAD 9d27698 的 Stage 1–3A 审查。目标是评估并推进一篇独立于 TAES 的短文（优先按 IEEE Signal Processing Letters 的篇幅和贡献密度组织）。本计划不代表当前已经达到投稿成熟度。

## 1. 论文定位

建议暂定题目：

Exact Profile-Likelihood-Based Blind Synchronization and QPSK Demodulation for RIS-Modulated LFM Pulses

核心问题：在已知 LFM 参考、未知整数脉冲时延、未知复增益和已知分段常值 QPSK 反射结构下，如何对完整接收记录进行精确联合 ML 估计，并避免对所有合法时延都执行昂贵的离散 QPSK 优化？

建议主线：
1. 完整记录 Profile-ML：解析消去未知复增益。
2. Exact QPSK phase sweep：将固定窗口离散 QPSK 最大化转为有限事件的一维相位搜索。
3. B1 safe branch-and-bound：用可证明上界筛除不可能优于 incumbent 的时延窗口，保持全局最优性。

不要把一般的未知相位 QPSK 检测或三角不等式本身宣称为首次提出。创新边界应放在这些结构如何组合成 RIS-modulated LFM 的完整记录联合时延/离散调制接收机，以及 B1 在该问题中的可证明剪枝效果。

## 2. 数学主线与需要补严的证明

### 2.1 统一模型

    y = g P_k X S b + w,  b in Q^B,  Q={1,j,-1,-j}

S 的列具有互不相交的分段支撑，允许不同段长和非等长尾段。当前算法假设 S 已知；不声称估计未知分段边界。采样长度 M、符号数 B、每段采样数及 N 均作为配置参数，不固定为 16 段。

### 2.2 复增益 Profile Likelihood

定义 c_k = S^H X^H P_k^H y，E_x=||x||^2。利用单位模 QPSK 和 S 的不相交支撑，证明 b^H S^H X^H X S b=E_x，从而

    g_hat(k,b) = b^H c_k / E_x
    J_k(b) = |b^H c_k|^2 / E_x

完整离散联合问题为 max_k max_{b in Q^B} J_k(b)。必须从完整记录似然推导，明确被消去的 ||y||^2 是跨候选常数；不能只从窗口内 LS 残差推导。

正实增益单独推导，不与复增益公式混用：

    J_k^+(b) = [Re(b^H c_k)]_+^2 / E_x

### 2.3 Exact QPSK Phase Sweep

证明

    max_{b in Q^B}|b^H c| = max_{phi in [0,pi/2)} sum_r max(|Re(e^{-j phi}c_r)|, |Im(e^{-j phi}c_r)|).

列出全部分支切换事件，证明在每个相邻事件区间内目标具有单一正弦形式，并完整枚举端点和驻点即可获得精确最大值。说明退化情形：c_r=0、重复事件、区间为空、并列最大值和公共 QPSK 旋转等价。

### 2.4 B1 Safe Upper Bound 与全局最优性

    U_1(k) = (sum_r |c_{k,r}|)^2 / E_x >= J_k^*.

按上界降序访问候选窗口，维护精确 incumbent。若剩余最大上界 <= incumbent（数值实现需使用保守容差和向外舍入/安全 margin），则终止。证明被剪枝窗口均不可能超过 incumbent，因此算法返回完整离散联合问题的全局最优解。

必须特别处理浮点安全性：不能用普通浮点误差下的近似上界冒充严格上界。实现中应采用保守比较，例如仅当 U_k <= incumbent - tau_safe 时剪枝，并验证 tau_safe 对 dtype、累加顺序和规模的影响。报告 exact tie 的确定性规则。

### 2.5 真实窗口上界紧致性

在无噪声真实窗口、非零复增益及模型假设成立时，说明 c_{k0,r} 的相位由公共增益相位和真实 QPSK 状态决定，因此所有分量可被同一 phi 对齐，B1 取等。将零分量、段能量非零和插入窗口条件写清楚。噪声下不声称取等，只做 upper-bound gap 和剪枝效率的统计。

## 3. 必须完成的实验

### Phase A：Samplewise 验证

- 设置 S=I_M、B=M，验证算法不依赖特定分段数量或段长。
- M=1..8 的小尺寸完整联合穷举，对照 Exact Phase Sweep、Full-window Exact-ML 和 B1。
- 对复增益、正实增益分别验证；按公共 QPSK 旋转比较符号序列。
- 在 M=160、320 下测试 B1 的剪枝数量、准确性和时间。注意 B=M 时 phase sweep 的代价会增加，不能沿用 B=16 的加速结论。
- samplewise 模型若出现剪枝退化，应如实报告；它可能成为论文适用范围的重要发现。

### Phase B：分段结构一般性

- 保留已有 B=8、12、14、16、32 配置和非等长段长实验。
- 新增更多 B、段长和尾段组合，预先冻结配置。
- 测试 M=160、320、640 及不同 N/M 比例。
- 明确区分等长、非等长和短尾段，分析 B、M、L 对运行时间和剪枝数的影响。
- 不把已知 S 的结果写成未知边界估计。

### Phase C：信噪比与传播条件

- 六个或更多预注册 SNR，增加低 SNR 密度；每个 cell 使用独立 record seeds。
- 正实增益、随机常相位复增益分别报告。
- 对 complex gain 与 positive-real gain 分开分析 B1 收益。
- 可增加小幅 Doppler 失配作为鲁棒性补充，但不能混入主模型的精确最优性声明。
- 不急于引入多径和非理想 RIS；先确保当前理想模型论文主线足够完整。

### Phase D：基线与复杂度

- Full-window Exact-ML：小尺寸穷举或完整 phase sweep，作为精确参考。
- B1 Safe BnB：核心方法。
- 无剪枝 Full-window Phase Sweep：隔离 B1 的作用。
- 简单上界排序、matched-filter 排序、block-energy 排序、B3/B4 等已有策略：仅保留最有解释力的少数消融。
- 比较精确窗口求解次数、总相关计算、排序时间、phase-sweep 时间、总墙钟时间和内存。
- 理论复杂度与当前向量化实现复杂度分开报告；当前批量向量化代码若为 O(B^2)，不得把标量事件算法 O(B log B) 直接写成实现复杂度。

## 4. 统计与可复现

- 所有配置、seed、代码 SHA、输入数组 hash 在测试前冻结。
- 至少 3 个独立 record-seed 批次；样本量依据验证集方差和置信区间精度确定。
- 报告每条记录的最优时延、离散序列、profile score、精确窗口数、剪枝窗口数和运行时间。
- 对每条记录验证 B1 输出与无剪枝 Full-window Exact-ML 完全一致（小规模全部；大规模按独立记录逐条比较）。
- 保存所有失败、超时、退化和剪枝率为零的记录，不删失败样本。
- 不复用已观察过的测试集作为新的未见确认集。

## 5. 与 TAES 的边界

- SPL 论文采用分段常值 QPSK 模型，S 为已知配置矩阵；不宣称未知分段边界估计。
- TAES 采用 samplewise QPSK + EXPP-I 正则化候选搜索。两篇论文的目标函数、算法和主要贡献必须明确区分。
- SPL 的 samplewise S=I_M 试验可以用于理解一般性，但若 TAES 也加入同类实验，必须披露关联稿件并避免重复发表同一组结果/图表。
- 不把 TAES 的实验表格或 W–m 分支结果直接复制到另一篇论文；共享物理模型需用独立叙述，并明确引用相关工作。

## 6. 投稿成熟度门槛

只有以下条件全部满足后，才开始写投稿版：
1. Profile likelihood 推导与完整记录模型逐项一致。
2. Exact Phase Sweep 有完整证明和穷举核验。
3. B1 上界和停止条件有严格证明，数值剪枝安全性有实现保障。
4. Samplewise 与分段模型均有结果，清楚说明适用边界。
5. 复杂度分析对应真实实现，运行时间统计可复现。
6. 相关工作检索完成，创新性边界经逐篇对比。
7. 结果支持明确、有限且可验证的贡献主张。

在上述门槛通过前，不要把当前 Stage 3A 的结果包装成已完成的 SPL 投稿稿件。