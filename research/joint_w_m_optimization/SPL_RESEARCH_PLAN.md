# 2026-11-17 执行修订：SPL Stage 3B 与 TAES 分工

> 本修订优先于本文后续章节中与之冲突的旧执行顺序。目标分支：`research/joint-w-m-optimization`。修订前分支 HEAD：`3ee11fd375921540ba2d39aeb7517d52aa83f963`。已完成的 Stage 3A 报告记录的实验代码 HEAD：`9757e5dca09ec930d11b693cf836f864c8199400`。

## A. 两条研究线的最终边界

**SPL 保留 Exact Profile-ML + Exact QPSK Phase Sweep + B1 Safe Branch-and-Bound 作为核心研究主线。TAES 不实施 B1。**

- SPL：研究已知一般分段展开矩阵 (S) 下的完整记录、未正则化离散 Profile-ML，以及不改变全局 ML 解的安全剪枝。
- TAES：保持 samplewise (m\in\mathcal Q^M)、`alpha=6` EXPP-I 正则化和局部候选搜索。TAES 可以借鉴 Profile-ML/Phase Sweep 的数学推导，但不实现 B1，也不把 SPL 的 B1 实验移植到 TAES。
- 两条线独立开发、独立数据、独立结果目录和独立论文叙述。允许共享经过验证的代数推导，但不得复制实验表、图、逐记录结果或性能结论。

## B. 已完成结果的冻结原则

1. Stage 1–2 和 Stage 3A 的代码、配置、报告及结果均作为历史证据保留。
2. Stage 3A 已覆盖一般分段配置，并已报告 B1 与 Full-window Exact-ML 的逐记录一致性和加速表现。其结论只适用于报告中的模型、配置、SNR、增益和实现，不自动推广到 samplewise (S=I_M)。
3. 不重复运行完整 Stage 3A 108-cell campaign，不覆盖 `stage3a_records.jsonl.gz`、`stage3a_results.json`、历史图表或报告。
4. 本轮进入 Stage 3B：重点补齐 B1 浮点安全性审计和 samplewise 泛化实验，而不是继续扩展 W 连续松弛/Joint W–m MM。

## C. Stage 3B 的优先任务

### C1. 代码与代数审计

先审查当前实现：

- `profile_likelihood.py`；
- `phase_sweep.py`；
- `exact_ml.py`；
- `multihypothesis.py`；
- `model.py`；
- Stage 1–3A 的正确性测试和实验协议。

核对完整记录相关向量：

```
c_k = S^H X^H P_k^H y,
E_x = ||x||^2.
```

核对 (S) 的列支撑互不重叠、每个样本恰好被一个分段覆盖，以及：

```
b^H S^H X^H X S b = E_x.
```

复增益、正实增益公式必须分开。不得将正实增益的闭式子问题错误地当作复增益 Phase Sweep。

### C2. B1 的实数域证明与浮点剪枝安全性

实数精确算术下，对任意 (b\in\mathcal Q^B)：

```
|b^H c_k| <= sum_r |c_{k,r}|,
U_1(k) = (sum_r |c_{k,r}|)^2 / E_x >= J_k*.
```

因此，按 (U_1(k)) 降序处理窗口，维护一个由可行 QPSK 序列得到的 incumbent，可以在剩余窗口均不可能超过 incumbent 时安全终止。

**必须把实数域数学保证与浮点实现保证分开。** 不能只写“增加一个经验 epsilon”就声称严格数值安全。

实现应满足：

1. 为每个窗口计算可审计的上界上包络 (U_k^{\mathrm{upper}})，覆盖相关计算、复数模、求和、平方和除法中的浮点误差。
2. 为 incumbent 构造可行序列对应的目标值下包络 (J_{\mathrm{inc}}^{\mathrm{lower}})。Phase Sweep 返回的最大值不能未经核验就直接当作严格下界；应对返回的可行 QPSK 序列重新计算其实际离散目标，并给出保守误差控制。
3. 只有满足
   ```
   max_remaining U_k_upper < J_inc_lower
   ```
   时才允许剪枝。使用严格小于号，以保留并列最优值及既定 tie-break 的正确性。若上界与 incumbent 可能相等，不得剪枝。
4. 优先采用有向舍入区间计算或有明确推导的浮点误差界。若只能使用经验安全 margin，必须将其称为“经测试的保守数值策略”，不得称为形式化浮点认证。
5. 不能认为对最终结果简单调用一次 `nextafter` 就自动覆盖整条计算链的误差。必须分析 dtype、累加顺序、复数模实现、(B)、(M)、(L) 和 (E_x) 的影响。
6. 对小尺寸问题用高精度/穷举 oracle 验证所有剪枝决定；对代表性大尺寸记录比较普通 float64、保守上/下包络和高精度审计结果。
7. tie-breaking 固定且可复现：时延优先最小 (k)，符号序列按约定字母顺序，复增益下按公共 QPSK 旋转等价处理。

如果无法给出可验证的浮点安全依据，必须停止“严格安全剪枝”结论，报告阻塞原因；不能通过放宽容差掩盖潜在误剪。

### C3. Samplewise 泛化：最高优先级新实验

设置：

```
S = I_M,  B = M,  m in Q^M.
```

这是一项 SPL 的模型泛化验证，不是把 TAES 论文实验复制过来。不得引入固定分段数、固定段长或已知边界。

最低配置：

- (M=160)；
- (M=320)；
- 对应多个 (N/M) 和合法窗口数 (L=N-M+1)；
- 预注册低、中、高 SNR；
- 复增益与正实增益分开；
- 每个配置使用独立、预先冻结的 record seeds。

必须比较：

1. Full-window Exact-ML + Exact Phase Sweep；
2. B1 Safe Branch-and-Bound；
3. 必要时的小尺寸完整 (4^M) 穷举 oracle。

逐记录核对：

- 最优时延；
- profile score；
- QPSK 序列（复增益下按公共旋转等价）；
- B1 精确求解窗口数；
- 剪枝窗口数；
- 相关计算时间、Phase Sweep 时间、排序时间、总运行时间和峰值内存。

B1 与 Full-window Exact-ML 必须逐记录返回同一全局最优结果。若 samplewise (B=M) 下剪枝率明显下降或 B1 不再有实际加速，必须如实报告。这不会自动否定分段模型下的结果，但会限制论文的适用范围和贡献表述。

正实增益下，内层 QPSK 优化有 (O(B)) 闭式解；B1 的额外上界和排序开销可能抵消其收益。可以保留小规模对照，但不能预设 B1 在正实增益下也有显著加速，更不能把复增益加速比移植过去。

### C4. 一般分段模型补充

Stage 3A 已覆盖 (B=8,12,14,16,32)、非等长段和短尾段。先审查其代码、配置与结果是否足以支撑一般性结论。

只补充确实存在的覆盖缺口，例如更大的 (M)、不同 (N/M) 或极端段长分布。不得为增加表格数量而重复已有配置。所有新配置和 seeds 必须在查看结果前冻结。

### C5. 复杂度与真实实现审计

分别报告：

- 相关向量构造和全部上界计算；
- 上界排序；
- 实际执行的精确 Phase Sweep 次数；
- 每次 Phase Sweep 的理论复杂度；
- 当前批量/向量化实现的实际复杂度；
- 总运行时间和峰值内存。

B1 不消除所有合法窗口的相关计算。理论上的标量 Phase Sweep (O(B\log B)) 不能直接代替当前批量实现的真实复杂度；必须检查并报告实现中是否存在 (O(B^2)) 的广播/事件处理开销。

### C6. Stage 3A 代码与报告一致性核查

Stage 3B 必须先核对现有 B1 实现与报告是否一致，不能只沿用 Stage 3A 的文字结论：

- 当前 `multihypothesis.py::bound_driven_full_prune` 先通过 `fast_block_correlations` 构造全部合法窗口的块相关，再计算 B1 上界并按 `U1` **降序**排序，最后逐个执行精确窗口求解。因此 B1 减少的是 Exact Phase Sweep 调用次数，不会免除全部窗口的相关计算；性能报告必须把相关构造、上界计算、排序和 Phase Sweep 分开计时。
- Stage 3A 报告 §4.4 中“按 `U1_k` 升序处理窗口”的文字与当前代码的降序实现不一致。Stage 3B 应核实后在审计报告中记录并给出正确表述；不要覆盖或改写冻结的 Stage 3A 原始报告。
- 当前实现的停止判断使用普通 float64 的 `upper[k] <= best_value`。这只能说明实数域上界的算法意图，不能单独构成浮点剪枝安全证明，也可能影响并列最优和 tie-break。Stage 3B 必须按 C2 的向外上界/向下 incumbent 包络重新审计；无法认证时明确降级，不得继续使用形式化“floating-point safe”表述。

## D. 实验协议与保护

- 先完成代码正确性和 validation profiling，再冻结新配置、seed 列表、代码 SHA 和输入哈希。
- 不把已观察的 Stage 3A 数据或历史测试 seeds 称为新的未见确认集。
- 不根据正式测试结果调整配置、浮点 margin、候选顺序或剪枝规则。
- 每条记录保存 Exact-ML 和 B1 的最优 (k)、QPSK 序列、gain、score、精确求解次数、剪枝次数、耗时和状态。
- 保存所有失败、超时、剪枝率为零、B1 与 Full-window 不一致的记录。
- 新结果放入独立的 Stage 3B 目录，不覆盖 Stage 1–3A 证据。

## E. SPL 的 Go/No-Go 条件

继续形成 SPL 投稿稿件前，至少需要：

1. 完整记录 Profile-ML 推导通过独立核对；
2. Exact QPSK Phase Sweep 证明与穷举核验通过；
3. B1 的实数域上界、incumbent 和停止条件证明通过；
4. 浮点剪枝的安全级别被准确界定，不能夸大；
5. Samplewise (S=I_M) 的 (M=160/320) 泛化结果完成；
6. 一般分段模型结果可复现；
7. 复杂度对应真实代码，而非只引用理想化复杂度；
8. 文献检索和创新边界审查完成。

若 B1 在 samplewise 下不再有效，可以将 SPL 的适用范围明确限定为已知分段常值结构；不能隐瞒退化结果。若 B1 在分段模型下也无法稳定保持与 Full-window Exact-ML 一致，或无法提供可信的数值安全机制，则暂停投稿主张并重新评估。

## F. 交付与停止条件

Stage 3B 至少交付：

- `STAGE3B_IMPLEMENTATION_AUDIT.md`；
- `STAGE3B_NUMERICAL_SAFETY_REPORT.md`；
- `STAGE3B_SAMPLEWISE_REPORT.md`；
- 新的冻结实验协议和 seed manifest；
- 单元测试、逐记录结果、复杂度/运行时间表和可视化；
- 更新后的 SPL 投稿成熟度评估。

本轮只在 `research/joint-w-m-optimization` 分支工作。不得修改 TAES、main 或 EXPP 分支。不得将 Joint W–m MM 重新设为主线。完成 Stage 3B 后提交完整报告并停止，等待作者 Review。

---

# 独立短文研究计划：Exact Profile-ML and Safe Branch-and-Bound

基于 W–m 分支已冻结的 Stage 1–3A 审查。目标是评估并推进一篇独立于 TAES 的短文（优先按 IEEE Signal Processing Letters 的篇幅和贡献密度组织）。本计划不代表当前已经达到投稿成熟度。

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