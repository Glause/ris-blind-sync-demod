# W–m 数学成果向 TAES 的有限借鉴审查（修订版）

修订日期：2026-11-17  
目标分支：`refactor/taes-paper-and-cleanup`  
修订基线：`393d5544e1e874dec0b7b5cbc5e8ffab58ef33a5`  
被修订的旧计划：`83003da`（本文件此前版本）

> 本版本明确撤销“TAES 必须实现 B1 Safe Branch-and-Bound”的安排。本文只规定可借鉴的数学内容和有限诊断任务，不改变 TAES 已锁定的方法、数据、结果或论文主张。

## 0. 核心决策

### 0.1 TAES 不实现 B1 Safe Branch-and-Bound

**当前 TAES 研究线不实现 B1，不把 B1 纳入 Proposed、基线、消融或论文附录。除非作者以后单独明确批准，不得自行重新启动该任务。**

理由：

1. B1 只用于加速 `alpha=0` 的全窗口离散 Profile-ML；它不加速 TAES 当前 `alpha=6` 的 LS-EXPP-I 正则化子问题，也不改善现有局部候选搜索。
2. B1 的剪枝收益必须通过计算所有合法窗口的相关向量和上界后才能获得；它减少的是精确 QPSK Phase Sweep 调用次数，并不消除全窗口相关计算。
3. TAES 的当前实验已经包含 Proposed、Full-delay EXPP-I、Full-delay AM-DP 和 Joint Discrete GA 等比较。新增 B1 会引入另一套目标函数和浮点安全审查，当前没有证据表明它能解决 TAES 论文中的关键问题。
4. W–m 分支在分段变量 `B` 下取得的 B1 加速比，不可外推到 TAES 的 samplewise `B=M` 模型。

### 0.2 Exact Profile-ML 与 Phase Sweep 仅作为有条件的诊断参考

完整记录 Profile-ML 和 Exact QPSK Phase Sweep 的数学推导可以借鉴，但它们不是 TAES Proposed 的组成部分。

是否实现一个 samplewise Full-window Exact-ML 诊断基线，必须先经过小规模正确性验证和 validation-only 计算 profiling。不得把它自动升级为大规模正式实验或论文必备基线。

原因是 TAES Proposed 使用 `alpha=6` 的正则化目标，而 Exact-ML 使用 `alpha=0` 的未正则化似然。二者不是同一目标下的两个求解器。Exact-ML 可以作为不同统计目标下的参考，但不能被称为 Proposed 的全局最优解，也不能作为 Proposed 的同目标性能上界。

## 1. 严格保持 TAES 物理模型

TAES 模型保持为：

```
y = g P_k X m + w,       m ∈ Q^M,
Q = {1, j, -1, -j}.
```

其中 `m` 是长度为 `M` 的 samplewise QPSK 序列。不得引入已知分段数、固定段长、已知段边界或 W–m 的分段展开矩阵作为 TAES 先验。

禁止：

- 固定 `B=16`、`B=32` 或其他调制段数；
- 将 W–m 的 `B=16/32` 结果、剪枝比例或加速比复制到 TAES；
- 把 TAES 模型改成 `m=Sb`；
- 修改原始仿真器、数据生成过程或已冻结的实验协议；
- 将 `alpha=0` 的 Exact-ML 与 `alpha=6` 的 Proposed 混称为同目标对照。

## 2. 可借鉴的数学推导

### 2.1 完整记录 Profile Likelihood

定义候选窗口：

```
y_k = P_k^H y
c_k = X^H P_k^H y = X^H y_k
E_x = x^H x.
```

注意：`P_k^H y` 已经是长度为 (M) 的候选窗口，不能再次对它应用 (P_k^H)。

在 `|x_i|=1`、`m_i ∈ Q` 时：

```
||X m||^2 = E_x = M.
```

对固定 (k,m)，复增益的精确最小二乘解为：

```
g_hat(k,m) = m^H c_k / E_x.
```

消去复增益后，完整记录残差为：

```
||y||^2 - |m^H c_k|^2 / E_x.
```

因此定义解释能量：

```
J_k(m) = |m^H c_k|^2 / E_x,
J_k* = max_{m in Q^M} J_k(m).
```

`||y||^2` 对所有合法时延相同，可以从时延排序中消去。

正实增益 `g >= 0` 必须单独处理：

```
g_hat+(k,m) = [Re(m^H c_k)]_+ / E_x
J_k+(m) = [Re(m^H c_k)]_+^2 / E_x.
```

### 2.2 Exact QPSK Phase Sweep

复增益下，固定窗口的离散子问题为：

```
max_{m in Q^M} |m^H c_k|.
```

可借鉴 W–m 分支的有限事件相位搜索：

```
psi(phi) = sum_i max(
    |Re(exp(-j phi) c_i)|,
    |Im(exp(-j phi) c_i)|
).
```

利用 QPSK 四重旋转对称性，只需搜索长度为 `π/2` 的区间。每个非零分量的切换事件满足：

```
phi = arg(c_i) - pi/4  (mod pi/2).
```

排序事件后，在每个区间检查端点和区间内驻点。必须处理零分量、重复事件、退化区间和并列最大值。

正实增益下，内层问题逐坐标可分：

```
max_{m_i in Q} Re(conj(m_i) c_i)
    = max(|Re(c_i)|, |Im(c_i)|).
```

因此正实增益版本不需要公共相位 Phase Sweep。

## 3. 有条件的 TAES 诊断任务

只有作者确认需要一个 `alpha=0` 参考基线后，才执行完整规模诊断。Codex 本轮先完成以下有限任务，不得自行扩展。

### Stage A：数学和小尺寸正确性

1. 独立核对 `X`、`P_k` 的维度、共轭转置方向和完整记录常数项。
2. 在 `M=1,...,8` 上，对复增益 Phase Sweep 与 `4^M` 穷举逐实例比较。
3. 对正实增益闭式解与 `4^M` 穷举逐实例比较。
4. 验证全局 QPSK 旋转等价、零相关分量和并列最优解。
5. 所有测试放在独立的研究测试目录，不修改默认接收机。

### Stage B：Validation-only 全窗口 profiling

仅当 Stage A 通过后，才在独立 validation 记录上评估：

- `M=160` 和 `M=320`；
- 复增益与正实增益分开；
- 全部合法时延 `L=N-M+1`；
- Full-window Exact-ML + Exact Phase Sweep，不使用 B1、不进行任何上界剪枝；
- 记录相关计算、Phase Sweep、总运行时间和峰值内存；
- 与现有 Proposed 和 Full-delay EXPP-I 的运行成本作描述性比较。

不得在已有测试集上选择参数、挑选有利结果或把旧测试集重新称为未见确认集。若 validation profiling 显示完整扫描成本过高，或该 `alpha=0` 参考不能提供有意义的科学解释，应停止，不启动正式大规模实验。

### Stage C：是否开展正式实验

只有同时满足以下条件，才向作者提出新实验方案：

1. 小尺寸穷举全部通过；
2. `M=320` 全窗口扫描在实际硬件上具有可接受的成本；
3. 该参考能回答明确的科学问题，例如正则化对离散序列恢复的作用；
4. 能清楚解释它与 `alpha=6` Proposed 的目标差异；
5. 使用经过审计、预先冻结的新测试 seed 和独立结果目录。

本文件本身不授权 Codex 直接启动 Stage C。完成 Stage A/B 后必须停止并提交报告，等待作者 Review。

## 4. 与 TAES 现有主方法的边界

以下内容保持冻结：

- Proposed Mathematical Receiver；
- `alpha=6` 的 LS-EXPP-I 正则化调制恢复；
- 已锁定的候选生成、Top-K 筛选、候选评分和外层更新；
- CNN 训练与 checkpoint；
- 已完成的 TAES campaign、逐记录结果、图表和统计；
- 论文现有方法、主结果和结论。

不得为 Exact-ML 诊断重写默认 `solve_joint`、改变 `TAES_FINAL_PRESET` 或 `A2_FINAL_PRESET`，不得覆盖已有结果。

## 5. 明确禁止的工作

本 TAES 计划不包含：

- B1 Safe Branch-and-Bound；
- B2/B3/B4 上界剪枝；
- 任何按上界排序、剪枝或早停的 Exact-ML 实现；
- Joint W–m MM、软窗口矩阵优化或未知分段边界估计；
- 将 `alpha=0` Exact-ML 的全局最优性转移到 `alpha=6` Proposed；
- 直接将 SPL 的结果表、图、运行时间或加速比写入 TAES。

**如果未来 Full-window Exact-ML profiling 显示 Phase Sweep 确实成为不可接受的瓶颈，也不能自行补做 B1；必须先向作者报告，由作者决定是否另行批准。**

## 6. 分支保护与交付

所有新增诊断代码、测试和报告只允许放在：

```
research/taes_baseline_redesign/
reports/taes_exact_ml_diagnostic/
```

不得修改：

- `main`；
- `research/expp-i-ii-window-search`；
- `research/joint-w-m-optimization)；
- 已有论文 PDF、原始数据、checkpoint 和冻结结果。

Codex 本轮交付：

1. 公式与当前 TAES 实现的逐项核对；
2. (M=1ldots8) 穷举正确性报告；
3. 若 Stage A 通过，validation-only 全窗口 profiling；
4. 是否值得继续 Exact-ML 诊断的建议；
5. 明确确认没有实现 B1、没有修改 Proposed、没有覆盖任何既有结果。

完成后停止，等待作者 Review。
