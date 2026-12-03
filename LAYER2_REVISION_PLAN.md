---
title: 论文改写方案（Layer-2 集成）
subtitle: 章节拆分、改动范围、新增内容
---

# 改写计划总览

**变更原因：** 从二次变分惩罚 α‖Dm‖² 换成Potts跳变惩罚 β·#{jumps}，并配套改写内层求解器（EXPP → 精确 Viterbi）和理论支撑。

**修改深度级别：**
- 🟢 轻微改动（符号/细节）
- 🟡 中度改动（段落重写/新增小节）
- 🔴 重度改动（整节替换/实验重跑）

---

## 第 1 节：INTRODUCTION

**现状问题清单（评审提出）**
- `:42` 作者栏 vs `:48` 通讯作者不一致
- 标题"Ambient Backscatter"与模型不符（仅有反射、无直射）
- 相关工作缺 GNSS 弱信号捕获（半相干积分）和 Raheli per-survivor processing

**改动方案**

| 部分 | 级别 | 计划 |
|---|---|---|
| **1.2 相关工作** | 🟡 | 加两段：①GNSS 弱信号捕获的半相干积分与 STCI 的关系；②Raheli/Mengali-D'Andrea 的联合同步符号检测文献。改标题"Ambient Backscatter"→"RIS-Modulated LFM Echoes"或在引言中论证定位 |
| **1.3 主要贡献** | 🟡 | ①贡献 1 改为"Potts 马尔可夫切换先验的联合优化"（替代现有的 convex-hull relaxation）；②贡献 2 改为"精确 Viterbi 求解器，收敛性和计算复杂度分析"；③贡献 3 保留或扩展为"HMM 边缘似然为对照（扩展）" |

**新增**
- 在贡献末尾加一行："Supplementary: 第 7 节展示 HMM 边缘似然估计器作为严格上界的性能对比" 

---

## 第 2 节：PHYSICAL SIGNAL MODEL AND BILEVEL PROBLEM FORMULATION

**现状问题清单**
- `:325`、`:327` sinc 自变量写错（B/f_s vs B/(2f_s)）
- `:30` 式涉及的"N_dof 被 margin 主导"是启发式，不可能预测绝对门限
- `:838` "2–3 dB 平移"表述不严谨

**改动方案**

| 部分 | 级别 | 计划 |
|---|---|---|
| **2.2 正则化联合目标** | 🔴 | 完全替换 eq. (11)：<br/> 旧：`(α/2)‖Dm‖²`<br/> 新：`β·#{i: m_i ≠ m_{i-1}}`<br/> 加说明："β 由 RIS 保持时间推导；see eq. (12)" |
| **新增 2.2.1 小节** | 🟡 | "Potts 先验与保持时间" 推导 β = ln(3(1−p)/p)，其中 p = 0.75/T_hold；示例表格 |
| **Prop. 1（无噪声可辨性）** | 🟢 | `:221`–`:223` 改："when α > 0" → "when β > 0 (Potts prior)"；条件表述相同，只改参数名 |
| **Prop. 2（噪声成对边界）** | 🟡 | 下调表述强度：删 "yielding the threshold" 和 "predicts the onset around −4 dB"；改为"provides insight into the low-SNR regime" 并加说明这是固定假设下的界，实际门限还受过拟合影响 |
| **门限标度式 (30)** | 🟡 | ①修正 sinc 自变量为 B/(2f_s)（统一记号）；②改"3 dB"为"predicted 2–3 dB"；③加脚注：union bound 推导见扩展 A 节 |
| **新增 Appendix A** | 🟡 | "门限的 union bound 分析"：分段恒定序列数 C(M,T)，推导 γ_min ∝ T·log(3eM/T) / (M(1−\|ρ\|)) |

**代码调整**
- 在论文 Mathematica/Python 代码中更新 sinc 计算
- 补 β 推导的一个小脚本

---

## 第 3 节：FIXED-DELAY DEMODULATION VIA EXTREME-POINT RELAXATION

**现状问题清单**
- 松弛的必要性没有论证（AM-DP 和 Viterbi 给出更优结果）
- Prop. 3 和下降界都是标准结论
- S_reg 的尺度偏差可以消掉

**改动方案**

| 部分 | 级别 | 计划 |
|---|---|---|
| **3.1 整节标题** | 🟡 | 改为"FIXED-DELAY DEMODULATION: VITERBI VIA POTTS PRIOR"或"VIA DISCRETE DYNAMIC PROGRAMMING" |
| **删除 3.1（极点惩罚）** | 🔴 | 删 eq. (8)–(16) 的 convex-hull relaxation 完整段落；保留极点概念作为"离散基础"的说明 |
| **新增 3.1（Potts 先验和状态转移）** | 🟡 | ①定义状态转移成本矩阵 T[i,j]；②说明为何对称（相反跳变代价相同，符合 QPSK 对称性） |
| **新增 3.1.1（Viterbi 求解器）** | 🟡 | 伪代码改为标准 Viterbi 递推；证明复杂度 O(4M)（每步 16 次比较）；单调收敛性（下降不严格，因为初值影响） |
| **删除 Prop. 3** | 🟢 | 删"Sufficient condition for discrete global minimizers"，改为一行说明："DP 保证全局最优 (finite alphabet, acyclic DAG)" |
| **改 3.2 标题** | 🟡 | 改为"AM-Viterbi Solver and Convergence"或"Alternating LS Gain & Viterbi"（ALVA） |
| **改 3.2 内容** | 🟡 | ①把"homotopy alternating solver"改成"block-coordinate descent"；②删 homotopy 参数表（这是 EXPP 特有的）；③改为：固定 g 时 Viterbi 给全局最优，固定 m 时 LS 给最优 g，交替进行单调下降 |
| **改 eq. (18) 下的文字** | 🟢 | 删"hard quantization"的 eq. (25)；因为 Viterbi 输出已是硬 Q^M |
| **改 3.3（Full-Delay 参照）** | 🟢 | 改为"Exhaustive Full-Delay Reference (Full-Viterbi)"；说明它用相同 Potts 先验遍历所有 L 个时延 |
| **删除下降界分析** | 🟢 | 删 eq. (28) 的"Fixed-parameter descent guarantee"段落（EXPP 特有，Viterbi 不需要） |

---

## 第 4 节：PHYSICS-GUIDED GENERALIZED ALTERNATING SEARCH

**现状问题清单**
- 局部搜索的框架有效，但和 Viterbi 耦合的参数（K, H）需要重新调试
- S_reg 的三种替代方案在 Viterbi 下也需要对比

**改动方案**

| 部分 | 级别 | 计划 |
|---|---|---|
| **4.1 STCI 初始化** | 🟢 | 保留 eq. (36)；加一行："W = ⌊M/50⌋ 的选择与 Potts 先验的保持时间假设一致" |
| **4.2 本地候选筛选** | 🟡 | eq. (37)–(39) 改用"与当前 ALVA 迭代相关的 m_cur"；说明 S_fast 在 Viterbi 下仍然有效（因为 m_cur 仍是连续逼近） |
| **4.3 排序准则** | 🟡 | eq. (40)（refined score）改为：<br/> S_reg(k) = \|c_k\|²/(2d_k) − β·n_jumps(m_k) <br/> 解释：数据项保留 profiled 形式，惩罚项换成跳变计数 |
| **改Algorithm 1** | 🟡 | ①第 7 行"initialize m_c via fourth-power"保留；②第 8-16 行的 EXPP 循环改为一次 ALVA 调用（固定 2 轮 AM）；③删 homotopy 参数相关行 |
| **4.4 复杂度对比** | 🟡 | 重新计算 eq. (43) 的总复杂度：<br/> O(NM + A[LM + L + HM + KO(4M)]) <br/> 相比全遍历 O(LI_O I_L M) 的改进倍数会变大（Viterbi 比 EXPP 快） |

---

## 第 5 节：OPTIONAL CNN-BASED RESIDUAL DELAY CORRECTION

**现状问题清单**
- CNN 部分对结构的割裂
- 相位不变性通过数据增强实现，可考虑结构方案

**改动方案**

| 部分 | 级别 | 计划 |
|---|---|---|
| **整体** | 🟡 | 保留结构，但下调优先级：改为"可选的 CNN 细化"小节；gain 仅 2–3 个百分点，新方法的改进已足够 |
| **5.2 相位鲁棒性** | 🟡 | 加一段说明：Viterbi 对于增益相位的不变性来自"相位只影响 LS gain 计算"，故 EM 更新会自动学习；相比 EXPP 更鲁棒 |
| **结论** | 🟢 | 改为："CNN 可进一步压低 −6 dB 的漏检率（见 Table X）；对 −4 dB 及以上的收益有限" |

---

## 第 6 节：EXPERIMENTAL RESULTS

**现状问题清单**
- 缺"已知 m 时的时延估计"和"真时延对齐时的解调"下界
- 正实增益条件不现实，主结论应基于随机相位
- 指标与应用对不上（采样级准确率 vs 符号级 BER 或雷达 PSL）
- SNR 定义不清（逐采样 vs 积分）
- GA 基线较弱
- Viterbi 与 EXPP 的对比缺失

**改动方案**

| 部分 | 级别 | 计划 |
|---|---|---|
| **6.1 仿真设置** | 🟡 | ①补充积分 SNR 的换算关系（−4 dB 逐采样 ≈ 21 dB 积分）；②改为主要报告随机相位条件；③加脚注说明分数时延的上取整假设 |
| **基线方法表** | 🟡 | ①删 GA（稻草人）或改为"参考实现"；②加"Viterbi with Quadratic Prior (α=6)"和"Viterbi with Potts Prior (β=4.3)"作为内层改动的直接对比；③保留"Full-Delay Viterbi"作为 oracle |
| **下界参考线** | 🟡 | 两条新的曲线：①"已知真 m，仅估计 k"（delay ML）；②"已知真 k，估计 m"（aligned demodulation）；见 Fig. X |
| **主表改写** | 🔴 | Table 1（原 `tab:paired_main`）：<br/> - 删 GA 一行<br/> - 加"Viterbi + Potts"一行<br/> - 把"Full-delay EXPP-I"改为"Full-delay Viterbi"<br/> - 新方法改名"Proposed Viterbi Search"<br/> - 所有数字需重跑（full campaign） |
| **6.2 整体性能** | 🟡 | 重新描述（改从 EXPP 到 Viterbi 的过程）；突出：①Potts 先验在 −4 dB 下从 44% 升到 75% 命中率；②耗时不增加反而略减 |
| **6.3 消融实验** | 🟡 | ①"Extreme-point penalty" 改为"Prior comparison: Potts vs Quadratic"（对比两种惩罚）；②"Number of retained candidates K"保留（对新方法仍有效）；③"Search radius H"保留 |
| **新增消融** | 🟡 | Viterbi 初始化方案对比：pure magnitude vs 4-phase grid vs EXPP warm-start |
| **新增** Table | 🟡 | "β 敏感性"表格：显示不同 T_hold 下最优 β 的位置 |
| **6.4 保持时间实验** | 🟡 | 改标题为"Potts Prior Consistency Across State Holding Time"；重跑数据用 Viterbi；改结论为"Potts 先验自动适应 T_hold，无需重新调参" |
| **CNN 部分** | 🟢 | 下调篇幅；改为"Optional CNN-based residual correction achieves X% gain at −6 dB; benefits diminish at higher SNR" |
| **正实 vs 随机相位** | 🟢 | 仅报告随机相位主表；正实结果移到附录或脚注 |

---

## 第 7 节：CONCLUSION & FUTURE WORK

**改动**

| 部分 | 级别 | 计划 |
|---|---|---|
| **总结** | 🟡 | ①改为"利用 Potts 马尔可夫切换先验的联合优化"；②改数字为新方法的结果（待重跑确认）；③保留 Viterbi 求解的 O(4M) 复杂度优势 |
| **未来工作** | 🟡 | 加一行："扩展 7 节展示 HMM 边缘似然为更严格的统计推断方案，对 −4 dB 附近的漏检率进一步改进" |

---

## 新增附录

| 编号 | 标题 | 级别 | 内容 |
|---|---|---|---|
| **Appendix A** | Threshold Scaling via Union Bound | 🟡 | 对 Prop. 2 的加强：分段恒定序列数上界，推导 γ_min 的正确标度公式 |
| **Appendix B** | Markov-Switching Prior Derivation | 🟢 | 从 RIS 更新过程推导 β 参数的完整推导 |
| **Appendix C** | Viterbi DP Recurrence | 🟢 | 伪代码和收敛性说明 |
| **Appendix D** | HMM-based Marginal Likelihood Receiver | 🟡 | 第 3 层的完整描述（前向-后向算法、EM、MPM）；作为统计推断的对照 |

---

## 变动汇总

| 章节 | 改动数 | 重度改 | 中度改 | 轻微改 |
|---|---|---|---|---|
| 1 相关工作 | 2 | 0 | 1 | 1 |
| 2 信号模型 | 5 | 0 | 4 | 1 |
| 3 固定时延求解 | 8 | 1 | 5 | 2 |
| 4 搜索框架 | 5 | 0 | 4 | 1 |
| 5 CNN 部分 | 3 | 0 | 2 | 1 |
| 6 实验 | 12 | 1 | 7 | 4 |
| 7 结论 | 3 | 0 | 2 | 1 |
| **新增** | 4 | 0 | 2 | 2 |
| **总计** | **42** | **2** | **27** | **13** |

**时间估计：**
- 文字改写 + 伪代码更新：4–5 小时
- 锁定测试集完整重跑（4 SNR × 2 gain cond × 200 record × 3 方法）：4–6 小时
- 图表重生成和排版：1–2 小时
- **总计：9–13 小时**

---

## 决策清单

需要你在启动改写前确认：

1. ☐ 是否同意 Potts 先验替代二次变分？
2. ☐ 是否删除 EXPP 相关的理论部分（Prop. 3、下降界等）？
3. ☐ 附录 D（HMM 边缘似然）是否纳入主论文还是作为技术报告？
4. ☐ 正实增益条件是否只保留在附录？
5. ☐ GA 基线是否完全删除？
6. ☐ CNN 部分是否下调到可选/附录？
7. ☐ 一旦开发集验证完毕，是否批准在锁定测试集上重跑（无法回头）？
