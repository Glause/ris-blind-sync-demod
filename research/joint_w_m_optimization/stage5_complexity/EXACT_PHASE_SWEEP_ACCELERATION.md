# 方向 C：Exact QPSK Phase Sweep 的数学等价加速

目标：降低单窗 sweep 成本（M=320 占 ~99%、~1.5–1.9 s/窗），**保持精确结果与认证**。代码 `sweep_accel.py`（独立研究实现，不修改生产 `stage3b_r1_2/exact_phase_sweep.py`）。验证：240 例（M=1–8，含 4^B 穷举 oracle）**0 失配**；B=64 计时 ~6.9×。

严格区分三类：**(i) 数学等价精确重写**（本轮采纳）；**(ii) 仅数值精度内近似等价**（不采纳进认证）；**(iii) 启发式候选筛选**（只能作排序/预筛，须精确兜底，见方向 B）。

---

## 1. 可复用中间量与增量区间系数（主杠杆，O(B²)→O(B log B)）

**观察**：参考 sweep 对每个区间 i 调用 `_interval_coeffs` 从头 O(B) 累加 (A,B)，共 B+1 区间 ⇒ O(B²)。但相邻区间仅被**一个事件 t_e** 分隔，且只有事件等于 t_e 的块在该点改变分支/符号；其余块贡献不变。

**R1 修复（P1-01，真 O(B log B)）**：Stage 5A 初版虽增量更新系数，但**每个事件仍遍历全部 B 块**查找翻转者（`for j in range(B): if block_event[j]==boundary`），事件查找仍 O(B²)。R1 改为初始化建 `event_to_blocks: dict[event→[block indices]]`（O(B)），每事件**只访问自己的块**；多块共享同一事件全处理；零块/a=±b 不产生正事件；t=0 退化按参考（psi_c(0)）处理。每块至多翻转一次 ⇒ 全部增量更新 O(B)。总 **O(B log B)**（事件 O(B)+排序 O(B log B)+初始系数 O(B)+更新 O(B)+候选 O(B)）。

**定理 1.1（增量系数精确等价）** 设区间 i 的系数 (A_i,B_i) 由 probe t_i 读出。区间 i+1 与 i 共享边界 t_e=events[i]。对事件恰为 t_e 的块 j，其贡献从 `contrib(branch_j(t_i))` 变为 `contrib(branch_j(t_{i+1}))`；其余块贡献相同。故
`(A_{i+1},B_{i+1}) = (A_i,B_i) + Σ_{j: event_j=t_e} [contrib_new − contrib_old]`，
与从头重算**完全相等**（同一有理算术）。每块在整个扫描中至多翻转一次 ⇒ 总更新 O(B)；事件 O(B)、排序 O(B log B)、候选 O(B) ⇒ **总 O(B log B)**。
*证明*：ψ 在区间内为 (A+Bt)/√(1+t²)，A,B 为各块贡献之和；跨 t_e 仅事件块分支变（|R|=|I| 处 R↔I 或符号翻转），非事件块在 t_e 两侧分支/符号不变（docstring 已证区间内符号恒定）。故差分和=重算。归纳得所有区间系数相等 ⇒ 所有候选值相等 ⇒ J* 相等。∎

**实现要点**：初始 (A_0,B_0) 全量 O(B) 一次；`event_to_blocks` 记录每块正事件；逐区间仅对 `event_to_blocks[boundary]` 用 `_branch(old_probe)/_branch(new_probe)` 算差分。

**Profiling 计数验证（不只看代码结构）**：`exact_sweep_accelerated(..., stats={})` 返回 `n_block_visits`（全部事件的翻转块访问总数）、`n_events`、`n_intervals`、`n_intervals_skipped`、`n_candidates_evaluated`。实测（verify_small.json complexity_scaling）：B=16/32/64/128/256 时 `n_block_visits == B`（visits/B=1.0 恒定，**线性而非二次**），`n_events≤B`；加速比随 B 增长 **2.1×@16 → 7.2×@32 → 12.4×@64 → 23.4×@128 → 35.2×@256**，符合 O(B²)→O(B log B)。**B=64 计时保留但仅作小规模参考，不是 M=320 实测，也不能替代复杂度计数验证。**

**keep_candidates 语义（R1 澄清）**：`inner_prune=True` 时返回的候选列表仅含**实际评估**的候选（被剪区间不贡献），是参考完整审计轨迹的**子集**（j_star/symbols/n_tied 仍相同）；若需与参考一致的**完整**轨迹，用 `inner_prune=False`（此时 (t,value_sq) 多重集与参考逐一对应，含 t0 候选）。不得把剪枝后的列表与参考完整轨迹当作同一对象比较。

## 2. 区间内 Cauchy-Schwarz 安全剪枝（次杠杆，精确）

**定理 2.1（内剪枝不改变最大值与 tie-break）** 区间内 `ψ(t)²=(A+Bt)²/(1+t²) ≤ A²+B²`（Cauchy-Schwarz：`(A+Bt)² ≤ (A²+B²)(1+t²)`）。若 `A²+B² < best_sq`（**严格**），则该区间所有候选 ≤ A²+B² < best_sq，不可能改进 incumbent，可跳过。严格不等号必需：`A²+B² == best_sq` 的区间仍可能在更小 t 取到 max，须评估以保留参考的"最小 t"tie-break（从而 symbols 一致）。
*证明*：Cauchy-Schwarz 给上界；best_sq 单调不减，故被跳过区间永远无法超过最终 max；等值区间不跳 ⇒ tie-break 保留 ⇒ J*、symbols、n_tied 全同。∎

**效果**：噪声下多数区间 envelope 低于 incumbent ⇒ 大量跳过；与增量系数叠加。验证 240 例含并列/零块/|R|=|I| 全等价。

## 3. 减少重复有理运算 / 向量化 / dyadic 整数算术（讨论）

- **dyadic 整数化**：输入 dyadic（binary64 提升），所有 a,b,t,A,B 为 dyadic 有理，可表为 `int / 2^s`。用公共尺度 2^s 的**整数**（numpy int64/object 或 Python int）替代 Fraction 可大幅降常数（Fraction 的 gcd/约分是主常数）。数学等价（同值），但需管理位宽增长（事件 t 的分母乘积）；s 需动态提升防溢出。**属精确重写**，值得 Stage 5B 实现；本轮仅论证。
- **向量化**：区间候选评估可向量化 over 区间（numpy），但精确性要求整数/有理而非 float；用 object-int 数组向量化可行但收益受 Python 对象开销限制。增量系数已去掉 O(B²) 主项，向量化为次要常数优化。
- **等价类/对称**：ψ 以 π/2 为周期、QPSK gauge 四重对称已用于把域缩到 [0,π/2)；零块贡献恒 0 可剔除（缩小 B）；共轭/反序对称不减少一般输入的事件数。**候选约简**：驻点仅 A>0 且在区间内才评估（已有）；事件去重（已有）。进一步约简须证明不丢 max（内剪枝即一例）。
- **窗口间共享**：samplewise c_{k,r}=conj(x_r)y_{k+r} 为单乘积，相邻窗共享 y 样本但 x 索引固定 ⇒ c 无简单平移复用；相关可用 FFT 加速**float 界**（方向 A/B 的预筛），但**精确 c 仍需逐乘积有理**，FFT 不能用于认证内层。故窗口间共享主要利好预筛而非精确 sweep。

## 4. 复杂度与预计加速

参考 O(B²) 有理；加速 O(B log B) + 内剪枝（R1 事件映射后为真 O(B log B)，计数验证）。实测加速比随 B：2.1×@16、7.2×@32、12.4×@64、23.4×@128、35.2×@256（verify_small.json）。**B=320 的加速比为理论外推（~B/log B 主项），非实测**（本轮不允许大规模 profiling）。**不得与分组界的“1.5–2×”相乘**——R1 对照显示分组界净收益为负/UNKNOWN（见 UPPER_BOUND §5），故组合加速以 **C 单独**为准。**不改变 J*、不改变认证。**

## 5. 数值稳定性 / 适用条件 / 失败情况

- 稳定性：全程精确有理，无 float 容差；增量差分与重算同值，无累积误差。dyadic 整数化需防位宽溢出（动态尺度）。
- 适用：任意 B（含 320）、任意 dyadic c；零块/并列/边界已验证。
- 失败情况：若事件密集重合（大量块同事件）增量更新仍 O(B)/边界但总 O(B) 不变；内剪枝在信号相干时跳过少（但此时解窗本就少）。无认证失败模式（值恒等）。
- **不采纳**：float 近似 sweep、丢弃事件/候选的启发式（会丢 max，破坏认证）。

## 6. 验证结论

240 例 M=1–8（噪声/信号/零块/实轴/虚轴/|R|=|I| 并列/抵消/单块）加速==参考==4^B 穷举（M≤6），j_star(Fraction)、symbols、n_tied 全同，0 失配。R1 增补：事件映射/共享事件/零块/a=±b 的计数与等价测试、`n_block_visits` 线性 scaling 测试、keep_candidates 子集/完整轨迹测试（test_stage5a_r1.py）。**满足“与现 Exact Phase Sweep 小规模穷举对照”要求，C 为第一优先 Stage 5B 实现候选；分组界降为可选。**