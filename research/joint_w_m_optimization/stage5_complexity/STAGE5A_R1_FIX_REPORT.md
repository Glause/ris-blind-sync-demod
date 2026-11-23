# Stage 5A-R1 修复报告：精确 Sweep 复杂度实现修复与 Admissible Bound 数值认证完善

**分支** `research/joint-w-m-optimization` ｜ **基线 HEAD** `c97a841820d144b5daaea4bb07da7a6915d3ae01`
**性质** 仅修复 Stage 5A 审查提出的 P1×2 + P2×3。**不修改生产 GLRT/Phase Sweep/B1、不修改 Stage 4B 数据/协议/checkpoint、不重生成正式 H0/H1、不启动大规模 M=320 profiling、不启动正式检测实验、不进入 Stage 5B。**
**修改范围** 仅 `stage5_complexity/` 与 `tests/joint_w_m_optimization/test_stage5a.py`（+ 新增 `test_stage5a_r1.py`）。

---

## 1. P1-01 修复：真 O(B log B) 增量事件处理

**修复前缺陷**：`sweep_accel.py` 虽增量更新 (A,B)，但每个事件区间仍 `for j in range(B): if block_event[j]==boundary` 遍历全部 B 块查找翻转者 ⇒ 事件查找 O(B²)，总复杂度未达 O(B log B)。

**修复**：初始化建 `event_to_blocks: dict[Fraction→list[int]]`（O(B)）；每事件仅访问 `event_to_blocks[boundary]`；多块共享同一事件全部处理；零块与 a=±b（仅 t=0）不产生正事件；t=0 退化按参考 psi_c(0) 处理；全程 Fraction 精确。每块至多翻转一次 ⇒ 增量更新总 O(B)。总 **O(B log B)**（事件 O(B)+排序 O(B log B)+初始系数 O(B)+更新 O(B)+候选 O(B)）。

**访问次数验证（不只看代码结构）**：新增 `stats` 计数（n_blocks/n_events/n_block_visits/n_intervals/n_intervals_skipped/n_candidates_evaluated）。实测 `complexity_scaling`：

| B | n_events | n_block_visits | visits/B | 加速比 |
|---|---|---|---|---|
| 16 | 16 | 16 | 1.0 | 2.1× |
| 32 | 32 | 32 | 1.0 | 7.2× |
| 64 | 64 | 64 | 1.0 | 12.4× |
| 128 | 128 | 128 | 1.0 | 23.4× |
| 256 | 256 | 256 | 1.0 | 35.2× |

`n_block_visits==B` 恒定（线性，非二次），加速比随 B 增长符合 O(B²)→O(B log B)。**B=64 计时保留但仅作小规模参考，非 M=320 实测，不替代计数验证。**

**keep_candidates 语义澄清**：`inner_prune=True` 时返回**实际评估**候选（被剪区间不贡献），是参考完整审计轨迹的**子集**；`inner_prune=False` 时返回与参考 (t,value_sq) 多重集一致的**完整**轨迹（含 t0 候选）。测试验证子集/完整两种关系，避免误导性不一致。

**修复前后复杂度**：前 O(B²)（事件查找全扫描）；后 O(B log B)（事件映射）。j_star/symbols/n_tied 与参考 Fraction 级逐项相同（240 例 0 失配 + 退化/共享事件/并列专项）。

## 2. P1-02 修复：严格有理数向上包络

**修复前缺陷**：`bounds_lab.py` 用 `math.nextafter` 单次 ULP 补偿累计 float 运算，不能保证累计结果仍为严格上界。

**修复**：新增 `sqrt_upper(x)`（x=p/q≥0）：取 D=2^64，用 `math.isqrt` + 整数递增/递减校正求**最小整数 v 使 q·v² ≥ p·D²**，返回 `Fraction(v,D)`。则 `(v/D)² ≥ p/q` ⇒ `v/D ≥ sqrt(x)`，**全程整数/有理，无浮点进入证书**。x=0 返回精确 0。

**数学证明**：v 为满足 v²q ≥ pD² 的最小非负整数 ⇒ v²/D² ≥ p/q ⇒ (v/D)² ≥ x ⇒ v/D ≥ √x（非负）。isqrt(N//q) 给 ≤⌊√(N/q)⌋ 的起点，递增 loop 达最小 v，递减 loop 保最小性。∎

**应用**：`bound_sum_moduli` = (Σ_r sqrt_upper(a_r²+b_r²))²/E_x；`bound_groupwise` = (Σ_g sqrt_upper(s_g))²/E_x（s_g 为组内精确 Fraction 最优）；组间累加、最终平方、除 E_x 全为精确 Fraction。**admissibility U≥J* 在严格有理域比较（240 例 0 违反，无浮点容差）**。G=1 返回精确 J*；G=M 与 sum_moduli 精确相等（同包络）。

**三层区分**：数学 admissible（实数域不等式，已证）；float 近似（`bound_triangle`/`bound_component`，round-to-nearest，**非证书**，仅紧度研究）；严格向上包络可认证（`bound_sum_moduli`/`bound_groupwise`/`bound_triangle_certified`/`bound_component_certified`）。后两者对 float 输入另需契约 `err≥|c_float−c_exact|`（生产由 r13 correlation_error_bound 提供），该假设单独写明、由调用方验证。

**新 admissibility 测试**（test_stage5a_r1.py）：大量小数值项求和、极大/极小混合、近零组、大分子/大分母 Fraction、多组求和、G=1/G=M、全零块、60 位 decimal 高精度独立参考（env²≥x 精确 + 相对误差≤1e-4）、认证三角≤分量（精确有理）。

## 3. P2-01：C+A 组合复杂度统一模型

`C_total(M,G)=L·C_bound(M,G)+S(M,G)·C_sweep(M)`；C_sweep_orig=Θ(M²)、C_sweep_accel=Θ(M log M)；C_bound_sum=Θ(M)；C_bound_group_orig=Θ(M²/G)、**C_bound_group_accel=Θ(M log(M/G))**（组内用加速 sweep 后重新核算，非 O(M²/G)）。四组合见 UPPER_BOUND_ANALYSIS.md §5。**不能将 6× 与 1.5–2× 相乘**；常数/Fraction 位数/组间开销未入代理模型，M=320 真实常数需 Stage 5B 实测。

## 4. P2-02：H0/H1 分组对照重设计 + 诚实结论

新对照（verify_small.json groupwise_control）：多组独立窗（n_sets=2）、M=8/16/32、G=2/4、Rayleigh 幅/均匀相（H0-like）+ 相干（H1-like）、每窗精确 J*、U_sum 与 U_G、U/J* 分布（mean/p90）、**相同序贯访问规则**、实际精确解窗数 S、分组界成本（group_sweep_calls + 四组合代理成本）。

**结果**：groupwise 更紧（U/J* 1.02–1.07 vs sum 1.12–1.18）且减 S（如 M=32 h0 set0：S_sum=14→S_g2=1），**但四组合净收益均为负**（界成本 outweigh；例 M=32 h0：accel+orig=5440 vs accel+group(G2)=12960）。合成 H0 的 S/L 本就小，不反映生产 M=320 的 0.9。**故 Groupwise 的 H0 1.5–2× 预测不获支持 → 标 UNKNOWN，降为可选/条件方案**；主杠杆为 C（加速 sweep+原界）。合成剪枝率**不是**正式 M=320 虚警性能证据。

## 5. P2-03：报告一致性更新

已更新 STAGE5A_MATHEMATICAL_ANALYSIS / UPPER_BOUND_ANALYSIS / EXACT_PHASE_SWEEP_ACCELERATION / CANDIDATE_COMPARISON / STAGE5_RESEARCH_PLAN：O(B log B) 与代码+计数一致；groupwise 数值认证为严格有理；C+A 成本模型统一；实测与理论外推分开；B=64 不写成 M=320 实测；小规模 H0 合成不写成正式虚警证据。

## 6. 自动化测试结果

- `test_stage5a.py`（26，含修订的 groupwise 端点/ admissibility 断言）+ `test_stage5a_r1.py`（12：事件映射/共享事件/零块/a=±b/计数线性 scaling/keep_candidates 子集与完整轨迹/sqrt_upper 精确支配与高精度参考/极端幅值 admissibility/认证模界有序）= **38 项通过**。
- 全量回归 `tests/joint_w_m_optimization`：**6815 passed / 0 failed**（6803 + 12 新增）。
- verify_small：sweep 等价 240/0；complexity scaling visits/B=1.0；sqrt_upper 67/0；admissibility 240/0（有理域）；modulus 认证有序 True。

## 7. 当前候选最终排序

1. **C1+C2(+C3)** 加速 sweep（真 O(B log B)，零认证风险）— 第一优先，Stage 5B 首选。
2. **A1** 三角模/精确E_x/严格有理包络 — 免费+认证严谨，随 C 采纳。
3. **A2 分组松弛** — 降为**可选/条件**（净收益负/UNKNOWN）。
4. E1/B1/E2 — 第二优先辅助。
5. D2/E3 — 第三优先仅研究。
6. 淘汰 D1（改 T）、B2（=A）。

## 8. 是否具备进入 Stage 5B 的条件

**具备（针对 C）**：C 的数学等价性已 Fraction 级穷举验证、复杂度已计数验证、不改变 T 与认证链；可提交作者批准后在 Stage 5B 将 C 落入生产求解器（须另走批准流程）。**A2 不具备无条件进入条件**（净收益 UNKNOWN，需先证明受益 regime）。**M=320 大样本标定可行性仍 UNKNOWN**，需 Stage 5B 实测与协议突破。本轮不自行启动 Stage 5B。

**本轮到此停止，等待作者与 ChatGPT 独立 Review。**