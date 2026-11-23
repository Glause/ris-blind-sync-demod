# Stage 5A 研究计划：M=320 精确 GLRT 计算复杂度分析与认证加速方案设计

**分支** `research/joint-w-m-optimization` ｜ **基线 HEAD** `fe61915cb714790203b73c3a0cb7c0cd3e890842`
**性质** 数学研究 + 方案论证 + 小规模验证。**不实现生产加速算法、不修改正式求解器、不重跑正式实验、不启动大规模 M=320 profiling。**

---

## 1. 目标与范围

对当前 M=320 精确 GLRT 的计算瓶颈做**数学层面**的根因分析，设计**保持全局最优性认证**的加速候选方案，给出完整推导、定理/证明、复杂度、数值稳定性、适用条件、失败情况，并以 M=1–8 小规模穷举/随机对照验证。最终按数学可行性、预计加速比、实现难度、认证风险排序，供作者决定是否进入 Stage 5B 实现。

冻结的瓶颈证据（Stage 4B-R1，只读引用，不修改）：
- H0 噪声：B1 剪枝率 **10.3%**（解 2584/2881 窗），~76 min/条；
- H1 有信号：剪枝 **94.3–98.6%**，1–5 min/条；
- Exact QPSK Phase Sweep 占 **~99%** 运行时间（B=320 约 1.5–1.9 s/解窗）；
- M=320、p=0.001 的 H0 大样本标定（n≥2995）暴力成本 ~158 天，不可接受。

## 2. 严格边界（禁止 / 允许）

禁止：修改默认 GLRT、Exact QPSK Phase Sweep 正式实现、B1 正式实现、Stage 4B 正式数据/冻结协议；重新生成正式 H0/H1；启动大规模 M=320 profiling；新正式检测性能实验；将近似结果写入正式结果；修改 TAES/main/合并 PR#1。
允许：新增独立数学分析代码、小规模验证脚本、独立研究报告；对现有算法只读分析；小规模随机/合成数据验证。
如确需修改正式求解器：先提交数学证明与修改计划，等作者批准（本轮不提出此类修改）。

## 3. 五个研究方向

- **A 更紧 admissible window upper bound**：分析现 B1 上界松弛来源；构造更紧界（三角模、分组松弛、精确 E_x）；证明 U(k)≥T*(k)；复杂度与 H0/H1 表现；与现界数学比较。
- **B Approximate Pre-screening + Exact Certified Re-check**：区分近似排序 / 可证明安全筛选 / 精确认证；误差界与不漏全局最优的候选集；incumbent 动态阈值；无可靠误差界时仅作排序且精确阶段遍历所有未严格剪枝窗。
- **C Exact QPSK Phase Sweep 加速**：可复用中间量、窗口间结构、向量化、减少重复有理运算、等价类/对称/候选约简、数学等价重写；严格区分精确重写 / 数值近似 / 启发式；与现 sweep 小规模穷举对照。
- **D 未知分段保持结构**：未知变点/段长/自适应分段/稀疏性；不固定段数与段长、不用真实边界、不写死 16 段×20 采样、保留 samplewise 合法；若改变统计模型须单独分析适用条件，不替换主算法。
- **E H0 专用计算策略**：噪声专用 upper bound、高概率事件确定性安全剪枝、early termination、重要抽样（采样分布/likelihood ratio/无偏/方差/CI/ESS/最终 P_FA 认证）；重要抽样不得替代原 MC 虚警标定。

## 4. 优先级（先分析后实现，本轮只分析）

1. **第一优先**：C 数学等价 sweep 加速（最大、最安全）；A 更紧 admissible 界；E H0 专用安全剪枝。
2. **第二优先**：B 预筛+精确复核；窗口间共享计算结构。
3. **第三优先**：D 未知分段保持；E 重要抽样及其认证问题。
不为创新点强行保留无实际价值方案（见 CANDIDATE_COMPARISON.md 的淘汰理由）。

## 5. 验证矩阵（小规模，M=1–8）

对涉及剪枝者证明 U(k)≥T*(k) 且严格剪枝不删全局最优；对涉及精确搜索者与现 Exact Phase Sweep 穷举对照，覆盖：M=1–8、多种合法 QPSK 序列、多种整数时延、纯噪声、有信号、边界窗、相同最优值与并列最优值。不能证明正确者不得进入正式实现。
实现：`verify_small.py`（240 例等价 0 失配、240 例 admissibility 0 违反、紧度、序贯剪枝代理、三角模≤分量模、B=64 计时）；`test_stage5a.py` 回归。

## 6. 交付物

- `STAGE5_RESEARCH_PLAN.md`（本文件）
- `STAGE5A_MATHEMATICAL_ANALYSIS.md`（模型/统计量/sweep/B1 数学 + H0 弱剪枝根因定理 + 复杂度核算）
- `UPPER_BOUND_ANALYSIS.md`（方向 A）
- `EXACT_PHASE_SWEEP_ACCELERATION.md`（方向 C）
- `H0_SPECIFIC_ACCELERATION.md`（方向 E）
- `CANDIDATE_COMPARISON.md`（方向 B、D + 全候选独立记录 + 优先级排序）
- 代码：`bounds_lab.py`、`sweep_accel.py`、`verify_small.py`、`results/verify_small.json`
- 测试：`tests/joint_w_m_optimization/test_stage5a.py`

## 7. 本轮结论预览（R1 修订）

根因：B1 上界把离散 QPSK 松弛为连续相位（sum-of-moduli），噪声下松弛间隙 U/J*≈1.23 叠加噪声窗 U 的集中性 → H0 剪枝弱；sweep 的 O(B²) 有理区间求值是单窗成本主因。**R1 修复后**：C 的增量事件映射（event_to_blocks）+内剪枝为**真 O(B log B)**（计数验证 n_block_visits=B，2→35×@B16→256），是最安全最大杠杆；A 的严格有理向上包络（isqrt）使 admissibility 可在有理域证明，但**分组松弛作为加速手段在 R1 四组合成本对照中净收益为负**，降为可选/条件、原 1.5–2× 标 UNKNOWN。重要抽样与分段先验因认证/模型风险列第三优先或淘汰。详见各报告与 STAGE5A_R1_FIX_REPORT.md。