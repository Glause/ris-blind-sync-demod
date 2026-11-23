# Stage 5B-C 计划：Production Exact QPSK Phase Sweep Acceleration（C1+C2）

**分支** `research/joint-w-m-optimization` ｜ **基线 HEAD** `bace059f6422dd2a75b48d570858514fee6bfe6b`
**授权范围** 仅 C1（增量区间系数）+ C2（区间内 Cauchy–Schwarz 安全剪枝）+ 必要生产接口适配。
**不实现** Groupwise bound、C3 dyadic 整数算术；**不修改** GLRT 定义 / QPSK 搜索空间 / B1 上界 / H0 标定协议 / P_FA；不引入重要抽样 / 分段先验；不启动 Stage 5D；不重新生成正式数据。

## 1. 真实调用链（已重读核实）

prompt 所列 `stage4b_detection/glrt.py` 不存在；真实生产 GLRT 为 `stage4_detection_r1/glrt.py`。_inner sweep 唯一生产入口_ 为 `stage3b_r1_3/exact_rational.py::solve_inner`（B>max_enum_B 且复增益且未达三角界时调用 sweep；B≤8 默认走 4^B 穷举）。调用链：
`glrt_detect → certified_bnb_r1_4_1 → certified_bnb_r1_4 → certified_bnb_r1_3 → solve_inner → exact_complex_window_optimum_sweep`。

## 2. 迁移设计（保护旧参考）

- **新增** `stage3b_r1_2/exact_phase_sweep_accel.py`：`exact_complex_window_optimum_sweep_accel`，返回与参考相同的 4 元组（candidates 为 SweepCandidate）。**旧 `exact_phase_sweep.py` 一字不改**，且不 import 新模块（独立参考）。
- **选择入口**：`sweep_impl ∈ {"reference"(默认), "accelerated"}` 经 `solve_inner → certified_bnb_r1_3 → r1_4 → r1_4_1 → glrt_detect` 传递；`sweep_counters` 可选 dict 聚合诊断计数。
- **版本记录**：`InnerResult.method`（`..._sweep` / `..._sweep_accel`）、`R13Result.sweep_impl/sweep_counters`、`GLRTResult.inner_route_policy["sweep_impl_used"/"sweep_counters"]`。
- **默认保持 reference**；是否切默认待全部验证通过后由作者决定（本轮不切）。

## 3. 数学语义保持

J*_new == J*_old（Fraction 级），且最优 t、symbols、n_tied、最小 t tie-break、窗口级比较、BnB 剪枝/认证路径全同。C2 用**严格** `<`（等值区间仍评估以保 tie-break）。无浮点容差剪枝。

## 4. 分阶段验收

- Phase1：M=1–8，新/旧/4^M，Fraction+symbols+n_tied+候选多重集，0 mismatch。
- Phase2：B∈{16,32,64,128,256,320} 合成七类输入；**B=320 真实计时**（不外推）；counters、Fraction 位数、峰值内存。
- Phase3：同输入 旧sweep+旧BnB vs 新sweep+旧BnB，逐窗 J*、排序、incumbent 轨迹、剪枝集、求解集、最终 k/symbols/T/认证/诊断全同。
- Phase4：冻结 Stage 4B / M=320 benchmark 输入有限配对（sha 校验重建），不改 checkpoint/manifest/协议/正式结果；M=320 真实运行时间/内存。

## 5. 性能验收（不预设固定倍数，给真实数据）

分别报告理论复杂度、合成实测、冻结输入实测；判断 B=320 单窗下降、H0 总时间改善、H1 是否退化、Fraction 位数、内存、极端输入收益消失情况。

## 6. 交付

`stage5b_c/`：STAGE5B_C_PLAN.md、IMPLEMENTATION_REPORT.md、EQUIVALENCE_REPORT.md、COMPLEXITY_SCALING_REPORT.md、BNB_REGRESSION_REPORT.md、FROZEN_INPUT_DIAGNOSTIC_REPORT.md、results/。
测试 `tests/joint_w_m_optimization/test_stage5b_c.py`；全量回归；commit+push；停止待 Review。