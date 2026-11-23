# Stage 5B-C 实现报告

## 1. 生产代码实际修改的文件（Q1）

**新增（1）**
- `research/joint_w_m_optimization/stage3b_r1_2/exact_phase_sweep_accel.py`
  `exact_complex_window_optimum_sweep_accel(c_row, e_x, *, keep_candidates=False, inner_prune=True, stats=None)`；C1 event_to_blocks 增量 + C2 严格 CS 剪枝；返回与参考同构 4 元组（SweepCandidate）；counters：n_events/n_intervals/n_block_visits/n_intervals_skipped/n_candidates_evaluated/n_fraction_comparisons（另 n_blocks）。

**修改（5，仅接口适配，默认行为不变）**
- `stage3b_r1_3/exact_rational.py`：`solve_inner` 增 `sweep_impl="reference"`、`sweep_counters=None`；accelerated 分支调用新 sweep 并跨窗累加计数；method 记为 `exact_rational_phase_sweep_accel`。
- `stage3b_r1_3/certified_bnb.py`：`certified_bnb_r1_3` 增同名参数并下传；`R13Result` 增 `sweep_impl`(默认 reference)、`sweep_counters`(默认 {})；accelerated 且未传 counters 时内部分配 {} 以记录诊断。
- `stage3b_r1_4/certified.py`：`certified_bnb_r1_4` 增参数下传。
- `stage3b_r1_4_1/certified.py`：`certified_bnb_r1_4_1` 增参数下传；`R141Result` 增 `sweep_impl/sweep_counters` 透传属性。
- `stage4_detection_r1/glrt.py`：`glrt_detect` 增参数下传；`inner_route_policy` 记录 `sweep_impl_requested/sweep_impl_used/sweep_counters`。

**未修改**：`stage3b_r1_2/exact_phase_sweep.py`（旧参考）、`exact_rational.py`(r1_2)、B1 `correlation_bounds.py`、GLRT 统计量、Stage 4B 数据/协议/checkpoint、TAES/main。

## 2. 旧版参考完整保留（Q2）

旧 `exact_complex_window_optimum_sweep` 原样保留；**不 import 新模块**（测试 `test_reference_does_not_import_accelerated` 断言源码不含 accel 引用）。可分别以 `sweep_impl="reference"/"accelerated"` 运行、配对比较、快速回退（改回默认即回退）；运行时实际版本记录于 method / sweep_impl / inner_route_policy。

## 3. C1/C2 实现要点

- C1：初始化 O(B) 建 event→owners；每事件仅访问 owners；共享事件全处理；零块/a=±b 无正事件；t=0 退化按参考 psi_c(0)；事件 sorted 确定；每块至多翻转一次 ⇒ 更新 O(B)；总 O(B log B)。
- C2：`A²+B² < best_sq` **严格**才跳；等值仍评估保最小 t tie-break；不丢同优值区间；不改 symbols/并列/全局最优证明；无浮点容差。
- 全程 Fraction；counters 仅诊断。

## 4. 接口/异常/内存/调用方式复查

- 异常：新 sweep 保留参考的 ValueError（空行 / e_x≤0）；零块返回 4^B 并列与参考一致。
- 内存：新 sweep 仅多一个 event→owners dict（O(B)）与 counters；无额外大数组；峰值内存见 COMPLEXITY_SCALING_REPORT（tracemalloc）。
- 调用：生产经 solve_inner 单点切换；B≤max_enum_B 仍走穷举（不受影响）；三角界 attained 仍走 certificate（不受影响）。

## 5. 默认配置

**默认 `sweep_impl="reference"`**（所有层）。本轮**不切换默认**；切换建议与条件见 FROZEN_INPUT_DIAGNOSTIC_REPORT / 最终结论，待作者确认。

## 6. 最终结论（回答任务书 10 问）

1. **生产修改文件**：新增 exact_phase_sweep_accel.py；接口适配 r1_3/exact_rational.py、r1_3/certified_bnb.py、r1_4/certified.py、r1_4_1/certified.py、stage4_detection_r1/glrt.py（仅增选择器/计数/版本记录，默认不变）。另更新 test_stage4_detection_r1.py 的签名白名单（纳入不含侧信息的 sweep_impl/sweep_counters，保留 seg/m_true/m_side 禁令）。
2. **旧参考完整保留**：是；不 import 新模块；可配对/回退；版本记录于 method/sweep_impl/inner_route_policy。
3. **是否 O(B log B)**：是；n_block_visits==B 线性实证（B=16…320），非仅代码结构。
4. **B=320 实际加速比**：单窗多事件 ~51–60×（h0_like 59.2×）；全记录 M=320 H1 25.8–29.7×；**M=320 H0 32.51×**（4875.8s→150.0s）。
5. **H0/H1 是否一致**：单窗不一致（H0 多事件大收益、相干单窗无收益/略负）；全记录都为正（H1 被解窗含大量噪声窗），无 H1 退化。
6. **Fraction 精确值完全一致**：是（Phase1 176/0、Phase3 全路径、Phase4 配对全等）。
7. **BnB 剪枝/认证路径一致**：是（prune_steps/solved/incumbent/tied_ks/status 逐条相等）。
8. **最终 GLRT 统计量完全一致**：是（T_exact/k_hat/symbols/cert 全等）。
9. **数值稳定性/内存问题**：无；Fraction 位数 ref==acc 无异常增长；峰值内存 +~15%（event-map+counters），无明显问题。
10. **是否具备切默认条件**：具备（等价+认证+性能全过、无退化、M=320 H0/H1 实测完成）；**建议**切 accelerated 为默认，但本轮不切，待作者确认；回退=改回 reference。