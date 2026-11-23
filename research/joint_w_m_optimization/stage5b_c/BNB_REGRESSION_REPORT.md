# Stage 5B-C BnB 回归报告（Phase 3：完整认证路径等价）

数据：`results/equivalence.json`（phase3）。方法：同一输入分别以 `sweep_impl="reference"` 与 `"accelerated"` 运行 `certified_bnb_r1_3`（**关闭穷举** `allow_exact_enumeration=False, max_exact_B=0` 以强制走 sweep），逐项比较认证路径。

## 1. 比较项（全同才判 equal）

1. 所有窗口精确最优值 `solved_windows[*].j_star_exact`（Fraction）；
2. 窗口排序 / 访问顺序（prune_steps 的 position/k/phase 序列）；
3. incumbent 更新轨迹（prune_steps[*].incumbent_lower）；
4. 被剪枝窗口集合（action="stop" 的 k 与 n_windows_valid_pruned）；
5. 实际求解窗口集合（solved_windows 的 k 序列与 n_windows_exact_solved）；
6. 最终最优时延 k；
7. 最终 QPSK 序列 symbols；
8. GLRT 统计量 explained_exact（T）；
9. 认证结果 status / tied_ks / safety 相关计数；
10. 诊断：u_upper、max_u_upper、terminal_margin、n_inner_uncertified、窗口账务。
唯一允许差异：实现标签（inner_method 的 `_accel` 后缀 / sweep_impl）与诊断 counters。

## 2. 结果（M=8/16/32 × H0/H1，N=3M）

| M | hyp | equal | solved ref/acc | pruned ref/acc |
|---|---|---|---|---|
| 8 | h0 | True | 2/2 | 同 |
| 8 | h1 | True | 1/1 | 同 |
| 16 | h0 | True | 16/16 | 同 |
| 16 | h1 | True | 1/1 | 同 |
| 32 | h0 | True | 8/8 | 同 |
| 32 | h1 | True | 2/2 | 同 |

**phase3_all_equal = True**：剪枝集、求解集、incumbent 轨迹、逐窗 J*、最终 k/symbols/T/认证**完全一致**，无中间认证路径变化。

## 3. 特别检查

- 相同上界窗口 / 上界==incumbent 窗口：prune_steps 的 u_upper 与 incumbent_lower 逐条相等，严格 `<` 停止规则未变；
- 多窗口并列全局最优：tied_ks 相等（最小 k tie-break 保持）；
- 最小整数时延 / 最小相位参数 tie-break：symbols 与 n_tied 逐窗相等。
若剪枝集变化必须定位原因——本轮**无变化**。

## 4. 自动化回归

`tests/joint_w_m_optimization/test_stage5b_c.py`（19 项）：生产等价(M=1..8)、4^M oracle、keep_candidates 语义、counters 线性、**默认 selector=reference**、accelerated 版本记录+值匹配、BnB 全路径等价、旧参考不 import 新模块。
全量 `tests/joint_w_m_optimization` 回归：见 IMPLEMENTATION/最终汇报（默认 reference 保持既有全部测试通过）。