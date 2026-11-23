# Stage 5B-C 等价性报告（Phase 1：Fraction 级数学等价）

数据：`results/equivalence.json`（phase1）。比较对象：生产参考 `exact_complex_window_optimum_sweep` vs 生产加速 `exact_complex_window_optimum_sweep_accel` vs 独立 4^M 穷举 `exact_complex_window_optimum`（M≤5）。**全部为精确 Fraction / 数组相等，无浮点容差。**

## 1. 覆盖矩阵（M=1..8）

每 M 含：纯噪声 dyadic ×8、相干信号 ×4、全零块、单非零块、实轴、虚轴、a=b、a=-b、多块共享同一事件、正负相消、极小 dyadic(2^-40)、高并列(tie_half)。共 **176 例**。

## 2. 比较项

- `j_star`：Fraction 完全相等；
- `symbols`：np.array_equal 完全相等；
- `n_tied`：完全相等；
- tie-break：以 symbols + n_tied + （inner_prune=False 时）完整候选 (t, value_sq) 多重集与参考逐一对应验证（含 t0 候选）；
- 4^M 穷举 oracle（M≤5）：j_star 与加速完全相等。

## 3. 结果

**176 例，0 mismatch**（含所有退化/并列/共享事件/极小输入）。即
`J*_new == J*_old == J*_enum`（Fraction 级），最优 t / symbols / n_tied / 确定性 tie-break 全同。

## 4. keep_candidates 语义验证

- `inner_prune=False, keep_candidates=True`：候选 (t,value_sq) 多重集 == 参考完整轨迹；
- `inner_prune=True, keep_candidates=True`：候选为参考轨迹的**子集**（被剪区间不贡献），j_star/symbols/n_tied 不变。
测试 `test_keep_candidates_full_and_subset` 固化该语义，避免与参考完整审计记录误导性不一致。

## 5. 结论

Phase 1 通过：生产加速 sweep 与参考在精确算术意义上完全等价（值、参数、序列、并列、tie-break），满足进入 Phase 2/3/4 的前提。