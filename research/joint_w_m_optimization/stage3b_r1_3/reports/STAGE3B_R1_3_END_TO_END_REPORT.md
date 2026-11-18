# Stage 3B-R1.3 — 端到端验证报告 (STAGE3B_R1_3_END_TO_END_REPORT)

**分支** `research/joint-w-m-optimization` · **起始 HEAD** `def72783` · **代码快照** `0565278f`（实验前已提交）
**冻结清单** `results/seed_manifest.json`，sha256 `ab5afbc68a5b1661ab4421d12082ceb406bf4bc4430a2bdbac3054837494d845`
**基准数据** `results/r1_3_benchmark.json`（66 条记录 × 5 方法 + 20 次峰值内存探针，运行 12.3 s）
**对应任务书** §9（二十类测试）、§10（性能与实验复核）

---

## 0. 结论先行

**正确性**：66 条预注册记录，**五方 `k` 全一致（66/66）**，无方法报错，
R1.3 全部 `CERTIFIED_UNIQUE` 且 **66/66 完成内层最优性认证**。
R1.1 在同一批上只有 **24/66** 完成内层认证却发出 66 个 `CERTIFIED_UNIQUE`。

**性能（本轮最主要的负面结果）**：R1.3 在 **10 个 cell 中有 9 个慢于全窗口 Exact ML**，
最坏 **51.3×**。仅 `production_b16|complex` 保有优势：**57.46 ms vs 80.44 ms = 1.4× 加速**
（R1.2 在同一格是 3.3×）。**严格向外构造的代价吃掉了大部分收益。**

**没有为了恢复速度而放松任何界**：所有 74 项 R1.3 测试（含全部方向性断言）通过，
全套 **6526 passed**。

---

## 1. 冻结的实验协议

| 项 | 值 |
|---|---|
| configs | 5 |
| cells（config × gain × SNR） | 22 |
| records per cell | **3** |
| records total | **66** |
| methods | **5**（`exact_ml` / `legacy_b1` / `r1_1` / `r1_2` / `r1_3`） |
| gain models | `complex`、`positive_real`（分开运行、分开报告） |
| 代码快照 HEAD | `0565278f` |
| manifest sha256 | `ab5afbc6…` |
| numpy / Python / 平台 | 2.4.3 / 3.12.9 / Windows-10-10.0.19045 AMD64 |

**冻结配置**（任务书 §10 逐项对应）：

| name | lengths | B | M | N | L | SNR (dB) | §10 项 |
|---|---|---|---|---|---|---|---|
| `production_b16` | `[20]×16` | 16 | 320 | 3200 | 2881 | −4, 0, 12 | 1 |
| `nonuniform_short_tail` | `[23]×13+[21]` | 14 | 320 | 640 | 321 | 0, 12 | 2 |
| `samplewise_b32` | `[1]×32` | 32 | 32 | 320 | 289 | 0, 12 | 3 |
| `constructive_q1` | `[1]` | 1 | 1 | 12 | 12 | 0, 12 | 4 |
| `constructive_q2` | `[2]` | 1 | 2 | 14 | 13 | 0, 12 | 4 |

两种增益模型分别验证 ⇒ §10 项 5。**未重跑** Stage 3A 108-cell 与 Stage 3B 240-record campaign。
每 cell 3 条是 smoke 规模，**不构成统计结论、不提供置信区间**。

**种子**：`sha256(config|gain|snr|index)` 截断 31 位，全部 66 个写入 manifest。
**不用 `hash(str)`**（Python 按进程随机化字符串哈希）。

---

## 2. 正确性

### 2.1 五方 `k` 一致率

| cell | n | legacy_b1 | r1_1 | r1_2 | **r1_3** |
|---|---|---|---|---|---|
| `production_b16` complex | 9 | 9/9 | 9/9 | 9/9 | **9/9** |
| `production_b16` positive_real | 9 | 9/9 | 9/9 | 9/9 | **9/9** |
| `nonuniform_short_tail` complex | 6 | 6/6 | 6/6 | 6/6 | **6/6** |
| `nonuniform_short_tail` positive_real | 6 | 6/6 | 6/6 | 6/6 | **6/6** |
| `samplewise_b32` complex | 6 | 6/6 | 6/6 | 6/6 | **6/6** |
| `samplewise_b32` positive_real | 6 | 6/6 | 6/6 | 6/6 | **6/6** |
| `constructive_q1` complex | 6 | 6/6 | 6/6 | 6/6 | **6/6** |
| `constructive_q1` positive_real | 6 | 6/6 | 6/6 | 6/6 | **6/6** |
| `constructive_q2` complex | 6 | 6/6 | 6/6 | 6/6 | **6/6** |
| `constructive_q2` positive_real | 6 | 6/6 | 6/6 | 6/6 | **6/6** |
| **合计** | **66** | **66/66** | **66/66** | **66/66** | **66/66** |

**方法报错数：0**（`errors` 全为空）。本批无并列记录，故 legacy B1 的 F6 tie-break 缺陷未触发；
它在确定性并列构造上仍会显形，R1.3 的对应测试见 §4.3。

### 2.2 不只与另一个 float 算法比较（§9.1）

一致性有**两层**参照：

1. 对 `exact_ml_scan`（float64，共享 `fast_block_correlations`）——上表。
2. 对**穷举精确真值**：`B ≤ 6` 时对**每个** `k ∈ {0..L−1}` 用 `Fraction` 从原始 `x,y`
   重算 `c_k`，再求该窗口精确 `J*_k`，然后断言
   `r.k == min{k : J*_k = max}`、`Fraction(r.explained_exact) == max`、
   `set(r.tied_ks) == {k : J*_k = max}`，以及**每个被剪窗口的精确 `J*` 严格小于胜者**。

第 2 层才是真参照。`test_category20_full_regression_against_exact_oracle`
覆盖 5 种分段（含非等长 `[2,2,3,1]`、`[5,1,4,2]` 与短尾）× 2 增益 × 3 SNR = **30 组**。

### 2.3 认证率与内层最优性

| 指标 | R1.1 | R1.2 | **R1.3** |
|---|---|---|---|
| 记录数 | 66 | 66 | 66 |
| `CERTIFIED_UNIQUE` | 66 | 66 | **66** |
| `UNRESOLVED` | 0 | 0 | **0** |
| **内层最优性已证** | **24 / 66（36%）** | 66 / 66 | **66 / 66** |
| 与 Exact ML 的 `k` 一致 | 66/66 | 66/66 | **66/66** |

R1.1 的 24 条全部来自 `B ≤ 8` 走穷举的 cell（`constructive_q1/q2` 共 24 条）；
其余 **42 条发出 `CERTIFIED_UNIQUE` 而内层最优性从未被证明**——即 R1.2 审计发现 C-1 的规模。

R1.3 的 `inner_method` 分布：

| `inner_method` | 次数 | 出现于 |
|---|---|---|
| `exact_rational_phase_sweep` | 21 | 全部 `B > 8` 复增益 cell |
| `closed_form_positive_real` | 33 | 全部正实增益 cell（任意 `B`） |
| `enumerated_4^B` | 12 | `constructive_q1/q2` 复增益 |
| `tightness_certificate` | **0** | — |
| `inner_optimum_not_certified` | **0** | — |

### 2.4 窗口账务（A 修复的直接证据）

| 指标 | 值 |
|---|---|
| `n_windows_invalid`（本批最大） | **0** |
| `n_windows_invalid_solved`（本批最大） | **0** |
| `n_windows_valid_pruned`（生产几何） | **2880 / 2881** |
| 账务恒等式 `solved + valid_pruned == L` | **全部成立** |

**本批数据未触发无效窗口**，故 phase 1 的经验证据来自**构造性测试**而非本批：
`test_category11_mixed_validity_precondition_then_behaviour` 用巨值相消记录构造
`INVALID=[0,1,2] / VALID=[3..16]`，实测 `invalid_solved=3`、`valid_pruned=9`、账务闭合、
`k` 与全窗口精确穷举一致。**这一区分必须写明**，否则"0 个无效窗口"会被误读为"phase 1 已验证"。

---

## 3. 性能（§10）

### 3.1 五方墙钟时间（每 cell 中位数，3 条记录）

| cell | Exact ML | legacy B1 | R1.1 | R1.2 | **R1.3** | R1.3 / Exact ML |
|---|---|---|---|---|---|---|
| `production_b16` complex | 80.44 ms | 3.08 | 7.33 | 23.30 | **57.46** | **0.71×（快 1.4×）** ✅ |
| `production_b16` positive_real | 2.97 ms | 3.20 | 8.79 | 22.05 | **72.38** | **24.40× 更慢** ❌ |
| `nonuniform_short_tail` complex | 13.18 ms | 1.91 | 3.30 | 25.63 | **44.24** | 3.36× 更慢 ❌ |
| `nonuniform_short_tail` positive_real | 0.63 ms | 0.73 | 2.43 | 14.67 | **32.13** | **51.31× 更慢** ❌ |
| `samplewise_b32` complex | 28.57 ms | 2.04 | 7.56 | 64.25 | **78.88** | 2.76× 更慢 ❌ |
| `samplewise_b32` positive_real | 0.43 ms | 0.37 | 7.94 | 12.65 | **15.67** | 36.86× 更慢 ❌ |
| `constructive_q1` complex | 0.36 ms | 0.38 | 0.47 | 0.47 | **0.92** | 2.57× 更慢 ❌ |
| `constructive_q1` positive_real | 0.13 ms | 0.12 | 0.26 | 0.26 | **0.82** | 6.30× 更慢 ❌ |
| `constructive_q2` complex | 0.44 ms | 0.40 | 0.66 | 0.71 | **1.16** | 2.63× 更慢 ❌ |
| `constructive_q2` positive_real | 0.11 ms | 0.13 | 0.32 | 0.39 | **0.88** | 8.04× 更慢 ❌ |

**如实报告：R1.3 只在 1/10 个 cell 上比全窗口 Exact ML 快，且加速比从 R1.2 的 3.3× 降到 1.4×。**

三条必须一起读的解释：

1. **正实增益的参考算法本来就极便宜**（`O(B)` 闭式 + 全向量化，`samplewise_b32` 仅 0.43 ms）。
   任何逐窗口做有理数运算的认证都不可能赢。**这不是 R1.3 变慢，是参照太便宜。**
2. **复增益参考很慢**（`O(L·B²)` 批量相位扫描，生产几何 80 ms），故那里仍有净收益。
3. **R1.3 比 R1.2 慢 2.5×**（生产复增益 23.30 → 57.46 ms），增量来自
   **逐项向外 `T` 构造**（`bound_s` 23 → 35 ms）与**可控相关量路径**（`correlation_s` 1.6 → 5.7 ms）。
   买到的是：中间不等式可证、subnormal 可证、不依赖 numpy 求和顺序。

### 3.2 九段时间分解（中位数，ms）

`production_b16 | complex`：

| 段 | R1.3 | 占比 | 作用域 |
|---|---|---|---|
| `environment_s` | 0.007 | 0.0% | 一次 |
| `norm2_s` | **1.003** | 1.7% | 一次 |
| `exact_e_x_s` | 2.624 | 4.6% | 一次（**可跨记录缓存，未做**） |
| `correlation_s` | 5.713 | 9.9% | 全部 `L`（可控路径） |
| `bound_s` | **35.208** | **61.3%** | 全部 `L`（向外 `T` 构造） |
| `sort_s` | 0.451 | 0.8% | 全部 `L`（`np.lexsort`） |
| `exact_solve_s` | 0.742 | 1.3% | 仅已解窗口（float 相位扫描） |
| `exact_lift_s` | 12.626 | 22.0% | 仅已解窗口（精确相关 + 精确内层） |
| `certify_s` | 0.009 | 0.0% | 一次 |
| `other_s` | 0.166 | 0.3% | — |
| **`total_s`** | **57.455** | 100% | |

`production_b16 | positive_real`：`bound_s` **50.327**（69.5%）、`correlation_s` 7.373、
`exact_lift_s` 7.888、`total_s` **72.379**。

**分解按构造完整**：`other_s = total_s − Σ(其余各段)`，
`test_timing_decomposition_is_complete_by_construction` 断言求和与 `total_s` 差 `< 1e-12`。

**本轮做过的两处实现优化（不放松任何界）**：

| 项 | 优化前 | 优化后 | 手段 |
|---|---|---|---|
| `norm2_s` | **97.523 ms** | **1.003 ms** | 链式累加 N=3200 → **显式树形归约**，每节点仍向外，归纳保证不变 |
| `sort_s` | **14.022 ms** | **0.451 ms** | Python key 函数逐窗口调用 → `np.lexsort`（显式 k 次键，全序不变） |
| `bound_s` | 44.675 ms | 35.208 ms | 每 `T` 项乘两次 + 4 次 `count_nonzero` → 乘一次复用 + 掩码累积后一次计数 |

生产几何总耗时因此从 **177.13 ms 降到 57.46 ms**（3.1×），
**重新取得对 Exact ML 的净优势**。这是实现修复，不是数学妥协——
优化后 74 项测试（含全部方向性断言）仍全绿。

**`bound_s` 仍占 61%，是下一步优化的明确目标**，本轮未做。

### 3.3 峰值内存（独立子进程探针，20 次）

`production_b16`，可归因峰值（OS 峰值工作集 − 解释器基线）：

| SNR | 增益 | Exact ML | legacy B1 | R1.1 | R1.2 | **R1.3** |
|---|---|---|---|---|---|---|
| −4 dB | complex | 14.32 MiB | 4.46 | 6.20 | 6.45 | **7.41** |
| −4 dB | positive_real | 4.93 MiB | 4.24 | 6.26 | 6.37 | **7.28** |
| 0 dB | complex | 14.24 MiB | 4.43 | 6.41 | 6.50 | **7.16** |
| 0 dB | positive_real | 4.89 MiB | 4.00 | 6.24 | 6.46 | **7.36** |

R1.3 比 R1.2 多 **0.7–0.9 MiB**（向外构造的中间数组），仍远低于 Exact ML 复增益的 14.2–14.3 MiB。
**精确有理数与向外构造是时间开销，不是内存开销。**

**为什么用子进程而非 `tracemalloc`**：Stage 3B 曾把 `tracemalloc` 挂在计时区间内，
hook 每次分配，把预飞测得 1.85 s 的配置测成 **5.66 s**（3× 膨胀），那个数字差点被当成运行时间发布。
计时与内存因此**分成两趟**。

### 3.4 未为认证率或速度放宽任何条件（逐条自查）

| 要求 | R1.3 实际 |
|---|---|
| 上界 `U_upper` | 推导**加强**（逐项向外 + 绝对 floor），不是放松 |
| `gamma` 系数 | 由浮点表达式改为**精确有理数 + `float_up`**（R1.2 有 7/12 向下） |
| 下界 `J_lower` | `float_down_sat(精确 J*)`；饱和的健全性已证（审计报告 §8） |
| 剪枝判据 | 严格 `<` 未变；**新增**"无效窗口必须先精确求解"，是收紧 |
| subnormal | 从"标无效"改为"可证"，**依据是新增的绝对 floor 推导**，不是放宽容差 |
| `UNRESOLVED` | 未被静默转换；`allow_exact_sweep=False` 时实测返回 `UNRESOLVED` + `not_certified`，理由点名开关 |
| 只报告成功记录？ | **没有**：§2.4 明确写出本批 `n_windows_invalid=0` 是"未触发"而非"已验证" |
| 速度回退 | **如实报告**：9/10 cell 慢于 Exact ML，加速比从 3.3× 降到 1.4× |

---

## 4. 测试覆盖（§9 二十类）

### 4.1 数量

```
python -m pytest tests/joint_w_m_optimization -q
6526 passed in 157.55s        ← 零失败
```

| 来源 | 项数 |
|---|---|
| Stage 1–3A 既有 | 6215 |
| Stage 3B | 35 |
| Stage 3B-R1 | 41 |
| Stage 3B-R1.1 | 53 |
| Stage 3B-R1.2 | 108 |
| **Stage 3B-R1.3（本轮新增）** | **74** |
| 合计 | **6526** |

**R1.2 及更早的代码、报告、benchmark、测试逐字节未改**（`git diff` 对全部冻结路径为空）。

### 4.2 二十类对照

| # | 要求 | 覆盖测试 | 状态 |
|---|---|---|---|
| 1 | q=1，`x=y=1+j2⁻⁵³`，精确 T 与 T 上界对照 | `test_category1_q1_counterexample_T_upper_beats_exact_T` | ✅ |
| 2 | q=1、q=2 构造性误差界 | `test_category2_constructive_bound_for_q1_and_q2`（× 3 量级） | ✅ |
| 3 | `ax`、`ay` 加法舍入方向 | `test_category3_ax_ay_addition_rounds_outward`（200 组 + ties-to-even 反例） | ✅ |
| 4 | `T` 项乘法舍入方向 | `test_category4_T_product_rounds_outward`（含下溢到 0、精确零保持 0） | ✅ |
| 5 | `T` 项累加方向 | `test_category5_T_accumulation_rounds_outward`（n=1,2,8,20,320，上下两向） | ✅ |
| 6 | `T` 项下溢与 subnormal | `test_category6_T_underflow_and_subnormal_still_bounded`（1e-160/1e-200/1e-310） | ✅ |
| 7 | 复数乘法中间量下溢 | `test_category7_complex_product_intermediate_underflow`（`c~=0` 而 `c_exact≠0`） | ✅ |
| 8 | 复数相关量累加误差界 | `test_category8_complex_accumulation_bound_holds`（q=1,2,20,320 × 3 量级） | ✅ |
| 9 | q=20 生产配置 | `test_category9_production_q20`（两种增益） | ✅ |
| 10 | q=320 samplewise | `test_category10_samplewise_q1_B320` + `test_category10b_samplewise_q320_single_block` | ✅ |
| 11 | 混合有效与无效窗口 | `test_category11_mixed_validity_precondition_then_behaviour` | ✅ |
| 12 | 无效窗口不被提前终止遗漏 | 同上 + `test_category12_r1_2_skips_invalid_windows_that_r1_3_solves` | ✅ |
| 13 | 有效窗口仍能正确剪枝 | `test_category13_valid_windows_still_prune`（断言 >95% 被剪） | ✅ |
| 14 | `sum_of_moduli_upper` 严格外向 | `test_category14_...`（`isqrt` 有理参照）+ `test_category14b_upper_envelope_...` | ✅ |
| 15 | `certified_norm2` 平方下溢 | `test_category15_norm2_interval_...`（4 量级）+ `..._overflow_reports_unbounded_...` | ✅ |
| 16 | `residual` 完整误差区间 | `test_category16_residual_interval_carries_every_contribution` | ✅ |
| 17 | 精确增益 Fraction 字段 | `test_category17_gain_exact_fields_are_fractions`（两种增益） | ✅ |
| 18 | FTZ/DAZ 与渐进下溢环境检查 | `test_category18_underflow_environment_is_probed_not_assumed` + `..._float_of_fraction_...` | ✅ |
| 19 | 重复事件、零分量、数学并列回归 | `test_category19_repeated_events_and_zero_components`、`..._mathematical_tie_...`、`..._objectives_float64_cannot_separate` | ✅ |
| 20 | 两种增益模型全部回归 | `test_category20_full_regression_against_exact_oracle`（5 分段 × 2 增益 × 3 SNR = 30 组） | ✅ |

**附加**：`test_all_invalid_and_all_valid_extremes`（全有效/全无效两个极端）、
`test_unresolved_is_reachable_only_by_explicit_request`、
`test_timing_decomposition_is_complete_by_construction`、
`test_n_tied_semantics_are_separated`、`test_gamma_is_never_below_its_exact_value`、
`test_directed_rounding_brackets_and_is_tight`、`test_outward_ops_refuse_signed_and_nan_inputs`。

### 4.3 确定性并列与 tie-break（回归）

R1.1 的 `tie_record` 构造：`J*` **精确相等**而 `U_1` **严格不等**。

| 增益 | `J*` | `U_1(k_small)` | `U_1(k_large)` | tied_ks | R1.3 |
|---|---|---|---|---|---|
| complex | `49` | 49.0 | 50.0 | `(3,4,12)` | `k=3` ✅ `CERTIFIED_TIED_MIN_K` |
| positive_real | `49/2` | 24.5 | 49.0 | `(3,4,11,12)` | `k=3` ✅ `CERTIFIED_TIED_MIN_K` |

测试**先证前提**（`intended_pair_both_tied`、`u1_differs`、`larger_k_has_larger_u1`）
再证结论（`r.k == min(tied_ks)`、并列集完全一致、所有并列窗口确实被求解）。

**float64 无法分辨的构造**：`M=1, x=1`，`y₁=1`、`y₂=1+i·2⁻³⁰` ⇒
`J*₁=1`、`J*₂=1+2⁻⁶⁰`，`float(J*₁)==float(J*₂)`。R1.3 返回 `k=2`、`CERTIFIED_UNIQUE`。

### 4.4 测试质量的自我约束

* **方向性断言**（§9.2）：所有界测试断言 `L ≤ V_exact ≤ U`，参照是 `Fraction` 精确值。
  **不用 `assert abs(a-b) < tol`**——它对"接近但落在错误一侧"同样通过，
  而 R1.2 的 `gamma` 正是"数值上接近、方向上错误"。
* **先证前提**：混合有效性、gamma 向下、subnormal 区间、并列存在，都先断言构造到位。
* **AST 守卫**：`test_no_tautologies_and_no_hash_seeds_in_this_file` 用 AST 检查
  恒真断言、`if False else` 死表达式、`hash()` 种子。
  **不用字符串搜索**——本轮第一版用 `" or True" not in src` 匹配到了自己的 docstring 而失败。
* **参照的正确性**：`sum_of_moduli_upper` 的参照必须用 `isqrt` 构造纯有理上界，
  不能用 `|Re|+|Im|`（那是更松的量，会把正确界误报为向内）。本轮第一版正是这样失败的。

---

## 5. 遗留问题

见 `STAGE3B_R1_3_MATHEMATICAL_AUDIT.md` §10（8 项）。与本报告直接相关的四条：

1. **性能**：9/10 cell 慢于 Exact ML，最坏 51.3×；生产复增益加速比从 3.3× 降到 1.4×。
   **R1.3 是正确性工具，不是生产求解器。** 若 SPL 要主张计算收益，
   可用的只有"生产几何 + 复增益"这一格，且必须同时说明它依赖严格向外构造的当前实现成本。
2. **`bound_s` 占 61%**，是明确的下一步优化目标（先粗筛再精算），本轮未做。
3. **`tightness_certificate` 连续三轮 0 次执行**；**`UNRESOLVED` 仍未被真实数据触发**。
   两个分支都只有测试证据，没有经验证据。
4. **混合有效性下"无效窗口靠后"的具体失效位置在 R1.3 下不可达**（溢出 ⇒ `U_upper=inf` ⇒ 排最前）。
   两段式的排序无关性由注入式掩码的单元测试保证，而非真实记录的经验证据。
   **依赖"inf 排最前"本身又是一个未陈述引理**，这正是本轮拒绝的做法。
