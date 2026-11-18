# Stage 3B-R1.2 — 端到端验证报告 (STAGE3B_R1_2_END_TO_END_REPORT)

**分支** `research/joint-w-m-optimization` · **起始 HEAD** `f1261f09` · **代码快照** `d397caa8`（实验前已提交）
**冻结清单** `results/seed_manifest.json`，sha256 `8888c89be77187cdc9c4cc6968b853b09034a44593919eef448bf8b336181a17`
**基准数据** `results/r1_2_benchmark.json`（54 条记录 × 4 方法 + 16 次峰值内存探针，运行 9.7 s）
**对应任务书** §8（端到端正确性验证）、§9（性能测量）、报告要求第 9、10 项

---

## 0. 结论先行

**正确性：R1.2 在全部 54 条记录上与全窗口 Exact ML 逐记录一致（54/54），
且 54/54 都完成了内层最优性认证。** R1.1 在同一批记录上只有 12/54 完成内层认证，
却发出了 48 个 `CERTIFIED_UNIQUE`——其中 **36 个是审计发现 C-1 的产物**。

**性能：这是本轮最主要的负面结果。R1.2 在 8 个 cell 中有 7 个慢于全窗口 Exact ML，
最坏慢 45.2×。** 只有生产几何复增益仍保有优势（**3.1× 加速**）。
精确有理数认证的单价太高，在参考算法本身就便宜时（正实增益有 `O(B)` 闭式解 +
向量化扫描）收益被完全吃掉。**这不是可以调参消除的，是精确认证的固有代价。**

---

## 1. 冻结的实验协议

按任务书 §9.4，配置、SNR、种子、记录数、代码 SHA、输入哈希**全部在看结果之前冻结**，
manifest 的 sha256 记录在结果文件里。

| 项 | 值 |
|---|---|
| configs | 4 | 
| cells（config × gain × SNR） | 18 |
| records per cell | **3** |
| records total | 54 |
| methods | 4（`exact_ml` / `legacy_b1` / `r1_1` / `r1_2`） |
| gain models | `complex`、`positive_real`（**分开运行、分开报告**） |
| 代码快照 HEAD | `d397caa8` |
| manifest sha256 | `8888c89b…` |

**冻结的配置**（`B`、`q_r`、`M`、`L` 全部可变，不把 `B=16, q=20` 当先验）：

| name | lengths | B | M | N | L | SNR (dB) | 用途 |
|---|---|---|---|---|---|---|---|
| `production_b16` | `[20]×16` | 16 | 320 | 3200 | 2881 | −4, 0, 12 | Stage 3A 生产几何 |
| `nonuniform_short_tail` | `[23]×13 + [21]` | 14 | 320 | 640 | 321 | 0, 12 | 非等长 + 短尾段 |
| `samplewise_b32` | `[1]×32` | 32 | 32 | 320 | 289 | 0, 12 | `S = I_M`，`B = M`，超出 `4^B` 范围 |
| `small_exact_b3` | `[2,3,2]` | 3 | 7 | 40 | 34 | 0, 12 | 可对**全部窗口**做 `4^B` 穷举 |

**按 §9 明确排除**：Stage 3A 的 108-cell campaign、Stage 3B 的 240-record samplewise
campaign 均**未重跑**。每 cell 3 条记录是 smoke 规模，**不构成统计结论**，
不提供置信区间——把它当 campaign 读会同时高估和低估方法。

**种子**：由 `sha256(config|gain|snr|index)` 截断到 31 位得到。
**不使用 `hash(str)`**——Python 按进程随机化字符串哈希，那样得出的种子跨进程不可复现
（这正是 R1.1 端到端测试的缺陷，§6.2 要求整改）。全部 54 个种子写进 manifest。

---

## 2. 逐记录一致性（任务书 §8.1 / 报告要求第 9 项）

### 2.1 四方对比：`k` 的一致率

| cell | n | legacy_b1 | r1_1 | r1_2 |
|---|---|---|---|---|
| `production_b16` complex | 9 | 9/9 | 9/9 | **9/9** |
| `production_b16` positive_real | 9 | 9/9 | 9/9 | **9/9** |
| `nonuniform_short_tail` complex | 6 | 6/6 | 6/6 | **6/6** |
| `nonuniform_short_tail` positive_real | 6 | 6/6 | 6/6 | **6/6** |
| `samplewise_b32` complex | 6 | 6/6 | 6/6 | **6/6** |
| `samplewise_b32` positive_real | 6 | 6/6 | 6/6 | **6/6** |
| `small_exact_b3` complex | 6 | 6/6 | 6/6 | **6/6** |
| `small_exact_b3` positive_real | 6 | 6/6 | 6/6 | **6/6** |
| **合计** | **54** | **54/54** | **54/54** | **54/54** |

四个方法在全部记录上返回同一个窗口。**本批未出现并列记录**，故 legacy B1 的 F6
tie-break 缺陷未被触发——它在 `STAGE3B_R1_1` 的确定性并列构造上仍会显形
（复增益返回 `k=12` 而参考为 `k=3`），R1.2 的对应测试见 §4.3。

### 2.2 不只是"和另一个 float 算法一致"

任务书 §8 明确要求："不要仅比较两个使用相同 float64 相关量的算法"。
因此一致性有**两层**参照：

1. **对 `exact_ml_scan`**（float64，共享 `fast_block_correlations`）——上表。
2. **对穷举精确真值**：`small_exact_b3`（`B=3`）与全部 `B ≤ 8` 的单元测试中，
   对**每个** `k ∈ {0..L−1}` 用 `Fraction` 重算 `c_k`，再求该窗口的精确 `J*_k`，
   然后断言：
   * `r.k == min{k : J*_k = max}`（**最小 k** 的 tie-break，不是"某个最优 k"）；
   * `Fraction(r.explained_exact) == max_k J*_k`（**精确相等**，不是 `≤ 1e-12`）；
   * `set(r.tied_ks) == {k : J*_k = max}`（并列集合完全一致）。

第 2 层才是真参照。R1.1 FINAL_REPORT §1.7 里"explained 一致 ≤1e−12"那一列，
比较的两边**都是 `J~`**，因此对 A-1 缺陷是盲的——本轮不再用那种比较。

### 2.3 内层最优性认证率（本轮最关键的对比）

| 方法 | 内层最优性已证 | `CERTIFIED_UNIQUE` | `UNRESOLVED` |
|---|---|---|---|
| legacy_b1 | 不适用（`legacy_uncertified`，从不声称认证） | — | — |
| R1.1 | **12 / 54** | 48 | 6 |
| **R1.2** | **54 / 54** | **54** | **0** |

R1.1 的 12 条全部来自 `small_exact_b3`（`B=3 ≤ 8`，走了 `4^B` 穷举）。
其余 42 条中，36 条发出了 `CERTIFIED_UNIQUE` 而其自身记录写着
`j_exact_is_optimum = False`、`optimum_evidence = "upper_bound_only"`——
即**窗口层面唯一最优已证，返回序列的窗内最优性未证**，而 `(k, b)` 是联合问题的解。
6 条 `samplewise_b32` 正确地给出了 `UNRESOLVED`。

R1.2 的 `inner_method` 分布：

| `inner_method` | 次数 | 出现于 |
|---|---|---|
| `exact_rational_phase_sweep` | 21 | 全部 `B > 8` 的复增益 cell |
| `closed_form_positive_real` | 27 | 全部正实增益 cell（任意 `B`） |
| `enumerated_4^B` | 6 | `small_exact_b3` 复增益 |
| `tightness_certificate` | **0** | — |
| `inner_optimum_not_certified` | **0** | — |

**`tightness_certificate` 0 次执行**，与 R1.1 的情况相同。它排在扫描之前作为 `O(B)`
快速通道，但真实噪声下三角界几乎从不取等。这是**未消除的覆盖缺口**（§6 第 2 项）。

### 2.4 界的有效性

54 条记录上 `n_bound_invalid` 合计 **0**，`n_bound_nonfinite` 合计 **0**。
即本批数据没有触发 subnormal / overflow 退化路径——那些路径由 §4.4 的构造性测试覆盖，
不是由本批数据覆盖。**这一区分必须写明**，否则"0 次无效"会被误读成"退化路径已验证"。

---

## 3. 确定性并列与 tie-break（任务书 §8.2）

R1.1 的 `tie_record` 构造给出 `J*` **精确相等**而 `U_1` **严格不等**的记录级实例
（`B = M = 2`，`x = 1`，故 `c_{k,r} = y_{k+r}` 逐位精确）：

| 增益 | `J*`（精确有理数） | `U_1(k_small)` | `U_1(k_large)` | tied_ks |
|---|---|---|---|---|
| complex | `49` | 49.0 | 50.0 | `(3, 4, 12)` |
| positive_real | `49/2` | 24.5 | 49.0 | `(3, 4, 11, 12)` |

降序搜索**先访问 `k_large`**（界更松），因此"返回第一个解出的窗口"的实现会给出
`k_large`。三方结果：

| 方法 | complex | positive_real |
|---|---|---|
| 全窗口 Exact ML | `k=3` | `k=3` |
| legacy B1 | **`k=12` ❌** | **`k=11` ❌** |
| R1.1 | `k=3` ✅ | `k=3` ✅ |
| **R1.2** | **`k=3` ✅ `CERTIFIED_TIED_MIN_K`** | **`k=3` ✅ `CERTIFIED_TIED_MIN_K`** |

R1.2 额外断言（`test_exact_tie_with_different_upper_bounds_returns_smallest_k`）：
**先证并列存在**（`intended_pair_both_tied`、`u1_differs`、`larger_k_has_larger_u1`、
`n_tied_windows ≥ 2`），再断言 `r.k == min(tied_ks) == smallest_tied_k`、
`set(r.tied_ks) == 构造的 tied 集`、`Fraction(explained_exact) == j_star_exact`、
且所有并列窗口都**确实被求解**（未被非严格比较剪掉）。

先证前提再证结论，是因为 R1.1 的 240 条 campaign 记录里 `n_tied_windows` 恒为 1，
其 `if tied: assert ...` 形式的断言**从未执行过**却报告为通过（§2.3 禁止的空洞通过）。

### 3.1 float64 无法分辨、精确有理数可以分辨

`M=1, x=1`，`y₁ = 1`，`y₂ = 1 + i·2⁻³⁰`：

```
J*₁ = 1                     J*₂ = 1 + 2⁻⁶⁰         （精确有理数，严格不等）
float(J*₁) == float(J*₂)                            ← float64 完全看不见
float_down(J*₁) == float_down(J*₂)                  ← 有向舍入也看不见
R1.1 → UNRESOLVED（检测到 incumbent 跟踪不一致，但无法纠正）
R1.2 → CERTIFIED_UNIQUE, k = 2, tied_ks = (2,)      ← 返回真正更优的窗口
```

这是审计发现 **C-4 的可执行版本**：incumbent 由 float64 下界选出、并列集由精确有理数
算出，两套判据不同源时会返回次优窗口。此前只能论证它"结构上可能"（`B=2` 高斯整数
并列强制 `ΣT` 相同，392 组全为 14，故现有夹具不触发）；现在有了真实触发的记录。

---

## 4. 测试覆盖（报告要求第 9 项）

### 4.1 数量与构成

```
python -m pytest tests/joint_w_m_optimization -q
6452 passed in 102.88s        ← 零失败
```

| 来源 | 项数 |
|---|---|
| Stage 1–3A 既有 | 6215 |
| Stage 3B | 35 |
| Stage 3B-R1 | 41 |
| Stage 3B-R1.1 | 53 |
| **Stage 3B-R1.2（本轮新增）** | **108** |
| 合计 | **6452** |

R1.1 的测试文件被修改了**两处**，且都是任务书 §6 点名要求整改的：
`assert ... or True` 恒真断言（§6.1）与 `hash()` 派生种子（§6.2）。
**R1.1 的研究代码、报告与结果逐字节未改。**

### 4.2 §6.3 要求的 15 类测试对照

| # | 要求 | 覆盖测试 | 状态 |
|---|---|---|---|
| 1 | 原始 binary64 下精确 `E_x` 对照 | `test_exact_e_x_is_not_the_float_energy` | ✅ |
| 2 | 原始 binary64 下精确相关量对照 | `test_exact_correlation_row_matches_the_defining_sum`、`test_float_correlation_differs_from_exact_but_stays_inside_the_bound` | ✅ |
| 3 | 复增益 Exact Phase Sweep vs `4^B` 逐窗口 | `test_inner_solver_matches_enumeration_on_real_window[...]`（`B=1..6` × 全部窗口） | ✅ |
| 4 | 正实增益闭式解 vs 穷举逐窗口 | 同上 + `test_positive_real_closed_form_matches_complex_enumeration`、`..._is_exact_for_beyond_enumeration_range`（`B=12`） | ✅ |
| 5 | B1 与全窗口 Exact ML 逐记录一致 | `test_r1_2_matches_full_window_exact_ml_and_exact_truth`（5 分段 × 2 增益 × 3 SNR）、`test_production_geometry_b16_is_certified_not_unresolved` | ✅ |
| 6 | 所有剪枝决策的上下界方向 | `test_every_prune_decision_is_strict_and_correctly_directed`、`test_upper_envelope_bounds_the_exact_objective_of_every_window`、`test_modulus_upper_is_outward_and_tighter_than_the_naive_form` | ✅ |
| 7 | `B>8` tightness certificate 正例与反例 | `test_tightness_certificate_positive_case_beyond_b_eight`（`B=10`）、`..._negative_case_...`、`..._rejects_an_infeasible_sequence` | ✅ |
| 8 | `B>8` 区间重叠 / 无法认证的真实记录 | `test_disabling_the_sweep_degrades_to_unresolved_rather_than_fake_certifying`（生产几何，`UNRESOLVED` + `not_certified`） | ✅ |
| 9 | 数学并列但上界不同的记录 | `test_exact_tie_with_different_upper_bounds_returns_smallest_k` | ✅ |
| 10 | 极接近但不相等的目标值 | `test_two_windows_whose_objectives_float64_cannot_separate`（差 `2⁻⁶⁰`） | ✅ |
| 11 | 重复事件与零相关分量 | `test_repeated_event_points_are_deduplicated_exactly`、`test_zero_correlation_components_contribute_nothing_and_no_event`、`test_all_zero_correlation_row_is_a_total_tie` | ✅ |
| 12 | NaN / Inf / overflow / underflow / subnormal | `test_non_finite_and_overflowing_inputs_are_refused`（4 例）、`test_subnormal_input_degrades_to_exhaustive_exact_solving_not_to_a_guess`、`test_unsupported_dtype_and_shape_are_refused`、`test_bound_function_flags_degenerate_magnitudes_instead_of_returning_a_number` | ✅ |
| 13 | 非等长分段与短尾段 | `test_non_uniform_and_short_tail_segmentations`（4 组 × 2 增益，含 `[7,3,5,1]`、`[1,1,1,9]`、`[2,9,2,9,2]`） | ✅ |
| 14 | 两种增益模型分别验证 | `test_the_two_gain_models_give_different_optima_and_different_gauge_rules`、`test_reported_gain_is_exact_and_reproducible_from_the_raw_input` | ✅ |
| 15 | 不同累加顺序下的误差界覆盖 | `test_error_bound_covers_five_independent_accumulation_orders`（5 条路径） | ✅ |

**小规模全枚举对照**（§8.1 末段要求）：`B ≤ 8` 时对**全部窗口 × 全部 `4^B` 序列**
穷举，验证最优时延、最优序列、最优目标值、所有剪枝决策与最终认证状态——
即 `test_r1_2_matches_full_window_exact_ml_and_exact_truth` 里的 `_all_windows_exact`。

### 4.3 测试质量的自我约束

三个"守卫测试"用来防止本文件退化成 R1.1 那种样子：

| 守卫 | 机制 | 防的是什么 |
|---|---|---|
| `test_no_tautological_assertions_in_this_file` | **AST** 遍历所有 `Assert` 节点，拒绝 `Constant(True)` 与含 `True` 操作数的 `BoolOp`，并拒绝 `if False else` 死表达式 | `assert X or True`（R1.1 有） |
| `test_seeds_are_literal_and_the_test_is_reproducible_across_processes` | **AST** 查找任何 `hash(...)` 调用；断言种子表是字面整数、互不相同、且覆盖所有用到的 `(gain, snr)` | `hash(str)` 派生种子（R1.1 有） |
| `test_float_aggregation_inventory_is_still_complete` | 断言 float64 聚合清单恰好是 3 项 | 新增未加界的 float 聚合 |

**为什么用 AST 而不是字符串搜索**：第一版用 `assert " or True" not in src`，
结果匹配到了这条测试**自己的 docstring**，因为写着"R1.1 shipped `assert ... or True`"
而失败——为一个错误的理由失败。文本搜索还会被"改到不再匹配"的方式悄悄绕过。
AST 检查看的是语法结构，改不掉也躲不开。

**断言方向而非接近程度**：所有界测试都断言 `S_lo ≤ S_exact ≤ S_hi`，参照是
`Fraction` 精确值。`assert abs(a-b) < tol` 对"落在错误一侧但很接近"的界同样通过，
而那是唯一真正致命的失败模式。

---

## 5. 复杂度（报告要求第 4、6 项）

| 阶段 | 复杂度 | 作用域 | 说明 |
|---|---|---|---|
| 全窗口相关 | `O(L·M)` | 全部 `L` | B1 **不能**省掉这一步 |
| 相关误差界 | `O(L·M)` | 全部 `L` | 同上，Python 层按 block 循环 |
| `Σ\|c\|` 上界 | `O(L·B)` | 全部 `L` | 向量化 |
| 排序 | `O(L log L)` | 全部 `L` | |
| float 相位扫描 | `O(B log B)` 摊还 | **仅已解窗口** | 只用于产生候选序列 |
| 精确相关提升 | `O(M)` 有理运算 | **仅已解窗口** | |
| 内层精确最优（正实） | `O(B)` 有理运算 | 仅已解窗口 | 任意 `B` |
| 内层精确最优（复，`B≤8`） | `O(4^B)` 有理运算 | 仅已解窗口 | 独立 oracle |
| 内层精确最优（复，`B>8`） | **`O(B²)`** 有理运算 | 仅已解窗口 | `t=tan φ` 有理扫描 |
| tightness 判据 | `O(B)` 有理运算 | 仅已解窗口 | 快速通道 |

**B1 减少的是精确调制求解次数，不是全部窗口的相关计算**——这一点在 Stage 3A 已确立，
R1.2 未改变。`n_windows_scored` 恒等于 `L`。

**有理数运算的常数因子不可忽略**：位宽随输入增长。生产记录 `B=16, M=320` 上，
最优值的分子 **322 位**、分母 **311 位**。这是 `O(B²)` 之外真实成本的来源。

---

## 6. 性能与认证率（报告要求第 10 项）

### 6.1 四方墙钟时间（每 cell 中位数，3 条记录）

| cell | B | L | Exact ML | legacy B1 | R1.1 certified | **R1.2 certified** | R1.2 / Exact ML |
|---|---|---|---|---|---|---|---|
| `production_b16` complex | 16 | 2881 | 102.20 ms | 3.96 ms | 9.53 ms | **33.46 ms** | **0.33×（快 3.1×）** ✅ |
| `production_b16` positive_real | 16 | 2881 | 2.67 ms | 2.29 ms | 7.97 ms | **21.66 ms** | **8.12× 更慢** ❌ |
| `nonuniform_short_tail` complex | 14 | 321 | 10.99 ms | 1.21 ms | 2.27 ms | **20.48 ms** | 1.86× 更慢 ❌ |
| `nonuniform_short_tail` positive_real | 14 | 321 | 0.52 ms | 0.51 ms | 1.82 ms | **14.28 ms** | 27.32× 更慢 ❌ |
| `samplewise_b32` complex | 32 | 289 | 35.01 ms | 2.34 ms | 9.70 ms | **76.82 ms** | 2.19× 更慢 ❌ |
| `samplewise_b32` positive_real | 32 | 289 | 0.36 ms | 0.39 ms | 9.75 ms | **16.31 ms** | **45.19× 更慢** ❌ |
| `small_exact_b3` complex | 3 | 34 | 0.48 ms | 0.41 ms | 1.36 ms | **2.61 ms** | 5.45× 更慢 ❌ |
| `small_exact_b3` positive_real | 3 | 34 | 0.12 ms | 0.13 ms | 1.11 ms | **0.66 ms** | 5.41× 更慢 ❌ |

**如实报告：R1.2 只在 1/8 个 cell 上比全窗口 Exact ML 快。**

三条必须一起读的解释，缺一条就会误读这张表：

1. **正实增益的参考算法太快了。** 它有 `O(B)` 闭式解且完全向量化，
   `samplewise_b32` 下只要 0.36 ms。任何逐窗口做有理数运算的认证都不可能赢。
   **这不是 R1.2 变慢了，是参照本来就便宜。**
2. **复增益的参考算法很慢**（`O(L·B²)` 批量相位扫描，生产几何 102 ms），
   所以那里 B1 + 精确认证仍能把总时间压到 1/3。
3. **R1.2 相对 R1.1 慢 2–8 倍**，增量几乎全部来自已解窗口的精确提升
   （`exact_lift_s`）与更紧但更贵的误差界（`bound_s`）。买到的是
   **内层认证率从 12/54 升到 54/54**。

### 6.2 六（九）段时间分解

`production_b16 | complex`，中位数，单位 ms：

| 段 | 时间 | 占比 | 作用域 |
|---|---|---|---|
| `correlation_s` | 1.586 | 4.7% | 全部 `L` |
| `bound_s` | **10.621** | **31.7%** | 全部 `L` |
| `sort_s` | 0.214 | 0.6% | 全部 `L` |
| `exact_solve_s`（float 相位扫描） | 1.025 | 3.1% | 仅已解窗口 |
| `exact_lift_s`（精确相关 + 精确内层最优） | **15.576** | **46.5%** | 仅已解窗口 |
| `certify_s` | 0.010 | 0.0% | 一次 |
| `exact_e_x_s` | 3.005 | 9.0% | 一次 |
| `norm2_s` | 0.063 | 0.2% | 一次 |
| `other_s`（未归账余量） | 0.621 | 1.9% | — |
| **`total_s`** | **33.462** | 100% | |

**分解按构造完整**：`other_s = total_s − Σ(其余各段)`，测试
`test_timing_decomposition_is_complete_by_construction` 断言求和与 `total_s`
相差 `< 1e-12`，且 `other_s` 不超过总量的 10%。

这条不是形式主义。R1.2 自己的第一版把精确 `‖y‖²` 放在所有计时段之外，
结果 **51.4 ms 的运行里有 28 ms 无从归账**——表上看不见，比慢更糟。
改成有界 float 后该段降到 **0.063 ms**（原 26.2 ms，**快 416 倍**），
且仍然严格（`err/s = 3.6e-13`，见审计报告 §8.3）。

两个可优化点，本轮未做：

* **`bound_s` 占 31.7%，是第二大项**，而相关量本身只要 1.586 ms（6.7× 之差）。
  它对全部 `L` 个窗口按 block 做 numpy 切片累加，外加本轮新增的 `underflow` 掩码。
* **`exact_e_x_s` 占 9.0%**，且它是**每条记录都要重算的常量**（只依赖 `x`），
  跨记录完全可以缓存。

### 6.3 峰值内存（独立子进程探针）

`production_b16`，`M=320, N=3200, L=2881`。每格是一次**全新解释器**里的单次运行，
报告 OS 自己的峰值工作集减去解释器基线（可归因峰值）。

| SNR | 增益 | Exact ML | legacy B1 | R1.1 | **R1.2** |
|---|---|---|---|---|---|
| −4 dB | complex | 14.30 MiB | 4.42 MiB | 6.15 MiB | **6.50 MiB** |
| −4 dB | positive_real | 4.80 MiB | 4.05 MiB | 6.38 MiB | **6.47 MiB** |
| 0 dB | complex | 14.52 MiB | 4.26 MiB | 6.11 MiB | **6.31 MiB** |
| 0 dB | positive_real | 4.98 MiB | 4.02 MiB | 6.19 MiB | **6.38 MiB** |

**R1.2 相对 R1.1 只多 0.2–0.4 MiB**，且两者都远低于全窗口 Exact ML 的复增益峰值
（14.3–14.5 MiB，因其批量相位扫描需要 `O(chunk·B²)` 临时量）。
精确有理数算术是**时间**开销，不是**内存**开销——`Fraction` 只在已解窗口上出现，
生产几何下只有 1 个窗口。

**为什么用子进程而不是 `tracemalloc`**：Stage 3B 犯过这个错——`tracemalloc`
挂在计时区间内会 hook 每次分配，把一个预飞测得 1.85 s 的配置测成 **5.66 s**（3×膨胀），
那个数字差点被当成运行时间发布。计时与内存因此**分成两趟**测量。

### 6.4 认证率

| 指标 | R1.1 | **R1.2** |
|---|---|---|
| 记录数 | 54 | 54 |
| `CERTIFIED_UNIQUE` | 48 | **54** |
| `CERTIFIED_TIED_MIN_K` | 0 | 0（本批无并列记录） |
| `UNRESOLVED` | 6 | **0** |
| **内层最优性已证** | **12 / 54（22%）** | **54 / 54（100%）** |
| 与 Exact ML 的 `k` 一致 | 54 / 54 | 54 / 54 |
| 界无效窗口 | 无此机制 | 0 |

**R1.1 的 48 个 `CERTIFIED_UNIQUE` 里只有 12 个是真认证。**
认证率的提升与正确性的提升在本轮同时发生，但这不是巧合：
R1.1 的高认证率正是它**不检查内层最优性**的结果。

### 6.5 未为了认证率或速度放宽任何条件

按任务书 §9 的要求逐条自查：

* 上界 `U_upper`：推导修正后**变紧了**（2.57× → 1.29×），不是变松。
* 下界 `J_lower`：改为 `float_down(精确 J*)`，比 R1.1 的 float 内向下包络**更高**，
  但它是**精确值**的向下取整，健全性不依赖误差模型。
* 剪枝判据：严格 `<` 未变；新增"界无效则不得剪枝"，这是**收紧**。
* 浮点误差界：`gamma_{q−1}` → `gamma_{2q−1}`（模型修正）；`np.spacing` → 有向外舍入的
  平方 + 单次 `sqrt`（消除未覆盖的 `hypot` 误差）。
* `UNRESOLVED` **没有**被静默转换：`allow_exact_sweep=False` 时实测返回
  `UNRESOLVED` + `safety_level="not_certified"`，且理由字符串点名是哪个开关被关掉。
* 只报告成功认证的记录？**没有**：§2.4 明确写出 `n_bound_invalid = 0` 是
  "本批数据未触发退化路径"，而非"退化路径已验证"。

---

## 7. 遗留问题

见 `STAGE3B_R1_2_MATHEMATICAL_AUDIT.md` §12（8 项）。其中与本报告直接相关的三条：

1. **性能**：7/8 个 cell 慢于全窗口 Exact ML（§6.1 表）。这是精确认证的固有代价，
   不是实现瑕疵；但意味着**R1.2 不能作为生产求解器**，只能作为正确性参照与认证工具。
   若 SPL 要主张计算收益，可用的只有"生产几何 + 复增益"这一格（3.1×）。
2. **`tightness_certificate` 0 次执行**（§2.3），与 R1.1 相同的覆盖缺口未消除。
3. **`UNRESOLVED` 未被真实数据触发**（54/54 全部认证成功）。该分支目前只有
   "显式关闭扫描"的测试与逻辑夹具覆盖。**与 R1.1 的处境相反，但同样是缺口**：
   一个从未被真实数据走到的分支，只有测试证据，没有经验证据。

