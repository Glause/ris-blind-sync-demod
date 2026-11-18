# Stage 3B-R1.2 — 数值认证报告 (STAGE3B_R1_2_NUMERICAL_CERTIFICATION_REPORT)

**分支** `research/joint-w-m-optimization` · **起始 HEAD** `f1261f09`（任务书给定值，`ls-remote` 核实）
**代码** `stage3b_r1_2/{interval_sum,correlation_bounds,exact_rational,exact_phase_sweep,certified_bnb}.py`
**对应任务书** §4（相关量误差界）、§5（全局最优性认证）、§7（边界数值处理）
**前置** 请先读 `STAGE3B_R1_2_MATHEMATICAL_AUDIT.md`；本报告的推导细节在其 §4–§8，此处只给**验证证据与结论**。

---

## 0. 结论先行

**R1.2 达到了任务书要求的认证级别**，且级别名称必须说准确：

> **精确有理数认证（exact rational certification）**，在 IEEE-754 binary64 输入上，
> 从原始 `x, y` 到返回的 `(k, b)` 全链路；float64 只用于**上界**，且每个上界都有
> 对应实际执行路径的推导误差界。

这**强于** R1.1 的"区间算术 + 精确有理数"，因为 R1.1 的精确有理数作用在 float 输入上
（审计 A-1）。也**强于** Stage 3B 的"有向舍入区间"，因为 R1.2 的判决量根本不是区间而是精确值。

三条支撑性结论：

1. **不再依赖 `math.fsum`。** R1.1 的内向下包络建立在"fsum 是正确舍入的"这一
   **CPython 实现性质**上，而非 IEEE-754 条款。任务书 §4 明确禁止仅凭注释接受它。
   R1.2 全包**零处** `fsum` 调用（AST 校验，见 §3）。
2. **相关量误差界重新对齐到实际执行路径**，修正后**更紧**：保守倍数从 2.57× 降到
   **1.29×**，3300 个 `(window, block)` 对上**零违反**。
3. **退化幅值从"计数"变成"强制"**：subnormal / overflow 现在使对应窗口的界失效，
   失效窗口改为精确求解而非信任其界。

**同时必须报告的负面结论**：认证的代价是速度。R1.2 在 8 个测试 cell 中**有 7 个慢于
全窗口 Exact ML**，最坏慢 **45.2×**。详见 `STAGE3B_R1_2_END_TO_END_REPORT.md` §10。

---

## 1. 认证链路的九个环节及其证据

任务书要求"必须证明从原始输入、相关计算、离散求解、incumbent 更新、窗口剪枝直到
最终返回结果，整条执行链都满足安全性要求"。逐环节列出：

| # | 环节 | 数值性质 | 证据 |
|---|---|---|---|
| 1 | 原始输入 `x, y` | binary64 = 精确二进有理数 | `fr()` 禁止十进制字符串路径；`Fraction(float)` 逐位精确 |
| 2 | `E_x` | **精确有理数** | `exact_e_x`；实测与 `float(pulse_energy(x))` 差 1.84e-17 相对 |
| 3 | 全窗口相关 `c~` | float64，误差由 (★) 界定 | 3300 对 0 违反，保守 1.29×（§2.1） |
| 4 | 上界 `U_upper` | 外向 float | 全部窗口 × 2 增益 `float(J*) ≤ U_upper` **0 违反**（§2.2） |
| 5 | 排序 | `np.argsort(-upper, kind="stable")` | 降序 ⇒ 剩余集最大值 = 当前窗口；并列时较小 `k` 优先 |
| 6 | 内层求解（候选 `b`） | float64 相位扫描 | 只用于**产生候选序列**，其数值不进入任何判决 |
| 7 | 已解窗口精确提升 | `c_k` 从原始 `x,y` 用 `Fraction` 重算 | `exact_correlation_row`；与逐字面定义式求和一致（测试） |
| 8 | 内层最优 `J*_k` | **精确有理数** | 三条路径，任意 `B`（§2.3） |
| 9 | incumbent / 剪枝 / 终判 | `float_down(精确 J*)` 与精确有理数比较 | 同源，见 §2.4 |

**关键点**：第 6 步的 float64 结果**只用于提出候选**。它的数值可能是错的（R1 测到可高
1 ulp），但候选序列一经提出，其目标值就在第 7–8 步用精确算术**重新计算并证明最优**。
所以 float64 求解器的数值误差不进入认证链——这正是 R1.1 缺失的隔离。

---

## 2. 各项验证的实测结果

### 2.1 相关量误差界

参照是 `Fraction` 精确相关量（从原始 binary64 直接算），**不是** mpmath 的 50/60 位近似——
后者本身是舍入的，用它当"真值"会把参照的误差算进被测量。

| 界 | 比较对数 | 违反 | 最坏 `err/bound` | 保守倍数 |
|---|---|---|---|---|
| R1 `gamma_{q+3}·ΣT_i` | 3300 | 0 | 0.3890 | 2.57× |
| **R1.2 `gamma_{q+1}(1+gamma_{2q−1})·ΣT_i`** | 3300 | **0** | **0.7780** | **1.29×** |

覆盖的配置：`(2,3,2)`、`(3,3,3,3)`、`(1,)×6`、`(8,8,8,8)`、`(5,4,5,4,3)` × 2 增益 × 3 SNR。

**累加顺序覆盖（任务书 §6.3 第 15 类）**：同一数学量用 **5 条独立路径**计算，
界必须同时覆盖全部：

| 路径 | 实现 |
|---|---|
| `fast` | `fast_block_correlations`（`np.correlate`，生产路径） |
| `model` | `model.block_correlations`（零填充掩码） |
| `at` | `block_correlations_at`（单窗口） |
| `subset` | `block_correlations_subset`（候选子集） |
| `reversed` | 显式 Python 循环，块内**逆序**累加 |

结果：**全部 0 违反**（`test_error_bound_covers_five_independent_accumulation_orders`）。

**Gap 1 的定量确认**：`Σ T_i` 的 float 累加对 `gamma_{q−1}` 的最坏比值为 **1.5968 > 1**
（即该模型被实际数据违反），对 `gamma_{2q−1}` 为 **0.5323**（正确模型，余量约 2 倍）。

### 2.2 上界外向性

`float(J*_k) ≤ U_upper(k)`，对全部 `L` 个窗口、两种增益模型逐一核验
（`test_upper_envelope_bounds_the_exact_objective_of_every_window`）：**0 违反**。

`|c_exact| ≤ modulus_upper(c~, err)` 的紧度实测：

| 形式 | 最坏 `mu/\|c_exact\|` | 违反 | 生产影响（B=3, 0 dB 求解窗口数） |
|---|---|---|---|
| `\|Re\|+\|Im\|+2err`（无开方，已否决） | 1.414204 | 0/124 | 4 |
| **平方有向外舍入 + 单次 `sqrt`（采用）** | **1.000000** | **0/124** | **1** |

`sum_of_moduli_upper` 在 31 个窗口上 **0 违反**。

### 2.3 内层精确最优：三条路径 × 独立 oracle

| 路径 | 适用 | 独立参照 | 结果 |
|---|---|---|---|
| `enumerated_4^B` | 复增益 `B ≤ 8` | 自身即 oracle | — |
| `exact_rational_phase_sweep` | 复增益**任意 `B`** | `4^B` 穷举 | **137 例 0 失配**（`B=1..7`，含全零块、`t=0` 事件、`±2^-40` 抵消、`10^12` 动态范围） |
| 同上 | 同上 | 稠密 float `φ` 扫描（40 万点，独立代码） | 一致到 **4e-13 – 3.5e-15**（即参照自身的离散化误差） |
| 同上 | 复增益 `B=16` 真实记录 | `phase_sweep.exact_phase_sweep(...).value²` | **相对差 0.00e+00** |
| `closed_form_positive_real` | 正实增益**任意 `B`** | `4^B` 穷举 | **0 失配**（`B=1..5` 逐窗口）；`B=12` 上与手工逐坐标最大值精确相等 |

**事件点的精确性**：`B=12` 随机有理相关行产生 12 个事件点，全部为 `Fraction`、
全部 `> 0`，且每个都精确满足某个块的 `|R_r| = |I_r|`（交叉相乘验证，无容差）。

**重复事件**：6 个完全相同的块 → **1** 个事件点（精确去重，非容差合并）。

### 2.4 剪枝方向与 incumbent 一致性

* **严格性**：每个 `action == "stop"` 的决策记录都断言 `margin > 0` 且
  `u_upper < incumbent_lower`（`test_every_prune_decision_is_strict_and_correctly_directed`）。
* **不误剪真最优**：对 `B ≤ 8` 的记录，穷举**全部 `L` 个窗口**的精确 `J*`，
  断言每个被剪掉窗口的 `J*` **严格小于**胜者的 `J*`。
* **同源**：剪枝读 `float_down(_best_exact(best))`，终判比 `_best_exact(best)`，
  返回用 `best.k`——同一个 `best` 对象，同一个精确有理数。

**float64 无法分辨、精确有理数可以分辨的构造**（审计 C-4 的可执行版）：
`M=1, x=1`，`y₁ = 1`，`y₂ = 1 + i·2⁻³⁰`，则

```
J*₁ = 1              J*₂ = 1 + 2⁻⁶⁰
float(J*₁) == float(J*₂)                    ← float64 看不见差别
float_down(J*₁) == float_down(J*₂)          ← 有向舍入也看不见
R1.1 → UNRESOLVED（检测到 incumbent 跟踪不一致）
R1.2 → CERTIFIED_UNIQUE, k = 2              ← 返回真正更优的窗口
```

### 2.5 平台保证：核实而非引用

任务书 §4 要求"必须核实 Python 和实际运行平台的保证"。两条被核实的性质：

| 性质 | 谁依赖它 | 核实方式 | 结果 |
|---|---|---|---|
| `float(Fraction)` 正确舍入到最近 | `float_down` / `float_up` | 4000 个随机有理数（含跨 2 的幂、需多位有效数字、极小/极大），检查两个相邻 float 是否**都不比它更近** | **0 例非最近**，`correctly_rounded=True` |
| `np.sqrt` 正确舍入 | `modulus_upper` | IEEE-754 **强制要求** `sqrt` 正确舍入（五个基本运算之一，与 `exp`/`sin` 不同） | 标准保证，非实现细节 |

`math.fsum` 的正确舍入**只是 CPython 实现性质**，故 R1.2 不用它。

---

## 3. 对 `math.fsum` 的处置（任务书 §4 第 4 项）

### 3.1 决定：不使用，并用测试锁死

`interval_sum.verify_no_fsum_dependency()` 用 `ast` 解析 `stage3b_r1_2/*.py`，
统计两类东西：任何名字以 `fsum` 结尾的**调用**，以及任何对
`stage3b_r1_1.interval_sum`（其健全性依赖 fsum）的**导入**。

```
n_fsum_calls                 : 0
n_r1_1_interval_sum_imports  : 0
independent_of_fsum          : True
```

`test_r1_2_does_not_depend_on_math_fsum` 断言这三项。
**注释说"我们不用 fsum"会在有人加了一处之后就烂掉**；AST 检查不会。

### 3.2 R1.2 全部 float64 聚合的清单（封闭且被测试锁定）

| 位置 | 表达式 | 覆盖它的界 |
|---|---|---|
| `certified_norm2` | `np.sum(y.real**2 + y.imag**2)` | `gamma_{N+1}·S`，作为 `y_norm2_abs_err` 返回 |
| `sum_of_moduli_upper` | `m.sum(axis=1)` | `gamma_{B−1}` 膨胀（各项非负，故 `Σ\|r\| = Σr`） |
| `fast_block_correlations` | `np.correlate`（外部） | `correlation_error_bound_r12` |

`R12_FLOAT_AGGREGATIONS` 是这份清单的**数据形式**，
`test_float_aggregation_inventory_is_still_complete` 断言它恰好是这 3 项——
将来有人加第 4 个聚合而不推导界，测试会失败，而不是让它悄悄溜进去。

### 3.3 有符号求和：不近似，直接精确

任务书 §3 举的反例 `r = (1e16, −1e16, 1)`（真和为 1，顺序累加得 0，
而 `gamma_3·|0| = 0`）说明：**与结果幅值成正比的误差项在抵消时失效**。
R1.1 的对策是 `fsum`（正确舍入，故不需膨胀）。R1.2 的对策更强：

> **所有需要处理抵消的求和都在 `Fraction` 里做**，不存在舍入，因而不需要误差项。

具体地：`b^H c`、`Σ T_i` 之外的所有判决量、`E_x`、`‖x‖²`、内层目标值——
全部精确。剩下两处 float 求和（`‖y‖²` 与 `Σ|c|`）的项**都是非负的**，
不存在抵消，`gamma` 形式在此是紧的而不仅仅是成立的。

`sum_nonneg_outward` 显式**拒绝**含负项的输入（抛 `IntervalError`），
理由写进异常消息：抵消下相对形式不健全，应当精确计算而不是加宽界。
300 组随机非负求和对 `Fraction` 精确和验证：**0 违反**。

---

## 4. §7 边界数值的处置矩阵

| 输入 | R1 / R1.1 行为 | R1.2 行为 | 判定 |
|---|---|---|---|
| NaN（实部或虚部） | `_validate` 拒绝 | `CertificationError` | ✅ |
| ±Inf | 同上 | `CertificationError` | ✅ |
| `complex64` / `float32` | 拒绝 | `CertificationError`，理由说明误差模型只对 53 位尾数成立 | ✅ |
| `N < M` | 拒绝 | `CertificationError` | ✅ |
| 空 `y` / 空 `x` | 部分路径静默 | `CertificationError` | ✅ |
| overflow（`1e308`） | 界变 `inf`，**静默进入 `argsort`**，把最不可信的窗口排到最后 | `CertificationError`（精确 `E_x ≈ 1e616` 无法进 binary64）；即使界为 `inf` 也**安全**：`inf` 在严格 `<` 下恒假 ⇒ 该窗口必被精确求解 | ✅ |
| underflow（乘积冲刷为 0） | 未检测 | `underflow` 掩码：非零因子乘出 0 ⇒ 界无效 ⇒ 改精确求解 | ✅ |
| subnormal 记录 | 返回有限的 `4.94e-324` 界，**无任何标志** | 界标为无效 ⇒ `pruned = 0, solved = L` ⇒ 退化为全窗口穷举精确求解，仍正确认证 | ✅ |
| 空块（`Σ T_i` 精确为 0） | — | `e = 0` 是**紧界**，有效；不外向舍入成 subnormal（见下） | ✅ |
| `E_x → 0` | `e_x_iv.lo ≤ 0` 时抛 | `float_down(E_x) ≤ 0` 时抛 | ✅ |
| 非法 QPSK 符号 | 拒绝 | `CertificationError`，拒绝为不可行序列发放下界 | ✅ |
| 维度不匹配 | 拒绝 | `CertificationError` | ✅ |

**本轮新修的一个自身缺陷（值得单独记录）**：第一版把 `acc == 0` 的块也做了
`nextafter(0, +inf)`，得到最小 subnormal `4.94e-324`，随即被自己的 subnormal 检查
判为无效。后果是**含尾随零的普通记录**上 3/18 个 `(window, block)` 被误标，
这些窗口因此永远无法被剪枝。修法：`acc == 0` 意味着该块所有 `T_i` 精确为 0，
精确相关量与误差都是 0，`e = 0` 是**紧界**，不应外向舍入。
`np.where(acc > 0.0, np.nextafter(e_raw, inf), 0.0)`。
同时区分了"真 underflow"（非零因子乘出 0，必须标无效）与"真零"（有效）。

**核心原则**：这些情形下**绝不**"静默跳过误差检查后继续返回 certified"。
要么明确抛异常，要么使界失效并退化为精确求解——两条路都不会产生假认证。

---

## 5. 遗留的数值风险

1. **`(★) 依赖 `np.correlate` 的累加实现。** 当前对一切已知路径保守（FMA 与 pairwise
   只会减小真实误差），但代码不在运行时断言 numpy 版本或实现。5 条累加路径的测试
   提供了可检测性，不提供自动阻止。
2. **`gamma_{B−1}` 对 pairwise 求和是过覆盖**（真实界 `gamma_{⌈log2 B⌉}`）。
   方向安全，但在 `B=320` 上浪费约 5 个数量级的紧度。未优化，因为 `Σ|c|` 不是瓶颈。
3. **`‖y‖²` 是本轮唯一"有界近似"取代"精确"的地方**（§8.3 of 审计报告）。
   理由是它不参与判决。若将来有指标依赖 `residual` 的**精确**值，必须改回精确提升
   并接受 26 ms/记录 的代价。
4. **`n_tied` 语义在路径间不一致**（逐坐标并列度之积 vs 全窗口最优序列总数）。
   不影响 `J*` 与窗口级并列判定，但跨方法比较该数字前必须先看 `inner_method`。
