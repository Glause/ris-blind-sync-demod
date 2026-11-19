# Stage 3B-R1.4.1 数值环境契约补齐报告

**分支** `research/joint-w-m-optimization`
**基线 HEAD** `7ddf21660e990ba77b0484150d1e62ca88091e87`（开始时已重新 fetch 核实，本地与远程 0/0）
**目录** `research/joint_w_m_optimization/stage3b_r1_4_1/`
**测试** `tests/joint_w_m_optimization/test_stage3b_r1_4_1.py`（24 项）
**约束** R1.4 及更早历史文件**零修改**；R1.4 的数值结果**逐字段保持可复现**。

---

## 0. 结论摘要

| 任务 | 结论 | 性质 |
|---|---|---|
| §2.1 CPU 架构门禁 | 支持集收窄为 **{AMD64, x86_64} × {Windows} × CPython 3.12/3.13 × numpy 2.x**；ARM64 等**即使全部数值探针通过也拒绝认证** | 新增拒绝条件 |
| §2.2 减法/除法探针 | **25** 项，0 失败；期望值由**独立精确有理数 oracle** 推导；判别表 11/11/8/6，正对照 0 | 新增运行时门禁 |
| §2.3 Fraction tie 方向 | **61** 个用例，0 错；其中 **22** 个能区分 ties-to-away（最近性检查做不到） | 新增运行时门禁 |
| §2.4 历史保护 | R1.4 源码未改；R1.4.1 在支持平台上**逐字段等于** R1.4 | 包装层 |
| 环境总体 | `certifiable = True`，`failures = ()`，内嵌 R1.4 契约亦 `True` | 可认证 |

**本轮修正了 3 处我自己引入的错误**（§6），其中 1 处是 oracle 的符号零处理、1 处是中点期望值奇偶判断写反、1 处是测试断言把"不能区分"写成"能区分"。

---

## 1. 运行环境与支持集声明

### 1.1 实测环境

```
machine               : AMD64
system                : Windows
platform              : Windows-10-10.0.19045-SP0
python_implementation : CPython
python_version        : 3.12.9
numpy                 : 2.4.3
```

### 1.2 支持集（刻意收窄，不扩大）

```python
SUPPORTED_MACHINES   = frozenset({"AMD64", "x86_64"})
SUPPORTED_SYSTEMS    = frozenset({"Windows"})
SUPPORTED_PYTHON     = ((3, 12), (3, 13))
SUPPORTED_NUMPY_MAJOR = (2,)
```

**为什么架构必须成为拒绝条件**：R1.4 的 `sqrt` 正确舍入依据是两条腿——IEEE-754 clause 5.4.1 **要求** `sqrt` 正确舍入，以及 x86-64 上 SSE2 是架构强制、`sqrtsd` 实现之。第二条腿只在 x86-64 上成立。

R1.4 的 `run_environment_contract()` 把 `platform.machine()` **记录**进 `platform_info`，却从不让它使 `certifiable` 为假。于是在 ARM64 上，只要那十几个数值探针碰巧通过，就会返回 `certifiable=True`。**有限探针通过不是"该平台所有 `np.sqrt` 与所有向外运算路径都满足假设"的证据。**

R1.4.1 把架构、操作系统、解释器、numpy 主版本全部变成拒绝条件。x86-64 的 Linux/macOS 在原理上可能同样成立，但**未经端到端验证**，"可能成立"不是认证依据，故一并拒绝。支持范围不靠样本外推扩大。

`test_r14_alone_would_have_accepted_an_unverified_architecture` 把 machine 模拟为 ARM64，断言 **R1.4 契约仍为 `True` 而 R1.4.1 契约为 `False`** —— 直接钉住本轮关闭的那个缺口，且不修改 R1.4。

---

## 2. §2.2 减法与除法舍入探针

### 2.1 期望值的独立来源

所有期望值由 `_round_exact(q, mode)` 给出，它只用：

* `Fraction` 精确比较；
* `math.nextafter` 逐步走位；
* `struct` 读取存储尾数的最低位判奇偶。

**它从不询问 NumPy 答案应该是什么**，因此探针不可能自我验证。`_bracket(q)` 把 `float(q)` 仅当作**起点**，其舍入方向不被假设，随后用精确比较双向走位并收紧到相邻浮点，所以结果与机器舍入模式无关。

### 2.2 一个必须先推导清楚的结构事实

**正规区内，两个 binary64 之商不可能恰好是中点。**

证明：若 `a/b = m` 且 `m` 是中点，则 `m` 的尾数需 54 位，于是 `a = m·b` 也需 54 位有效数字，不可表示。$\square$

所以除法的**精确中点只存在于间距被钳制的 subnormal 区**。探针据此设计：

* 正规区除法用**近中点**：`1/nextafter(1,0) = 1/(1−2⁻⁵³) = 1 + 2⁻⁵³ + 2⁻¹⁰⁶ + …`，**严格高于**中点 `1+2⁻⁵³`，故最近舍入给 `1+2⁻⁵²`。这正是任务书建议的构造，其期望值由精确有理数独立推出。
* subnormal 区除法用**精确中点**：`3·2⁻¹⁰⁷⁴/2 = 1.5·2⁻¹⁰⁷⁴`（下邻尾数奇 → 向上到 `2·2⁻¹⁰⁷⁴`）；`2⁻¹⁰⁷⁴/2 = 2⁻¹⁰⁷⁵`（下邻 +0 尾数偶 → 向零）。

`test_normal_range_division_has_no_exact_midpoint_but_subnormal_does` 用探针元数据核对这条推导：所有 `is_exact_midpoint=True` 的除法探针都必须含 subnormal 输入。

### 2.3 25 项探针（全部走 numpy 数组 ufunc，正负双向）

**减法（12 项）**

| 探针 | 精确值 | 期望 | 说明 |
|---|---|---|---|
| `sub_pos_midpoint_upper_even` | `1 − 2⁻⁵⁴` | `1.0` | 中点，上邻尾数偶 |
| `sub_neg_midpoint_upper_even` | `−1 + 2⁻⁵⁴` | `−1.0` | 同上，负号 |
| `sub_pos_midpoint_lower_even` | `(1+2⁻⁵²) − 2⁻⁵³ = 1 + 2⁻⁵³` | `1.0` | 中点，**下邻**尾数偶 |
| `sub_neg_midpoint_lower_even` | `−(1 + 2⁻⁵³)` | `−1.0` | 同上，负号 |
| `sub_pos_midpoint_odd_up` | `(1−2⁻⁵³) − 2⁻⁵⁴` | `1 − 2⁻⁵²` | 下邻奇 → 向上 |
| `sub_neg_midpoint_odd_up` | `−(1 − 1.5·2⁻⁵³)` | `−(1 − 2⁻⁵²)` | 同上，负号 |
| `sub_pos_below_midpoint` | `1 − 2⁻⁵⁴ − 2⁻⁶⁰` | `1 − 2⁻⁵³` | 严格低于中点 |
| `sub_pos_above_midpoint` | `1 − 2⁻⁵⁴ + 2⁻⁶⁰` | `1.0` | 严格高于中点 |
| `sub_neg_below_midpoint` / `sub_neg_above_midpoint` | 负号对应 | — | 符号不对称模式无法通过 |
| `sub_subnormal_exact` | `3·2⁻¹⁰⁷⁴ − 2⁻¹⁰⁷⁴` | `2·2⁻¹⁰⁷⁴` | subnormal 减法精确 |
| `sub_subnormal_to_zero` | `2⁻¹⁰⁷⁴ − 2⁻¹⁰⁷⁴` | `0.0` | — |

**除法（13 项）**：`div_pos/neg_near_midpoint_above`、`div_pos/neg_reciprocal_above_one`、`div_pos/neg_one_third`、`div_pos/neg_two_thirds`、`div_exact_power_of_two`、`div_subnormal_midpoint_ties_up`、`div_subnormal_midpoint_ties_to_zero`、`div_subnormal_neg_midpoint_ties_up`、`div_subnormal_neg_midpoint_ties_to_zero`。

**符号零按位比较**：`div_subnormal_neg_midpoint_ties_to_zero` 的期望是 `−0.0`，实测 numpy 亦给 `−0.0`。用 `==` 会把 `+0.0` 误判为通过，故全部探针用 `struct.pack` 位模式比较。

### 2.4 判别表（实测，不是断言）

| 模式 | 不符探针数 | 抓住它的探针 |
|---|---|---|
| toward +∞ | **11** | `sub_neg_midpoint_upper_even`, `sub_pos_midpoint_lower_even`, `sub_pos_midpoint_odd_up`, `sub_pos_below_midpoint`, `sub_neg_above_midpoint`, `div_neg_near_midpoint_above`, `div_pos_reciprocal_above_one`, `div_pos_one_third`, `div_pos_two_thirds`, `div_subnormal_midpoint_ties_to_zero`, `div_subnormal_neg_midpoint_ties_up` |
| toward −∞ | **11** | `sub_pos_midpoint_upper_even`, `sub_neg_midpoint_lower_even`, `sub_neg_midpoint_odd_up`, `sub_pos_above_midpoint`, `sub_neg_below_midpoint`, `div_pos_near_midpoint_above`, `div_neg_reciprocal_above_one`, `div_neg_one_third`, `div_neg_two_thirds`, `div_subnormal_midpoint_ties_up`, `div_subnormal_neg_midpoint_ties_to_zero` |
| toward zero | **8** | `sub_pos/neg_midpoint_upper_even`, `sub_pos/neg_above_midpoint`, `div_pos/neg_near_midpoint_above`, `div_subnormal_midpoint_ties_up`, `div_subnormal_neg_midpoint_ties_up` |
| nearest-**ties-to-away** | **6** | `sub_pos/neg_midpoint_lower_even`, `sub_pos/neg_midpoint_odd_up`, `div_subnormal_midpoint_ties_to_zero`, `div_subnormal_neg_midpoint_ties_to_zero` |
| nearest-ties-to-even（正对照） | **0** | — |

**ties-to-away 是最容易漏掉的混淆项**，而它只能被特定奇偶的中点抓住：对正 `q`，ties-to-away 总取较大幅值；在"下邻为奇"的中点上偶邻恰好就是较大幅值，两规则**一致**；只有在"下邻为偶"的中点上两规则才分歧。所以 `sub_pos_midpoint_lower_even` 这类探针是必需的，仅有 `upper_even` 不够。

门禁在判别不足时**也会拒绝**：若某错误模式未被任何探针抓住，`check_subtract_divide_rounding` 抛 `EnvironmentError`，理由是"一个能被某错误模式满足的探针集无法门禁该模式"。

### 2.5 门禁确实会拒绝

* `test_subtract_divide_gate_refuses_a_directed_environment`：把 `np.subtract` 换成 toward-zero 实现 → 抛异常，消息含 "np.subtract/np.divide" 与 "refused"。
* `test_subtract_divide_gate_refuses_ties_to_away`：把 `np.subtract` 与 `np.divide` 都换成 ties-to-away 实现 → 抛异常。**这种机器能通过一切最近性检查**，只有方向探针能抓住它。

---

## 3. §2.3 Fraction 转换的 tie 方向门禁

### 3.1 为什么最近性不够

R1.4 的 `check_float_of_fraction()` 问的是"有没有相邻浮点严格更近？"。在**精确中点**上两个邻居**等距**，所以 ties-to-even 与 ties-to-away **都通过**。该检查无法门禁 tie 规则。

R1.4.1 改为断言**确切的期望邻居**，由尾数奇偶独立推导。

### 3.2 61 个用例

指数 `e ∈ {−1022, −100, −53, −1, 0, 1, 52, 100, 1023}`，每个指数 6 个用例：

| 族 | 精确值 | 期望 | 依据 |
|---|---|---|---|
| `pos_even_sig_midpoint_e{e}_down` | `2^e + ulp/2` | `2^e` | `2^e` 尾数 `2⁵²`（偶）→ 向下 |
| `pos_odd_sig_midpoint_e{e}_up` | `2^e + 3ulp/2` | `2^e + 2ulp` | 下邻 `2⁵²+1`（奇）→ 向上 |
| `neg_even_sig_midpoint_e{e}_down` | `−(2^e + ulp/2)` | `−2^e` | 负号对应 |
| `neg_odd_sig_midpoint_e{e}_up` | `−(2^e + 3ulp/2)` | `−(2^e + 2ulp)` | 负号对应 |
| `pos_above_midpoint_e{e}` | `2^e + ulp/2 + ulp/2⁸` | `2^e + ulp` | 严格高于中点 |
| `pos_below_midpoint_e{e}` | `2^e + ulp/2 − ulp/2⁸` | `2^e` | 严格低于中点 |

共 54 个，另加 7 个边界用例：

| 用例 | 精确值 | 期望 | 依据 |
|---|---|---|---|
| `subnormal_floor_1p5_ties_up` | `1.5·2⁻¹⁰⁷⁴` | `2·2⁻¹⁰⁷⁴` | 底端间距钳制，下邻尾数 1（奇）→ **向上** |
| `subnormal_floor_2p5_ties_down` | `2.5·2⁻¹⁰⁷⁴` | `2·2⁻¹⁰⁷⁴` | 下邻尾数 2（偶）→ **向下** |
| `subnormal_floor_neg_1p5_ties_up` / `_2p5_ties_down` | 负号对应 | — | — |
| `subnormal_half_floor_ties_to_zero` | `2⁻¹⁰⁷⁵` | `0` | 半个 floor，+0 尾数偶 |
| `subnormal_neg_half_floor_ties_to_zero` | `−2⁻¹⁰⁷⁵` | `0` | 同上 |
| `smallest_normal_boundary_ties_up` | `2⁻¹⁰²² − 2⁻¹⁰⁷⁵` | `2⁻¹⁰²²` | 最大 subnormal 尾数 `2⁵²−1`（奇），最小正规数 `2⁵²`（偶）→ **向上跨边界** |

**subnormal 底端的奇偶模式与正规区相反**，这是必须单独覆盖的原因：正规区 `2^e + ulp/2` 向下，而底端 `1.5·floor` 向上。

实测：`n_wrong_direction = 0`，`n_cases_that_discriminate_ties_to_away = 22`。

### 3.3 哪些用例真能区分 ties-to-away（本轮修正的一处断言）

对**正** `q`：

* `even_sig` 中点：ties-even 取较小幅值，ties-away 取较大幅值 → **分歧** ✓
* `odd_sig` 中点：偶邻就是较大幅值，两规则都取它 → **一致** ✗

所以 `pos_odd_sig_midpoint_e0_up` 的 `discriminates_ties_to_away` 是 **False**，不是 True。我初稿把它断言为 True，被测试抓出。修正后测试同时钉住 True 与 False 两侧，并说明理由。

subnormal 侧：`2p5_ties_down` 与 `half_floor_ties_to_zero` 能区分（ties-even 取较大幅值/零，ties-away 相反）。

### 3.4 门禁确实会拒绝

* 方向错 → 抛 `EnvironmentError`，消息点名失败用例并说明"仅靠最近性抓不到这个"。
* 若整个用例集**无一**能区分 ties-to-away → 也抛异常（探针集无效）。
* 解释器非 CPython 或版本不在支持集 → 抛异常。

---

## 4. §2.4 历史保护与数值可复现

### 4.1 R1.4 未被修改

`test_r14_and_earlier_files_are_untouched` 断言：

* R1.4 `environment.py` 中**不含** `SUPPORTED_MACHINES`、`np.subtract`、`np.divide`，且仍含 `"machine": platform.machine()`（记录而非门禁）——即缺口原样保留；
* R1.4.1 `environment.py` 中三者齐备；
* R1.3 `exact_rational.py` 中仍含 `"explained_abs_err": float(explained_err)`（R1.4 是包装而非篡改）。

### 4.2 数值逐字段相同

`test_r141_preserves_r14_numbers_exactly` 对 3 条记录比对：`k`、`explained_exact`、`explained`、`explained_abs_err`、`status`、`safety_level`、`symbols`、`gain`、`gain_gauged`、`residual_lo/hi`、`y_norm2_lo/hi`、`tied_ks` —— **全部相同**。

**必须对齐内层路由**：R1.4 默认 `allow_exact_enumeration=True`，R1.4.1 默认 `False`（Stage 4A 实测的 3028× 成本决策）。在 `B ≤ 8` 时两条路由都精确、`J*` 相同，但**并列最优时可能返回不同的等价序列**（穷举取乘积序首个，扫描按自身参数化选取）。跨路由比 `symbols` 等于在测 tie-breaking，不是在测数值保持。测试显式把两侧都设为 `False`，并另断言跨路由 `explained_exact` 与 `k` 仍相同。

### 4.3 无静默降级

`test_r141_refuses_a_failed_contract_without_reaching_r14` 在 `certified_bnb_r1_4` 上装哨兵，契约失败时断言它**从未被调用**。

### 4.4 契约结构

```python
R141Contract:
    r14              # R1.4 原契约，原样内嵌（strict=False 重跑）
    platform_gate    # §2.1
    subtract_divide  # §2.2，含判别表
    fraction_ties    # §2.3，含逐用例方向
    certifiable, failures
```

`as_dict()` 可 JSON 序列化，随检测结果落盘，使读者能看到产生某个数字的那台机器究竟验证了什么。

---

## 5. 测试清单与结果

`tests/joint_w_m_optimization/test_stage3b_r1_4_1.py`：**24 passed**

| 测试 | 覆盖 |
|---|---|
| `test_platform_gate_declares_a_narrow_verified_set` | 支持集刻意收窄，ARM64/aarch64 不在其中 |
| `test_platform_gate_refuses_unverified_architectures`（6 参数） | ARM64/aarch64/arm64/ppc64le/riscv64/i386 全部拒绝 |
| `test_platform_gate_refuses_unverified_os_even_on_x86_64` | Linux 亦拒绝 |
| `test_platform_gate_refuses_unsupported_interpreter_and_numpy` | PyPy、numpy 1.x 拒绝 |
| `test_r14_alone_would_have_accepted_an_unverified_architecture` | **钉住 R1.4 与 R1.4.1 的差异** |
| `test_subtract_divide_probes_pass_and_cover_both_ops_and_signs` | 25 探针、按位比较、正负、中点上下 |
| `test_subtract_divide_expectations_pinned_by_hand_not_by_the_oracle` | 17 个期望值**手工推导**钉住 |
| `test_normal_range_division_has_no_exact_midpoint_but_subnormal_does` | 结构事实核对 |
| `test_subtract_divide_probe_set_discriminates_every_wrong_mode` | 判别表 4/4，正对照 0 |
| `test_subtract_divide_gate_refuses_a_directed_environment` | toward-zero → 拒绝 |
| `test_subtract_divide_gate_refuses_ties_to_away` | ties-away → 拒绝 |
| `test_fraction_tie_directions_gate_passes_and_is_a_real_gate` | 61 用例、22 个可区分 away |
| `test_fraction_tie_directions_pinned_by_hand` | 手工方向 + 底端反向 + 跨边界 |
| `test_fraction_tie_gate_would_reject_a_ties_to_away_conversion` | 逐用例验证判别数一致 |
| `test_contract_embeds_r14_and_is_json_serialisable` | 内嵌 + 序列化 |
| `test_r141_preserves_r14_numbers_exactly` | **逐字段数值保持** |
| `test_r141_refuses_a_failed_contract_without_reaching_r14` | 无静默降级 |
| `test_r14_and_earlier_files_are_untouched` | 历史源码守卫 |
| `test_no_tautologies_and_no_hash_seeds` | AST 守卫 |

与 Stage 4A-R1 测试合跑：**82 passed in 34.64s**（R1.4.1 24 + Stage 4A-R1 58）。

---

## 6. 本轮修正的自身错误

| # | 错误 | 性质 | 如何发现 | 修正 |
|---|---|---|---|---|
| 1 | `_bracket` 对正的下溢值返回 `−0.0` 作下邻 | **符号零处理错**：会让 `+2⁻¹⁰⁷⁵` 的 tie 结果变成 `−0.0` | 推导 `div_subnormal_midpoint_ties_to_zero` 期望时发现 | 走位后按 `q` 的符号归一化零的符号；探针改为按位比较 |
| 2 | `smallest_normal_boundary` 期望写成最大 subnormal | **奇偶判断写反**：最大 subnormal 尾数 `2⁵²−1` 是奇，最小正规数 `2⁵²` 是偶，中点应向上 | 手工复核边界用例 | 改为 `smallest_normal_boundary_ties_up`，期望 `2⁻¹⁰²²` |
| 3 | 测试断言 `pos_odd_sig_midpoint_e0_up` 能区分 ties-away | **断言与数学事实相反**：正数 odd 中点上两规则一致 | 测试失败 | 改为 `is False`，并补 `even_sig` 为 True、subnormal 两例，写明理由 |

另有两处测试引用错误（`R14Result` 无 `explained` 属性，应取 `r13.explained`；跨内层路由比 `symbols` 未对齐开关），均已修正并在 §4.2 说明。

---

## 7. 遗留问题

1. **平台覆盖仍然很窄**：只有 Windows/AMD64/CPython 3.12/numpy 2.x 被验证。这是刻意的，但意味着其他平台上的认证一律拒绝，Stage 4B 若换机器需先补验证。
2. **`float(Fraction)` 的依据仍是实现性质**：61 个方向用例是有限样本，不是对 CPython 所有输入的证明。依据是"CPython 实现为正确舍入的整数除法"这一实现事实 + 用例验证，无标准条款背书，弱于 `sqrt`。
3. **探针覆盖的 ufunc 仍不完整**：已覆盖 add/multiply（R1.4）与 subtract/divide（本轮）。R1.3 还用 `np.sqrt`、`np.nextafter`、以及复数乘加的组合路径；复数 ufunc 的舍入未单独构造探针（其实部/虚部分量走标量路径，但这是推断而非实测）。
4. **架构门禁无法探测 SSE2 是否被禁用**：x86-64 上 SSE2 是架构强制，但若运行环境通过某种方式降级到 x87，`sqrt` 路径可能不同。本轮以架构声明 + 数值探针覆盖，未直接读取 CPU 特性位。
5. **ties-to-away 的Fraction 门禁只在 `float(Fraction)` 上**：numpy ufunc 的 ties-away 由 §2.2 探针覆盖，两者是不同路径，需分别保持。