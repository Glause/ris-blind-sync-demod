# Stage 3B-R1.4 数值环境契约审计报告

**分支** `research/joint-w-m-optimization`
**基线 HEAD** `79c30759b83c19bcdf622048d2a09837a529f8a2`
**目录** `research/joint_w_m_optimization/stage3b_r1_4/`
**测试** `tests/joint_w_m_optimization/test_stage3b_r1_4.py`（25 项）
**约束** R1.3 及更早历史文件**零修改**。本报告只新增审计结论与包装层，不覆盖任何历史 benchmark、报告或结果。

---

## 0. 结论摘要

| 任务 | 结论 | 性质 |
|---|---|---|
| §2.1 舍入模式 | 7 项构造性探针全通；**判别性已证明**：四种错误模式各被 2–5 个探针抓住 | 新增运行时门禁 |
| §2.2 NumPy 路径 | 8 项检查全通；`sqrt` 保证基础明确为**标准 + 平台**，非样本证明 | 新增运行时门禁 |
| §2.3 `float(Fraction)` | 54 个确定性用例，0 失败；CPython 3.12/3.13 已声明 | 从一次性实验升级为门禁 |
| §2.4 `explained_abs_err` | **确证为真 bug**：6 条真实记录中 3 条 R1.3 值低于精确误差 | 已修（向上转换） |
| §2.5 `float_down_sat` 文档 | 三区间实测钉住；切换点是**溢出阈值**而非 `DBL_MAX` | 文档修订，算法不变 |
| §2.6 benchmark 统计口径 | **取法错误**：2/66 记录选到了不同窗口；但本批两种口径**均 24**，数值恰好正确 | 只新增审计，不改历史 |
| 环境总体 | `certifiable = True`，`failures = ()` | 可认证 |

**另外发现并修正了 R1.4 自身草稿中的两处证据缺陷**（§2.2.3），以及一处用例命名/量级错误（§2.3.2）。这些不是 R1.3 的问题，是本轮新代码的问题，如实记录。

---

## 1. 运行环境（实测）

```
python                : 3.12.9  (CPython)
numpy                 : 2.4.3   (major 2 在已验证集合内)
platform              : Windows-10-10.0.19045-SP0
machine               : AMD64
float64_eps           : 1.1102230246251565e-16   = 2^-53
float64_max           : 1.7976931348623157e+308
smallest_subnormal    : 5e-324                   = 2^-1074
smallest_normal       : 2.2250738585072014e-308  = 2^-1022
```

支持范围声明（`environment.py`）：

* `SUPPORTED_PYTHON = ((3, 12), (3, 13))`，且 `platform.python_implementation() == "CPython"`；
* `SUPPORTED_NUMPY_MAJOR = (2,)`；不同 major **不自动排除**，但标记为未验证并计入 `failures`。

`float(Fraction)` 的正确舍入是 **CPython 的实现性质**，不是 IEEE-754 条款，所以必须声明解释器而不是假设它。这一点写进了门禁输出的 `basis` 字段。

---

## 2. §2.1 round-to-nearest / ties-to-even

### 2.1.1 为什么 R1.3 的检查不够

R1.3 的 `check_underflow_environment()` 只检查渐进下溢。它的每一个 `gamma` 界、每一次 `nextafter` 外扩都假设**默认舍入模式**。在有向舍入下，"向外走一步"不再覆盖它本应覆盖的那次舍入，整个误差模型失效。R1.3 从未检查这一点。

### 2.1.2 七项探针（全部走 numpy 数组 ufunc，正负双向）

| 探针 | a | b | 期望 | numpy 数组 | Python 标量 | 结果 |
|---|---|---|---|---|---|---|
| `pos_midpoint_ties_to_even` | 1.0 | 2⁻⁵³ | 1.0 | 1.0 | 1.0 | ✓ |
| `neg_midpoint_ties_to_even` | −1.0 | −2⁻⁵³ | −1.0 | −1.0 | −1.0 | ✓ |
| `pos_above_midpoint` | 1.0 | 2⁻⁵³+2⁻⁶⁰ | 1+2⁻⁵² | 1.0000000000000002 | 同 | ✓ |
| `neg_above_midpoint` | −1.0 | −(2⁻⁵³+2⁻⁶⁰) | −(1+2⁻⁵²) | −1.0000000000000002 | 同 | ✓ |
| `pos_midpoint_ties_up_to_even` | 1+2⁻⁵² | 2⁻⁵³ | 1+2⁻⁵¹ | 1.0000000000000004 | 同 | ✓ |
| `neg_midpoint_ties_up_to_even` | −(1+2⁻⁵²) | −2⁻⁵³ | −(1+2⁻⁵¹) | −1.0000000000000004 | 同 | ✓ |
| `multiply_nearest` | fl(1/3) | 3.0 | `float(Fraction(a)*3)` | 1.0 | 1.0 | ✓ |

设计要点：

* **必须测 numpy 数组**：R1.3 的界是用数组算的，`np.add` 可能走与 Python 标量不同的向量化路径。两条路径都测并分别记录，任何分歧都可见。
* **必须正负都测**：原则上舍入模式可以符号不对称。
* **必须有"向上 tie"的探针**：`1+2⁻⁵²` 的尾数是奇数，故 `(1+2⁻⁵²)+2⁻⁵³` 的 tie 必须**向上**到 `1+2⁻⁵¹`。只有"向下 tie"的探针集无法区分 ties-to-even 与 toward-zero。
* `multiply_nearest` 的期望值由**精确有理数**给出，不是手挑的浮点常数。

### 2.1.3 判别性证明（这是"探针通过"有意义的前提）

`test_2_1_probe_set_separates_every_alternative_rounding_mode` 用**独立的精确有理数有向舍入实现**模拟每种错误模式，要求至少一个探针与之不符。实测：

| 模式 | 不符探针数 | 抓住它的探针 |
|---|---|---|
| toward +∞ | 3 | `pos_midpoint_ties_to_even`, `neg_above_midpoint`, `neg_midpoint_ties_up_to_even` |
| toward −∞ | 4 | `neg_midpoint_ties_to_even`, `pos_above_midpoint`, `pos_midpoint_ties_up_to_even`, `multiply_nearest` |
| toward zero | 5 | `pos_above_midpoint`, `neg_above_midpoint`, `pos_midpoint_ties_up_to_even`, `neg_midpoint_ties_up_to_even`, `multiply_nearest` |
| nearest-**ties-to-away** | 2 | `pos_midpoint_ties_to_even`, `neg_midpoint_ties_to_even` |
| nearest-ties-to-even（正对照） | **0** | — |

ties-to-away 是最容易被漏掉的混淆项：它与 ties-to-even 只在**恰好中点**时不同，所以两个中点探针是必需的。正对照为 0 说明探针集与目标模式一致，而不是探针本身写错了期望值。

### 2.1.4 门禁确实会拒绝

`test_2_1_gate_refuses_a_directed_rounding_environment` 用 monkeypatch 把 `np.add` 换成 toward-zero 实现，`check_rounding_mode()` 抛 `EnvironmentError`，消息含 "round-to-nearest" 与 "refused"。**一个不会失败的检查不是门禁。**

---

## 3. §2.2 NumPy 的实际数值路径

### 3.1 八项检查（全通）

| 检查 | 实测 | 保证基础 |
|---|---|---|
| `nextafter_zero_up_is_smallest_subnormal` | `nextafter(0,+inf) = 5e-324 = 2⁻¹⁰⁷⁴` | IEEE-754 `nextafter` 精确；构造性 |
| `subnormal_multiply_flushes_to_zero` | `2⁻⁶⁰⁰ × 2⁻⁶⁰⁰ → 0.0` | 渐进下溢把 2⁻¹²⁰⁰ 舍到 0 |
| `next_up_from_flushed_zero_exceeds_exact` | `nextUp(0) = 2⁻¹⁰⁷⁴ > 2⁻¹²⁰⁰`（**Fraction 比较**） | 任何被冲到 0 的精确值都低于半个最小 subnormal |
| `subnormal_add_not_flushed` | `2⁻¹⁰⁷⁴ + 2⁻¹⁰⁷⁴ = 1e-323 ≠ 0` | 渐进下溢；FTZ 会给 0 |
| `subnormal_times_half_ties_to_even_zero` | `2⁻¹⁰⁷⁴ × 0.5 → 0.0`，精确值 2⁻¹⁰⁷⁵ = 半个 floor | 下溢边界 ties-to-even 舍到 +0（尾数为偶） |
| `subnormal_times_two_stays_subnormal` | `2⁻¹⁰⁷⁴ × 2 = 1e-323 ≠ 0` | 渐进下溢；FTZ 会给 0 |
| `sqrt_correctly_rounded_constructive` | 11 例，0 失败 | 见 §3.2 |
| `nextafter_normal_step_is_one_ulp` | `nextafter(1,+inf) − 1 = 2⁻⁵²` | 构造性 |

FTZ/DAZ 的判定逻辑：若 FTZ 开启，`subnormal_add_not_flushed` 与 `subnormal_times_two_stays_subnormal` 都会得到 0 而失败。**两个非零期望的探针**是必要的——只有期望为 0 的探针无法区分"正确下溢"与"FTZ"。

### 3.2 `sqrt` 的保证基础：标准 + 平台，不是样本证明

`modulus_upper` 为平方根支付恰好一个向外 ulp，这只有在根本身正确舍入时才充分。保证来自两处：

1. **IEEE-754 clause 5.4.1 要求 `sqrt` 正确舍入**。它是五种基本运算之一（与 `exp`/`sin` 等超越函数不同，后者只推荐）。
2. **x86-64 的 SSE2 `sqrtsd` 指令实现该要求**，本平台为 AMD64。

11 个确定性用例分两类：

* **根可精确表示**（0, 1, 4, 9, 16, 2.25）：用 `Fraction(got) == Fraction(exact_root)` 判定，任何偏差都是 bug；
* **根为无理数**（1e−300, 1e300, 0.5, 2, 3）：用 mpmath 60 位参考验证 `got` 是**最近**浮点（与两个相邻浮点比较距离）。

输出的 `guarantee_basis` 字段逐字写明：

> "IEEE-754 clause 5.4.1 REQUIRES correctly rounded sqrt; x86-64 SSE2 sqrtsd implements it. These deterministic cases VERIFY that on this platform; they are **NOT a proof for all inputs**. The guarantee is the standard plus the declared platform, and an unsupported platform must be refused."

**不能把随机样本测试说成对所有输入的数学证明。** 本模块的保证是"标准 + 已声明平台"，样本只是在该平台上的验证。不支持的平台必须拒绝认证，而不是靠样本外推。

### 3.3 本轮修正的自身缺陷：证据本身下溢了

R1.4 草稿中有两处检查，其**记录下来的证据并不支持它声称的结论**：

1. `next_up_from_flushed_zero_exceeds_exact` 原写作
   ```python
   rec(..., up > 2.0 ** -1200, {"next_up": up, "exact_product": 2.0 ** -1200}, ...)
   ```
   但 **Python 字面量 `2.0**-1200` 自身下溢为 `0.0`**。于是该比较实际是 `up > 0.0`，记录的 `exact_product` 也是 `0.0`。它通过了，却**完全没有检验关于 2⁻¹²⁰⁰ 的任何事情**。
   修正：用 `Fraction(up) > Fraction(1,2)**1200`，并在 detail 中同时记录 `"exact_product": "2^-1200"` 与 `"exact_product_as_float_literal": 0.0`，附注说明字面量会下溢。

2. `subnormal_times_half` 原写作
   ```python
   rec(..., m == 0.0 or m == tiny / 2, ...)
   ```
   `tiny/2` 同样下溢为 `0.0`，故两个分支是**同一个测试**，析取恒真化。
   修正：拆成两项——`subnormal_times_half_ties_to_even_zero`（用精确有理数说明 2⁻¹⁰⁷⁵ 是半个 floor，ties-to-even 给 0）与 `subnormal_times_two_stays_subnormal`（期望**非零**，这才是能检测乘法输出 FTZ 的用例）。

`test_2_2_underflow_evidence_is_not_itself_underflowed` 钉住修正后的行为，并先断言 `2.0**-1200 == 0.0` 作为前提，使该缺陷无法悄悄回归。

> 这与任务书 §2.4 是同一类错误：**声称的量与实际计算的量不一致**。区别只在于一个发生在报告字段，一个发生在环境探针。两者都必须修。

### 3.4 门禁确实会拒绝

`test_2_2_gate_refuses_an_ftz_environment` 把 `np.add` 换成"subnormal 输出冲零"的 FTZ 模拟，`check_numpy_paths()` 抛 `EnvironmentError` 且消息点名 `subnormal_add_not_flushed`。

---

## 4. §2.3 `float(Fraction)` 转换门禁

### 4.1 从一次性实验升级为运行时门禁

R1.3 跑过 1200 个随机有理数，但**从未把它作为门禁**：性质失败时不拒绝认证。R1.4 改为 54 个**确定性**用例，失败即抛 `EnvironmentError`。

随机样本可能完全错过中点结构；确定性用例是构造出来让"舍错方向"或"截断而非舍入"必然失败的。

### 4.2 用例族（54 个）

| 族 | 个数 | 说明 |
|---|---|---|
| `midpoint_even_down` | 10 | `2^e + ulp/2`，下邻尾数为偶 → 必须向下 |
| `midpoint_odd_up` | 10 | `2^e + 3ulp/2`，下邻尾数为奇 → 必须向上到 `2^e + 2ulp` |
| `above_midpoint` | 10 | 严格高于中点 → 必须向上 |
| `below_midpoint` | 10 | 严格低于中点 → 必须向下 |
| `subnormal_floor_midpoint_ties_up` | 1 | `1.5 × 2⁻¹⁰⁷⁴` → 向上到 `2⁻¹⁰⁷³` |
| `subnormal_floor_midpoint_ties_down` | 1 | `2.5 × 2⁻¹⁰⁷⁴` → 向下到 `2⁻¹⁰⁷³` |
| 极值与特殊值 | 12 | 0、1/3、2/3、最小 subnormal、半个最小 subnormal、2⁻¹⁰⁸⁰、2¹⁰²³、10³⁰⁰、10⁻³⁰⁰、`DBL_MAX − 2⁹⁷⁰`、−1/3、负中点 |

指数覆盖 `e ∈ {−1022, −60, −53, −1, 0, 1, 52, 53, 100, 1023}`，即从最小正规数到接近溢出边界。

每个用例检查两件事：

* **最近性**：`float(q)` 到 `q` 的距离不大于任何相邻浮点到 `q` 的距离（`DBL_MAX` 的上邻是 `+inf`，`Fraction(inf)` 会抛异常，故显式排除无限邻居而不是转换它）；
* **括号性**：`float_down(q) <= q <= float_up(q)`，且二者至多偏离 `float(q)` 一个 ulp。

实测：`n_not_nearest = 0`，`n_bracket_failures = 0`。

### 4.3 本轮修正的自身缺陷：两处用例写得不准确

1. **subnormal 底端的 tie 方向与正规区相反。** 草稿把 `e = −1074` 放进指数循环并命名为 `midpoint_even_down`。但在 `2⁻¹⁰⁷⁴` 处间距被钳到 `2⁻¹⁰⁷⁴`，`base + ulp/2 = 1.5 × floor`，其**下邻尾数是奇数**，ties-to-even 实际**向上**。名字与事实相反。
   修正：指数循环从最小**正规数** `−1022` 开始，两个 subnormal 中点单独列出并给出正确方向名。
   （门禁本身只检查"最近性"，tie 时两个邻居等距，故原写法不会失败——但**名字声称的方向是错的**，这与 §2.5 的文档缺陷同类。）

2. **`just_below_dbl_max` 的量级写错。** 草稿写作 `Fraction(DBL_MAX) - Fraction(1,2)**971`，即减去 `2⁻⁹⁷¹`——一个与 ulp 无关的极小偏移，几乎就是 `DBL_MAX` 本身，根本没有检验它声称的"紧邻下方"。
   修正：`DBL_MAX` 处的 ulp 是 `2⁹⁷¹`，故半个 ulp 是 `2⁹⁷⁰`，用例改为 `Fraction(DBL_MAX) - Fraction(2)**970`，这才是真正的中点。

另新增防御：`float_down`/`float_up` 对**超出溢出阈值**的 `q` 会抛异常（不存在有限有向舍入）。这是**输入越界**而非舍入假设被违反，故记录为 `bracket_skipped` 而不计为失败。当前 54 个用例无一触发。

### 4.4 方向性测试（比"最近性"更强）

`test_2_3_midpoint_directions_are_correct_not_merely_nearest` 直接断言**方向**：

对正规 `base = 2^e`，存储尾数为 `2⁵²`（偶），故 `base+ulp` 为奇、`base+2ulp` 为偶。于是

* `base + ulp/2` 介于偶与奇之间 → **向下**到 `base`；
* `base + 3ulp/2` 介于奇与偶之间 → **向上**到 `base + 2ulp`（**不是** `base+ulp`，那个邻居是奇的）。

截断式转换会通过第一条、失败第二条，所以两条都必需。

> 本轮我自己先写错了第二条的期望值（写成 `base+ulp`），被测试抓出。这与 `check_rounding_mode` 的 `pos_midpoint_ties_up_to_even` 探针用的是同一个奇偶论证，两处现已一致。

subnormal 底端的反向也已钉住：`float(1.5×floor) == 2×floor`（向上），`float(2.5×floor) == 2×floor`（向下）。

### 4.5 门禁确实会拒绝

* `test_2_3_gate_refuses_an_unsupported_interpreter`：monkeypatch `platform.python_implementation → "PyPy"`，抛 `EnvironmentError`，消息含 "PyPy" 与 "refused"。
* `test_2_3_contract_records_failure_when_not_strict_and_raises_when_strict`：`strict=False` 时记录失败（`certifiable=False`，`failures` 含 `fraction_conversion`），`strict=True` 与 `assert_certifiable` 均抛异常。

---

## 5. §2.4 `explained_abs_err`：确证为真 bug，已修

### 5.1 缺陷

R1.3 `stage3b_r1_3/exact_rational.py`：

```python
explained_err = abs(Fraction(j_float) - j_star_exact)      # 精确有理数
"explained_abs_err": float(explained_err) if math.isfinite(j_float) else math.inf,
```

`float()` 是**最近舍入**，所以报告值可能**低于**它声称要界的精确误差。一个命名为 `_abs_err` 且文档声明为误差界的字段，必须是上界；最近舍入值不是。

### 5.2 真实记录上的违反证据（不是假设）

`M=16`、`N=160`、samplewise、SNR 6 dB、种子 `20261803+i`，6 条记录中 **3 条违反**：

| i | 精确误差（有理数，打印为最近浮点） | R1.3 报告值 | R1.3 < 精确？ | R1.4 修正值 | R1.4 ≥ 精确？ |
|---|---|---|---|---|---|
| 0 | 5.1958637203625535e-15 | 5.1958637203625535e-15 | 否 | 5.1958637203625535e-15 | ✓ |
| 1 | 9.1861126018533944e-16 | 9.1861126018533944e-16 | 否 | 9.1861126018533944e-16 | ✓ |
| **2** | 2.838034726217741e-16 | 2.838034726217741e-16 | **是** | **2.8380347262177415e-16** | ✓ |
| **3** | 2.3653803154467478e-15 | 2.3653803154467478e-15 | **是** | **2.3653803154467482e-15** | ✓ |
| **4** | 1.7257321939047634e-15 | 1.7257321939047634e-15 | **是** | **1.7257321939047636e-15** | ✓ |
| 5 | 1.9936452132964458e-15 | 1.9936452132964458e-15 | 否 | 1.9936452132964458e-15 | ✓ |

**注意打印值完全相同**：精确误差是不可表示的有理数，它的最近浮点打印与 R1.3 的报告值一模一样。违反只有在**精确有理数比较**下才可见。这正是浮点层面的审计会漏掉它的原因，也是 R1.3 自己的审计标准（"不能用最近舍入冒充严格上界"）所禁止的。

### 5.3 构造性最小反例

`test_2_4_hand_built_case_where_nearest_rounding_is_below_the_exact_error`：

取 `j_float = 1.0`（半 ulp = 2⁻⁵³），`J* = 1 + 2⁻⁵⁴ + 2⁻¹⁰⁸`。
则 `float(J*) = 1.0`，精确误差 `err = 2⁻⁵⁴ + 2⁻¹⁰⁸`。
在 `2⁻⁵⁴` 附近间距为 `2⁻¹⁰⁶`，故 `2⁻¹⁰⁸` 是**四分之一个 ulp**：`err` 严格低于中点，最近舍入**向下**到 `2⁻⁵⁴ < err`。
`float_up(err)` 走到 `2⁻⁵⁴ + 2⁻¹⁰⁶ > err`。✓

`offset = 2⁻¹⁰⁷`（恰好半个 ulp）的 tie 情形同样向下（`2⁻⁵⁴` 尾数为偶），也已钉住。

> 本轮我先构造的是 `err = 2⁻⁵³ + 2⁻⁶⁰`，它**恰好可精确表示**（`2⁻⁶⁰ = 2⁴⁵ × ulp(2⁻⁵³)`），因此什么都暴露不了。测试里的前提断言 `Fraction(nearest) < err` 抓住了这个无效构造。记录在此，因为"构造了一个反例"与"构造了一个真的能失败的反例"是两件事。

### 5.4 修正方式

`stage3b_r1_4/certified.py`：

```python
def explained_abs_err_upper(j_star_exact: Fraction, j_float: float) -> float:
    if not math.isfinite(j_float):
        return math.inf                      # J* 无有限浮点像 => 无有限误差界
    exact = abs(Fraction(j_float) - j_star_exact)
    return float_up(exact)                   # 向上，而非最近
```

`R14Result` 同时保留三个字段，使修正**可见且可审计**：

* `explained_abs_err`：修正后的真上界；
* `explained_abs_err_r13`：R1.3 原值，保留作审计痕迹；
* `explained_abs_err_corrected`：二者是否不同。

**R1.3 未被修改。** `test_2_4_r13_source_still_contains_the_nearest_rounded_line` 断言 R1.3 源码中仍存在 `"explained_abs_err": float(explained_err)`，即 R1.4 是**包装**而非篡改历史。

---

## 6. §2.5 `float_down_sat` 文档修订

### 6.1 R1.3 的描述不准确之处

R1.3 的 docstring 称"精确 `J*` 超过最大有限 binary64 时饱和为 `+inf`"。实测表明切换点不在 `DBL_MAX`。

记 `F = Fraction(DBL_MAX)`，顶部间距 `ulp = 2⁹⁷¹`（实测 `1.99584030953472e+292`）。

### 6.2 三区间实测

| 区间 | `float(q)` | `float_down_sat(q)` | 是 +∞？ | 仍是合法下界？ |
|---|---|---|---|---|
| `q = F` | finite | `DBL_MAX` | 否 | ✓ |
| `F < q < F + ulp/2`（取 `F + ulp/4`） | **finite** | **`DBL_MAX`** | **否** | ✓ |
| `q = F + ulp/2`（溢出阈值） | `OverflowError` | `+inf` | 是 | ✓ |
| `q > F + ulp/2`（取 `F + ulp`） | `OverflowError` | `+inf` | 是 | ✓ |

**准确表述**：

* 精确值略高于最大有限 float（`DBL_MAX < q < DBL_MAX + ulp/2`）时，**正确舍入的转换仍是 `DBL_MAX`，有限**；
* `float_down_sat` 在该区间返回 `DBL_MAX`，它是 `q` 的**合法下界**，**不是** `+inf`；
* 只有 `q ≥ DBL_MAX + ulp/2` 时 `float(q)` 抛 `OverflowError`，`float_down_sat` 才返回 `+inf` 作为保守饱和值。

**不得声称所有大于最大有限 float 的有理数都会被立即映射成 +inf。**

### 6.3 算法为何不必改变

饱和的健全性只依赖一件事：incumbent 下界仅用于严格测试 `U_upper < incumbent_lower`。

* 若返回 `DBL_MAX`（有限且 `≤ q`），它是合法下界，剪枝判据照常正确；
* 若返回 `+inf`，则任何**有限** `U_upper` 都小于它，恰好剪掉可证更差的窗口；自身 `U_upper = +inf` 的窗口不满足 `inf < inf`，会被精确求解，同样安全。

两种结果都是合法下界，故**算法不变，只有数学说明需要修正**。

`describe_saturation()` 把该表述作为**数据**返回，报告与测试引用同一份陈述，避免散文与行为再次漂移。`test_2_5_*` 两项钉住全部四个区间的转换类型、返回值、是否 `+inf`、以及下界合法性。

---

## 7. §2.6 历史 benchmark 统计口径审计

### 7.1 问题

R1.3 benchmark 记录 R1.1 内层认证率时用：

```python
"inner_certified": bool(r.candidates[0].j_exact_is_optimum)
```

但 `candidates = tuple(solved)` 是**按求解顺序**（`U_upper` 降序）排列的已解窗口，而返回窗口是 `r.k == best.k`。
所以 `candidates[0]` 是**第一个被求解的**窗口，只有在恰好只解了一个窗口时才等于胜者。

**正确取法**：按 `r.k` 查找对应候选。

```python
def winner_candidate(r11_result):
    for c in r11_result.candidates:
        if int(c.k) == int(r11_result.k):
            return c
    return None        # 返回窗口未被求解 => 本身就是缺陷
```

### 7.2 实测（R1.3 benchmark 的同一批冻结种子，66 条记录）

| 量 | 值 |
|---|---|
| 记录数 | 66 |
| 求解了 >1 个窗口的记录 | **6** |
| `candidates[0].k == r.k` 的记录 | **64** |
| 按 `candidates[0]` 统计的内层认证数 | **24** |
| 按 winner 统计的内层认证数 | **24** |
| 两种口径是否不同 | **False** |
| 逐记录分歧数 | **0** |
| R1.3 历史报告声称的值 | 24 |
| 历史 `r1_3_benchmark.json` 的 sha256 | `3952002775add182a4e1c02a6f454fa60515987cdb02462742c9762253444fa1` |

**6 条多解记录明细**（全部在 `samplewise_b32`、SNR 0 dB）：

| gain_model | i | 已解窗口数 | 返回 k | 首解 k | 首解即胜者 | cert[0] | cert[winner] |
|---|---|---|---|---|---|---|---|
| complex | 0 | 27 | 254 | 254 | 是 | False | False |
| complex | 1 | 13 | 61 | 61 | 是 | False | False |
| complex | 2 | 5 | 142 | 142 | 是 | False | False |
| **positive_real** | **0** | **19** | **56** | **64** | **否** | False | False |
| positive_real | 1 | 10 | 124 | 124 | 是 | False | False |
| **positive_real** | **2** | **22** | **219** | **216** | **否** | False | False |

### 7.3 结论（必须精确区分两件事）

1. **取法本身是错误的**：有 **2/66** 条记录（均为 `positive_real`、`samplewise_b32`、SNR 0 dB）`candidates[0]` 指向的窗口与返回窗口**不同**（k=64 vs 56、k=216 vs 219）。统计量描述的是另一个窗口。
2. **本批数值恰好正确**：在这 2 条记录上，两个窗口的 `j_exact_is_optimum` **都是 False**，故聚合计数不受影响，两种口径都得 24，与历史报告一致。

所以：**历史 R1.1 内层认证率在本批数据上没有被错误统计，但它是靠巧合正确的，不是靠正确取法正确的。** 换一批种子（例如让某个非首解窗口成为已认证的胜者）就会出错。

### 7.4 处置

* **不覆盖历史 benchmark**。R1.3 的 `benchmark.py`、`results/r1_3_benchmark.json`、三份报告全部保持字节不变。
* 新增 `stage3b_r1_4/benchmark_audit.py`，在**同一批冻结种子**上重跑 R1.1，两种口径并列计算，结果写入 `stage3b_r1_4/results/r11_statistic_audit.json`，并记录历史文件的 sha256 以便核对未被改动。
* `test_2_6_audit_json_is_self_consistent_and_history_is_untouched` 从 `rows` 重新聚合，逐项核对顶层计数，并**重新计算历史文件 sha256 与审计中记录的值比对**。
* `test_2_6_winner_candidate_selects_by_k_not_by_position` 用乱序合成候选验证提取逻辑；`test_2_6_on_real_r11_results_the_two_extractions_can_differ` 在真实 R1.1 结果上验证返回窗口必已求解。

---

## 8. 契约如何门禁求解器

```python
def certified_bnb_r1_4(y, x, seg, gain_model, *, ..., contract=None) -> R14Result:
    c = assert_certifiable(contract)          # 失败即抛，绝不降级
    r13 = certified_bnb_r1_3(...)             # 只有契约满足才会到达这里
    ...
```

* 契约不满足 → `EnvironmentError`，**不会**静默回落到 R1.3 的不完整环境检查。
  `test_solver_refuses_a_failed_contract_without_falling_back_to_r13` 用 monkeypatch 在 `certified_bnb_r1_3` 上装哨兵，断言它**从未被调用**。
* 契约结果写入 `R14Result.environment`（可 JSON 序列化），并随 `GLRTResult.environment_certifiable` 进入检测结果，使读者能看到**产生某个数字的那台机器**究竟验证了哪些假设。
* `test_r14_does_not_modify_r13_result_fields` 逐字段比对 R1.4 与直接调用 R1.3 的结果：`k`、`explained_exact`、`status`、`safety_level`、`symbols`、`residual_lo/hi` 全部相同，**只有误差字段被修正**。

Stage 4A 的 `glrt_detect` 优先调用 R1.4，不复制 Phase Sweep 或 B1。R1.4 未通过测试时不允许绕过认证层——`assert_certifiable` 是唯一入口。

---

## 9. 测试清单与结果

`tests/joint_w_m_optimization/test_stage3b_r1_4.py`：**25 passed**

| 编号 | 覆盖 |
|---|---|
| `test_2_1_probes_run_on_numpy_arrays_and_cover_both_signs` | 数组路径、正负、向上 tie、乘法、两路径一致 |
| `test_2_1_probe_set_separates_every_alternative_rounding_mode` | **判别性证明** + 正对照 |
| `test_2_1_gate_refuses_a_directed_rounding_environment` | toward-zero 模拟 → 拒绝 |
| `test_2_2_all_numpy_path_checks_pass_and_are_named` | 8 项检查齐备、各有保证基础 |
| `test_2_2_underflow_evidence_is_not_itself_underflowed` | §3.3 两处证据缺陷的修正 |
| `test_2_2_sqrt_guarantee_is_the_standard_plus_platform_not_a_sample_proof` | 5.4.1、"NOT a proof"、精确根用 Fraction |
| `test_2_2_subnormal_and_nextafter_behaviour_measured_independently` | 不调用 R1.4，独立重推四个事实 |
| `test_2_2_gate_refuses_an_ftz_environment` | FTZ 模拟 → 拒绝并点名 |
| `test_2_3_gate_is_deterministic_and_declares_the_interpreter` | 54 用例、CPython、版本集合、basis |
| `test_2_3_midpoint_directions_are_correct_not_merely_nearest` | 9 个指数的**方向**、subnormal 反向、极值 |
| `test_2_3_direction_helpers_bracket_and_wander_at_most_one_ulp` | 括号性 + 至多 1 ulp |
| `test_2_3_gate_refuses_an_unsupported_interpreter` | PyPy → 拒绝 |
| `test_2_3_contract_records_failure_when_not_strict_and_raises_when_strict` | strict 两种行为 |
| `test_2_4_hand_built_case_where_nearest_rounding_is_below_the_exact_error` | 构造性反例（含前提断言） |
| `test_2_4_r13_field_is_violated_on_a_real_record_and_r14_repairs_it` | 真实记录违反 + 修正 |
| `test_2_4_r13_source_still_contains_the_nearest_rounded_line` | **R1.3 未被篡改** |
| `test_2_5_saturation_switches_at_the_overflow_threshold_not_at_dbl_max` | 三区间切换点 |
| `test_2_5_every_regime_is_still_a_legal_lower_bound` | 四区间下界合法性 |
| `test_2_6_winner_candidate_selects_by_k_not_by_position` | 乱序合成候选 |
| `test_2_6_on_real_r11_results_the_two_extractions_can_differ` | 真实 R1.1 结果 |
| `test_2_6_audit_json_is_self_consistent_and_history_is_untouched` | 自洽 + 历史 sha256 |
| `test_contract_is_recorded_in_the_result_and_is_json_serialisable` | 契约入结果、可序列化 |
| `test_solver_refuses_a_failed_contract_without_falling_back_to_r13` | **无静默降级** |
| `test_r14_does_not_modify_r13_result_fields` | 只改误差字段 |
| `test_no_tautologies_and_no_hash_seeds` | AST 守卫：反恒真断言、反 `hash(str)` 种子 |

与 Stage 4A 测试合跑：**73 passed**（R1.4 25 + Stage 4A 48）。
全量回归 `tests/joint_w_m_optimization`：**6599 passed in 313.04s**，0 失败（新增 73、既有 6526）。

---

## 10. 遗留问题

1. **平台覆盖**：本轮只在 Windows-10 / AMD64 / CPython 3.12.9 / numpy 2.4.3 上验证。Linux、macOS、ARM64（其 `sqrt` 与 subnormal 行为需另行确认）、numpy 1.x 均**未验证**。契约会在这些环境下按声明拒绝或标记，但拒绝本身不等于"已验证安全"。
2. **`float(Fraction)` 的依据是实现性质**：CPython 版本升级可能改变它。门禁每次运行都重跑，但 54 个确定性用例仍是**有限样本**，不是对 CPython 所有输入的证明。依据是"CPython 实现为正确舍入的整数除法"这一实现事实 + 用例验证，与 §3.2 的 `sqrt` 同类但**更弱**（无标准条款背书）。
3. **舍入模式探针只覆盖 add/multiply**：R1.3 还用 `np.sqrt`、`np.nextafter`、减法与除法。减法/除法的最近舍入未单独构造探针（`multiply_nearest` 覆盖了乘法）。若 Review 认为需要，可补 divide/subtract 的中点探针。
4. **§2.6 的巧合正确性**：本批 24=24 是巧合。建议 4B 在生产几何上重跑该审计，确认在更大样本下两种口径是否分歧；本轮不扩大样本。
5. **`n_cases` 从 56 变为 54**：因 §4.3 的命名/量级修正（移除 `e=−1074` 的 4 个误标用例，新增 2 个正确命名的 subnormal 中点）。这是本轮新代码的修正，不涉及 R1.3。