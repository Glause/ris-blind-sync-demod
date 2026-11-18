# Stage 3B-R1.2 — 数学审计报告 (STAGE3B_R1_2_MATHEMATICAL_AUDIT)

**分支** `research/joint-w-m-optimization` · **起始 HEAD** `f1261f09`（任务书给定值，已 `ls-remote` 核实）
**审计对象** `stage3b_r1_1/`（R1.1，已冻结）与 `stage3b_r1/hp_correlation.py`（R1，已冻结）
**对应任务书** §3（审查 R1.1 认证逻辑）、§4（重审相关量误差界）、§5（重建全局最优性认证）
**本报告不修改任何 R1.1 / R1 / Stage 3B / Stage 1–3A 文件。** 下文所有"文档与代码不一致"只在此记录，不回改历史。

> 本节（§1）是任务书 §8 要求报告说明的第 1 项「R1.1 具体有哪些数学问题」。
> 第 2–12 项在 §2 起逐节补齐，与 R1.2 的实现同步落盘。

---

## 0. 审计方法与分级口径

每一条主张都转成**可执行测量**，而不是复述 docstring。核验脚本为一次性临时脚本（已删除），
参照实现是 `stage3b_r1_2/exact_rational.py` 的 `Fraction` 精确相关量与精确目标值——
即从**原始 binary64 输入**直接算出的真值，不是 mpmath 的 50/60 位近似。

发现按严重性分四级，**每条都注明是否有实测触发**，避免把"推导有洞"夸大成"已产生错误结果"：

| 级别 | 含义 |
|---|---|
| **S1 已产生错误输出** | 有实测记录显示函数返回了错误的值或错误的状态 |
| **S2 可构造触发的假证明** | 存在明确的输入构造使认证结论为假，生产数据尚未遇到 |
| **S3 推导不成立** | 结论所依赖的界没有有效证明，实测范围内未被违反 |
| **S4 卫生问题** | 死代码、未用参数、不可复现的测试种子等，不影响正确性主张 |

---

## 1. R1.1 的数学问题

### 1.0 一句话结论

**R1.1 的精确算术是真的，但它精确地回答了另一个问题。**
它把 `Fraction` 用在了 float64 相关量 `all_c[k]` 与 float64 能量 `float(pulse_energy(x))` 上，
证明的是 `J~_k(b) = |b^H c~_k|² / E~_x`，而论文主张的是 `J_k(b) = |b^H c_k|² / E_x`。
在此基础上，`_certify` 又把 `J~` 的精确值和真问题的浮点包络**混着比较**，
最终在生产几何上发出了一个**内层最优性从未被证明**的 `CERTIFIED_UNIQUE`（§1.3，S1）。

---

### 1.1 问题 A：精确比较的对象是 float64 近似，不是原始输入

#### A-1 代码位置

| 行 | 代码 | 问题 |
|---|---|---|
| `certified_bnb.py:338` | `e_x = float(pulse_energy(x))` | float64 近似能量 `E~_x` |
| `certified_bnb.py:411` | `exact_objective(symbols, row, fr(e_x), gain_model)` | `row = all_c[k]` 是 float64 相关量；`fr(e_x)` 是"对近似值取精确 Fraction" |
| `certified_bnb.py:417` | `exact_window_optimum_from_c(row, fr(e_x), gain_model)` | `4^B` 穷举枚举的是 **J~**，不是 J |
| `certified_bnb.py:437` | `_tightness_certificate(row, symbols)` | 在 float 行上判三角界取等 |
| `certified_bnb.py:472,476,477` | `explained` / `residual` / `profile_likelihood` | 三个进入论文表格的量全部建立在 `J~` 上 |

`fr(float(pulse_energy(x)))` **不等于** `exact_e_x(x)`：前者是"把舍入后的 float 逐位精确地 lifted"，
后者是"从 binary64 的 `x` 直接用 `Fraction` 累加 `Re²+Im²`"。两者都是精确有理数，但**是两个不同的有理数**。

#### A-1 实测（48 条记录：4 分段 × 2 增益 × 2 SNR × 3 seed）

```
records where J_float != J_true   : 48/48          ← 无一例外
max rel(E~_x - E_x)               : 3.371e-17
max rel per-component c~ vs c     : 2.204e-16
max rel(J~ - J)                   : 1.805e-16      (seg=(2,)*8, complex, snr=0, k=5)
min nonzero rel(J~ - J)           : 3.859e-19
```

生产几何（`B=16, M=320, N=3200, L=2881`，complex，0 dB，`k=2454`）：

```
explained (R1.1 报告值) = 320.98501617635094
J_true(b)  (精确有理数) = 320.98501617635094      ← 17 位有效数字下看不出差别
|J~ - J|               = 2.241e-14   (rel 6.980e-17)
Fraction(explained) == J_true : False              ← 但精确比较下严格不等
```

#### A-1 后果与分级

**分级 S3（推导层面）+ S1（报告数值层面）。**

*剪枝未被误触发*——这一点必须如实说明，不能夸大。12 条小规模记录的终止 margin 最小为
`6.474e-03`，生产几何为 `21.85`，而 `|J~ − J|` 最大只有 `7.173e-15`，相差 **8–15 个数量级**：

```
records where |J~ - J| EXCEEDS the terminal margin : 0/12
```

但 `explained`、`residual`、`profile_likelihood` 三个量**已经是错的量**（错在 1e-16 相对量级），
它们被写进 `CertifiedResult` 并作为认证产物发布。R1.1 报告 §1.7 表格里
"explained 一致 ≤1e−12"这一列，比较的两边**都是 `J~`**，因此那次一致性检验对本缺陷是盲的。

> 顺带纠正一处 R1.1 自己的表述：`stage3b_r1_1/exact_rational.py:129` 的 `exact_correlations`
> **是纯 `Fraction` 实现，不是 mpmath**。mpmath 版是 `stage3b_r1/hp_correlation.py:131` 的
> `hp_block_correlations`。R1.2 的 `exact_rational.py:102-106` 注释把这两者弄反了，已在本轮修正。

---

#### A-2 `_tightness_certificate` 在 float 行上运行 → 可产生假的最优性证明

**分级 S2。** 这是 A-1 中最危险的一处，因为它输出的不是数值而是**布尔证明**。

`_tightness_certificate`（`certified_bnb.py:280-317`）判据是纯有理数等式，本身正确：

```
Im(p0 · conj(p)) == 0   ∧   Re(p0 · conj(p)) > 0     ⇒   J*_k = J_k(b)
```

但 `:302` 的 `cx, cy = fr(cr.real), fr(cr.imag)` 取的是 **float64 相关量**。
它证明的是"近似向量 `c~` 的各组分量同向"，而这与"`c` 同向"无关。实测构造：

```
exact c = (1, 1 + i·2^-1074) ,  b = (1, 1)
  float-row verdict = True        ← R1.1 走这一条
  exact-row verdict = False       ← Im(p0·conj p1) = -2^-1074 != 0
  三角界是否取等（穷举核验）= False
```

机制很具体：`Im c_1` 的精确值非零，但**下溢到 float64 的 0.0**，于是 `:305` 的
`if px != 0 or py != 0` 把它整个丢掉，一个真正不同向的分量变得不可见。

触发需要"精确值非零但 float 下溢为零"，即相关量求和发生**深度抵消**。
随机数据下概率极低，但通路是打开的，因为：

* `_validate`（`:181-184`）**只拒 NaN/Inf，不拒 subnormal**；
* `correlation_error_bound_v2` 对 subnormal 只计数不拒绝（见 §1.2 B-3）；
* 该函数在 `tests/joint_w_m_optimization/` 下**零测试覆盖**（grep `_tightness_certificate|tightness` 无命中）——
  R1.1 自己的 FINAL_REPORT §3.1 已承认这点，本轮 grep 复核确认仍未补。

而它是 `B > 8` 时获得精确 `J*_k` 的**唯一**途径，SPL 的主要实验全在 `B ≥ 16`。

---

#### A-3 穷举不一致时无条件替换符号序列

**分级 S2。** `certified_bnb.py:422-436`：

```python
else:
    # The sweep's sequence is provably not this window's optimum.
    j_exact = opt.j_star          # ← J~*
    symbols = opt.symbols         # ← argmax of J~
    ...
    is_opt, evidence, n_tied = True, "enumerated_4^B", opt.n_tied
```

注释里那句 "provably not this window's optimum" 只在 **J~** 的意义下成立。
`opt.symbols` 是 `J~` 的 argmax，而 `J` 的 argmax 可以是另一个序列——
当两个序列的 `J` 相差 ~1e-16 相对量级（正是 A-1 测到的量级）时，`J~` 的排序会翻。
替换之后 `evidence` 仍标 `enumerated_4^B`，`is_opt=True`，
于是 `_certify` 会把这个**可能次优的序列**当作已证明的窗口最优。

该分支在已发表的运行中**从未触发**（生产几何 `refine=0`，小规模走的是 `opt.j_star == j_exact` 分支），
所以是潜在缺陷而非已发生错误。

---

### 1.2 问题 B：相关量误差界不覆盖实际执行路径

任务书 §4 明确禁止直接接受 R1 的 `gamma_{q_r+3}` 结论。逐项重推后确认 **两个洞**，
其中一个的误差模型 R1.2 自己的修复也写错了（§1.4 D-1）。

#### B-1 实际执行路径

`fast_scan.py:121`：

```python
out[:, b] = np.correlate(y[lo:], x[lo:hi], mode="valid")[:L]
```

`np.correlate` 对任意 dtype 都走 `array_correlate` 的直接双重循环（不使用 FFT），
内核长度 `q_r`，故每个输出元素是**复数域顺序累加**：

```
c_{k,r} = Σ_{j=0}^{q_r-1} conj(x_{lo+j}) · y_{k+lo+j}
```

每个复数乘积在无 FMA 时是 4 次舍入实乘 + 2 次舍入实加，
`|fl(zw) − zw| ≤ gamma_2 · T(z,w)`，`T(z,w) = (|Re z|+|Im z|)(|Re w|+|Im w|)`。
这一段 R1 的推导**成立**，重推后确认，故

```
|fl(c_{k,r}) − c_{k,r}^exact| ≤ gamma_{q_r+1} · Σ_{i∈I_r} T_i        (★)
```

FMA 收缩只会让真实误差更小，pairwise/SIMD 求和同理，所以 (★) 对一切合理实现都是保守方向。

#### B-2 洞 1：界自身的累加没有被界覆盖

`hp_correlation.py:183-187` 计算 `Σ T_i` 用的是：

```python
acc = np.zeros(L, dtype=np.float64)
for j in range(q):
    acc += w[j] * ay_all[lo + j : lo + j + L]
out[:, r] = np.nextafter(g * acc, np.inf)      # g = gamma(q+3)
```

这里有 **`q` 次舍入乘积** 和 **`q−1` 次舍入累加**，所以正确的模型是

```
|acc − S| ≤ gamma_{2q_r−1} · S ,      S = Σ_{i∈I_r} T_i（精确值）
```

而**不是** `gamma_{q_r−1}`——后者只覆盖加法，漏掉了 `q` 次乘法。实测确认（`seg=(2,3,2)`，
全部 `(k,r)` 组合，`S` 用 `Fraction` 从原始输入精确算出）：

```
worst |acc - S|/S ÷ gamma_(q-1)   = 1.5968     ← > 1，gamma_{q-1} 被实际数据违反
worst |acc - S|/S ÷ gamma_(2q-1)  = 0.5323     ← 正确模型，余量约 2 倍
```

要证 (★) 的界成立，需要 `gamma_{q+3} · acc ≥ gamma_{q+1} · S`，即

```
gamma_{q+3} / gamma_{q+1}  ≥  1 + gamma_{2q_r−1}
```

实测该不等式在 `q = 1 … 1024` 全部成立：

| q | `gamma_{q+3}/gamma_{q+1}` | 需要 `1+gamma_{2q−1}` | 覆盖 |
|---|---|---|---|
| 1 | 2.000000000000 | 1.00000000000000022 | ✅ |
| 20（生产 `B=16`） | 1.095238095238 | 1.00000000000000444 | ✅ |
| 320（samplewise） | 1.006230529595 | 1.00000000000007105 | ✅ |
| 1024 | 1.001951219512 | 1.00000000000022737 | ✅ |

**分级 S3：推导有洞，但被 `+2` 的松弛量完全掩盖，数值上从未失效。**
R1 报告把 `gamma_{q+3}` 里多出的 2 说成"覆盖 `T_i` 自身的舍入（两次加法一次乘法）与 `Σ T_i` 的累加"，
这个说法方向对但账算错了：`T_i` 的舍入已经被 `T_i ≥ |x_i||y_i|` 的结构吸收，
真正需要覆盖的是 `acc` 的 `2q−1` 次舍入。R1.2 改用显式因子，见 §1.4 D-1。

#### B-3 v2 界的实测保守度

对 4 个分段 × 2 增益 × 4 SNR、每条记录抽 12 个窗口，共 **1768 个 `(window, block)` 对**，
以 `Fraction` 精确相关量为参照：

```
violations of R1's v2 bound : 0
worst ratio error/bound     : 0.3890   → 界仅保守 2.6 倍
```

**分级：无违反。** 但要更正一处 R1.2 的表述——`correlation_bounds.py` docstring 里写的
"measured 3-50x slack"与实测不符，实际最紧处只有 **2.6×**。这条已在本轮改正。
2.6× 的余量意味着这个界**不宽裕**：任何进一步的推导疏漏都可能真的把它击穿，
这是必须把误差模型写对（而不是"反正有余量"）的实际理由。

#### B-4 洞 2：退化幅值只计数、不拒绝

**分级 S1（函数返回无意义的界且调用方无从得知）。**

R1 的 `CorrelationBoundReport` 有 `n_subnormal_terms` 和 `n_nonfinite` 两个字段，
但 `correlation_error_bound_v2` **本身不返回任何有效性标志**。实测两个退化记录：

```
subnormal 记录 (y[2:10] = x · 1e-320)
  R1  : bound 全部有限, min = max = 4.941e-324     ← 返回了一个数，且无法拒绝
  R1.2: n_invalid = 15, reasons = ("subnormal: the relative error model does not hold",)

overflow 记录 (y[5] = 1e308·(1+1j))
  R1  : n_inf = 6                                  ← inf 静默进入 upper envelope
  R1.2: n_invalid = 15, reasons = ("overflow: bound is infinite", "subnormal: ...")
```

subnormal 段内相对误差无界，`gamma` 形式的界根本不适用；
`inf` 进入 `_upper_envelope` 后 `np.nextafter(inf, inf) = inf`，
`np.argsort(-inf)` 把这些窗口排到最后——于是**最不可信的窗口被当成最不可能最优的窗口**，
方向恰好反了。R1.1 的 `:230` 有 `np.all(np.isfinite(out))` 检查会抛 `CertificationError`，
算是兜住了 overflow，但 subnormal 一路无声通过。

这也正是 A-2 假证明得以成立的前提：`_validate` 不拒 subnormal，
误差界不拒 subnormal，tightness 判据又把 subnormal 分量当成 0 丢掉。三处都没有守门。

#### B-5 `np.spacing` 不足以覆盖 `np.abs(complex)`

**分级 S3，R1.2 已修。** `_upper_envelope:213-215`：

```python
abs_c = np.abs(all_c)
lo = np.maximum(abs_c - err - np.spacing(abs_c), 0.0)
hi = abs_c + err + np.spacing(abs_c)
```

一个 `np.spacing` = 1 ulp，用来覆盖 `np.abs` 复数模的舍入。
但 `hypot` 路径含平方、求和、开方，标准误差是 `gamma_3`-量级而非 1 ulp。
实测 0/3300 违反（`err` 的余量把它吃掉了），但推导不成立。

R1.2 的修法不是在 `np.abs` 后面补 ulp，而是**根本不对复数求模**：
先对 `|c|²` 做有向外舍入，最后只取一次 IEEE-754 保证正确舍入的 `sqrt`，再向外 1 ulp。
`correlation_bounds.modulus_upper`：

```python
a  = nextafter(|Re c~| + err, +inf)                  # >= |Re c_exact|
b  = nextafter(|Im c~| + err, +inf)                  # >= |Im c_exact|
sq = nextafter(nextafter(a*a,inf) + nextafter(b*b,inf), inf)   # >= |c_exact|^2
return nextafter(sqrt(sq), +inf)                     # >= |c_exact|
```

中途试过更朴素的 `|c| ≤ |Re c| + |Im c|`（完全无开方），**已否决**：
它严格但每项宽至 `√2`，平方后整个包络宽 2 倍，实测使 `B=3`、0 dB 的求解窗口数
从 1 个涨到 4 个。存在更紧的严格形式时，用 4 倍求解数换"没有开方"不是美德。
两版都实测过外向性：

| 形式 | `mu/|c_exact|` 最坏值 | 违反 | 求解窗口数（B=3, 0 dB） |
|---|---|---|---|
| `\|Re\|+\|Im\|+2err`（无开方） | 1.414204（= √2） | 0/124 | 4 |
| **平方有向外舍入 + 单次 sqrt（采用）** | **1.000000** | **0/124** | **1** |

`sum_of_moduli_upper` 在 31 个窗口上同样 0 违反。

#### B-6 修复后的实测保守度（R1.2 vs R1）

对 5 个分段 × 2 增益 × 3 SNR，共 **3300 个 `(window, block)` 对**，参照为 `Fraction` 精确相关量：

| 界 | 违反数 | 最坏 `err/bound` | 保守倍数 |
|---|---|---|---|
| R1 `gamma_{q+3}·ΣT_i` | 0 | 0.3890 | 2.57× |
| **R1.2 `gamma_{q+1}·(1+gamma_{2q−1})·ΣT_i`** | **0** | **0.7780** | **1.29×** |

R1.2 的界**更紧**（两者 `err/bound` 之比 2.000），因为它把 `gamma_{q+3}` 里那个来历不明的
"+2"换成了显式的 `(1+gamma_{2q−1})`。`q=1` 时 `gamma_2·T_1` 就是单次复数乘积的误差，
理论上应当几乎取等——实测 0.778 证实了这一点。**界越紧，推导越需要精确**，
这两件事在本轮是同一件事：正是 D-1 那个 1-eps 的洞，在界变紧之后才真的会变成问题。

---

### 1.3 问题 C：端到端认证链

#### C-1 最严重的一条：生产几何上发出了未证明内层最优性的 `CERTIFIED_UNIQUE`

**分级 S1，实测 4/4 触发。**

生产几何 `B=16, M=320, N=3200, L=2881`，`certified_bnb_r1_1`：

| 增益 | SNR | status | solved | `optimum_evidence` | `j_exact_is_optimum` | `n_refinements` | `j_upper/j_lower` |
|---|---|---|---|---|---|---|---|
| complex | 0 dB | `CERTIFIED_UNIQUE` | 1/2881 | `upper_bound_only` | **False** | 0 | 1.0349 |
| complex | 10 dB | `CERTIFIED_UNIQUE` | 1/2881 | `upper_bound_only` | **False** | 0 | 1.0036 |
| positive_real | 0 dB | `CERTIFIED_UNIQUE` | 1/2881 | `upper_bound_only` | **False** | 0 | 1.0386 |
| positive_real | 10 dB | `CERTIFIED_UNIQUE` | 1/2881 | `upper_bound_only` | **False** | 0 | 1.0036 |

四例的 `safety_level` 全部是 **`certified_exact`**。

机制在 `_certify`（`certified_bnb.py:498-548`）。只解出一个窗口时 `others` 为空，于是：

* `:511` `exact_best = False`（因为 `j_exact_is_optimum` 为 False）→ 跳过全精确分支；
* `:534` `ambiguous = []`（没有对手）→ `:536` `margin = None`；
* `:537` 直接返回 `CERTIFIED_UNIQUE`，理由字符串是
  `"winner's certified lower bound exceeds every rival's certified upper bound"`。

这句理由在**空集上为真**，但它证明的是"没有别的**窗口**更好"，
而不是"这个窗口里没有别的**调制序列**更好"。返回的 `(k, b)` 是联合问题的解，
而 `b` 的内层最优性从未被证明——`j_upper/j_lower = 1.035` 说明该窗口的
`J*` 还可能在比当前 `b` 高出 3.5% 的位置。

这直接推翻 R1.1 FINAL_REPORT 的两处表述：

* §1.3「胜者的最优性由 `_certify` 独立判定，输出三态之一并附证据字符串」——
  判定的只是窗口层面；
* §1.6「生产几何 smoke（`B=16, M=320, L=2881`，0/12 dB × 2 增益）：全部 `CERTIFIED_UNIQUE`」——
  这四个 `CERTIFIED_UNIQUE` **都是本条缺陷的产物**，不是认证成功的证据。

R1.2 的修法（`stage3b_r1_2/certified_bnb.py:399-434`）是把两个命题显式分开：
先查 `best.inner_optimum_certified`，不成立就直接 `UNRESOLVED`，
理由字符串写明"窗口唯一最优已证、返回序列的窗内最优性未证"。

#### C-2 `_certify` 混合了两个不同问题的量

**分级 S2。** `certified_bnb.py:443-447`：

```python
if is_opt and j_exact is not None:
    j_up = float(j_exact)          # ← float(J~*)，不是 J* 的上界
    j_low = min(j_low, j_up)
else:
    j_up = remaining_max           # ← 这个才是 J*_true 的认证上界
```

`j_upper` 因此有两种互不相容的语义，却在 `:534` 被同一个比较消费：

```python
ambiguous = [c for c in others if c.j_upper >= best.j_lower]
```

`best.j_lower` 来自 `_incumbent_lower`，它是**真问题** `J_true(b)` 的向内包络
（该函数用 `err[k]` 补偿了相关量误差，方向是对的）；
`c.j_upper` 在 `is_opt` 分支下是 **`float(J~*_c)`**，对 `J*_true(c)` 既不是上界也不是下界。
若 `J*_true(c) > float(J~*_c)`，该对手会被错误地排除，
`ambiguous` 变空 → 发出 `CERTIFIED_UNIQUE`。

`:536` 的 `margin = best.j_lower - c.j_upper` 同理是**跨问题相减**，
报告出去的 margin 不是真问题的分离度。

#### C-3 剪枝本身是健全的（澄清，不是缺陷）

任务书要求核查剪枝方向，这里如实给出**正面**结论。`certified_bnb.py:373`：

```python
if best is not None and remaining_max < j_lower:      # STRICT
```

* `remaining_max = upper[k] ≥ U_1^{true}(k) ≥ J*_true(k)`（外向，B-1/B-5 的洞不影响方向）；
* `j_lower = best.j_lower ≤ J_true(b_best) ≤ J*_true(best)`
  （`_incumbent_lower` 用 `err[k]` 向内补偿，且 `:445` 的 `min` 只会让它更小）；
* 严格 `<`，并列不会被剪掉。

所以 `J*_true(k) < J*_true(best)`，**剪枝不会丢掉真最优窗口**。
R1.1 在这一点上是对的，R1.2 保留同一结构。
（`conj(b_r)·c_r` 在 `b_r ∈ {±1, ±j}` 时是精确的符号翻转/交换，不引入额外舍入，
而 `:252` 的 `qpsk_index_of_exact` 保证了这个前提。）

#### C-4 incumbent 与 tie-break 用了两套判据

**分级 S2（潜在），实测不触发。** incumbent 在 `:460-461` 由 **float64** `cand.j_lower` 选出：

```python
if best is None or cand.j_lower > best.j_lower or (
        cand.j_lower == best.j_lower and cand.k < best.k):
```

而 `_certify:517` 的 tied 集由**精确** `j_exact` 相等算出，`:474` 返回的却是 `best.k`。
两个判据不同源，故 `best.k != min(tied)` 时仍会返回 `CERTIFIED_TIED_MIN_K`，
而理由字符串断言 `"the smallest k is returned per the documented tie-break"` ——**与返回值矛盾**。

实测该缺陷在现有夹具下不触发，原因值得记录：`B=2` 高斯整数相关量下，
`J* = 49`（`E_x = 2`）的 **392 组解全部满足 `ΣT = 14`**（穷举 `[-10,10]^4` 确认，
distinct sum-T values = `[14]`），于是并列窗口的 `err` 完全相同、`j_lower` 逐位相同、
tie-break 落到 `k` 上：

```
complex       : tied_ks=(3,4,12)      R1.1 k=3  ✅ min(tied)=3
positive_real : tied_ks=(3,4,11,12)   R1.1 k=3  ✅ min(tied)=3
```

但 `positive_real` 一例中 `j_lower` 已经出现分化（`k=11,12` 为 `24.499999999999915`，
`k=3,4` 为 `24.499999999999936`），只是恰好**较小 k 拿到较大下界**。
这是结构性巧合，不是代码保证。R1.2 的修法：incumbent 与 tie-break 都只用精确有理数
（`stage3b_r1_2/certified_bnb.py:350-351, 450-451`）。

#### C-5 `y_norm2` 没有任何误差界

**分级 S3。** `certified_bnb.py:331`：

```python
y_norm2 = float(np.vdot(y, y).real)
```

`N` 个非负项的一次 float64 求和，**无 `gamma`、无 ulp、无区间**，
却直接进入 `residual = y_norm2 - explained`（`:476`）与
`profile_likelihood = -(y_norm2 - explained)`（`:477`）。
实测 `N=52` 时相对偏差 `2.419e-17`：

```
y_norm2 (float np.vdot) = 199.96914164182229
exact ||y||^2           = 199.96914164182229
|float - exact|         = 4.837e-15   rel = 2.419e-17
residual  (报告值)      = 50.794989100890263
exact residual (J_true) = 50.794989100890255     ← 差 8e-15
```

一个自称"认证记录"的结构体里带着两个未认证的浮点量。
`profile_likelihood` 是论文 §4.2 要求的核心指标之一。

#### C-6 卫生问题

**分级 S4。** 三条，均经 grep 复核：

| 位置 | 问题 |
|---|---|
| `certified_bnb.py:235` | `_upper_envelope.last_lower = ...` 用**函数属性**做侧信道，全仓库仅此一处赋值、零处读取——死代码，且不可重入 |
| `certified_bnb.py:83` | `UNCERTIFIABLE` 定义但从未返回；`stage3b_r1_1/__init__.py:44` 的 docstring 却声称"returning `UNCERTIFIABLE` rather than skipping a check" |
| `certified_bnb.py:323` | `sigma: float = 1.0` 被接受但函数体从未使用，故返回记录无法与任何噪声模型对应 |

#### C-7 测试层缺陷（任务书 §6.1/§6.2，本轮已修）

| 位置 | 缺陷 | 状态 |
|---|---|---|
| `test_stage3b_r1_1.py:119` | `assert signed_sum_interval_fsum(...).contains(float(exact)) or True` —— **恒真断言**，正是 R1.1 自己在 docstring 里批评的反模式 | ✅ 已替换为真实的方向断言 |
| `test_stage3b_r1_1.py:230` | `np.random.default_rng(abs(hash((gain_model.value, snr))) % 2**31)` —— Python 字符串哈希按进程随机化（`PYTHONHASHSEED`），该测试**跨进程不可复现** | ✅ 已替换为字面量 seed 表 `R11_SEEDS` |

这两处修改的是**测试**而非冻结的研究代码/结果，且属于任务书 §6 明确点名的整改项。

---

### 1.4 R1.2 自身待修项（本轮自查发现）

审计 R1.1 的同时，本轮已写的 R1.2 代码里查出三处问题，一并记录，不掩盖：

| # | 位置 | 问题 | 级别 |
|---|---|---|---|
| **D-1** | `correlation_bounds.py:187-188` | `acc_inflated = acc*(1+g_sum)` 之后 `e = nextafter(acc_inflated * g_err * (1+g_sum), inf)`，即 `(1+g_sum)` 被乘了**两次**；且 `g_sum = gamma(q−1)` 漏掉 `q` 次乘积舍入，应为 `gamma(2q−1)`。实测 `q=1` 与 `q=3` 时 `(1+gamma_{q−1})² < 1+gamma_{2q−1}` → **不成立** | S3，✅ 本轮已修 |
| **D-2** | `exact_rational.py:102-106` | 注释断言"R1.1 的 `exact_correlations` 是 mpmath 实现"——**错误**，它是纯 `Fraction`；mpmath 版是 `hp_correlation.hp_block_correlations` | S4，✅ 本轮已修 |
| **D-3** | `correlation_bounds.py:110` | docstring 写"measured 3-50x slack"，实测最紧处只有 **2.6×** | S4，✅ 本轮已修 |
| **D-4** | `certified_bnb.py:253`（旧） | `y_norm2 = float(np.vdot(y,y).real)` 无误差界（即 C-5 在 R1.2 的翻版）；另 `sigma` 参数、`QPSK_ALPHABET` 导入均未使用 | S3/S4，✅ 本轮已修 |
| **D-5** | `float_down` / `float_up` | `float(Fraction)` 溢出时抛出含义不清的 `OverflowError: integer division result too large for a float`，而非 §7 要求的明确异常。实测：含 `1e308·(1+1j)` 的记录使精确 `E_x ≈ 1e616` → 崩溃 | **S1，✅ 本轮已修**（改抛 `CertificationError` 并说明原因） |
| **D-6** | `correlation_bounds.py:238-242`（旧） | `zero = acc == 0.0` 之后是空的 `if zero.any(): pass` 分支——看起来像漏掉的检查 | S4，✅ 已改为注释说明 |

D-1 的实测证据：

```
q=1  : R1.2 has (1+g_(q-1))^2 = 1.00000000000000000   needs 1+g_(2q-1) = 1.00000000000000022   SUFFICIENT=False
q=3  : R1.2 has (1+g_(q-1))^2 = 1.00000000000000044   needs 1+g_(2q-1) = 1.00000000000000067   SUFFICIENT=False
q=20 : R1.2 has (1+g_(q-1))^2 = 1.00000000000000444   needs 1+g_(2q-1) = 1.00000000000000444   SUFFICIENT=True
q=320: R1.2 has (1+g_(q-1))^2 = 1.00000000000007105   needs 1+g_(2q-1) = 1.00000000000007105   SUFFICIENT=True
```

修法：单次乘 `(1 + gamma(2q_r − 1))`。修复后 `q = 1 … 320` 全部 `fixed >= old_double`，
且 3300 对上 0 违反（§1.2 B-6）。

---

### 1.5 汇总表

| # | 级别 | 位置 | 问题 | 实测触发 | R1.2 处置 |
|---|---|---|---|---|---|
| A-1 | S3+S1 | `certified_bnb.py:338,411,417,472` | 精确比较的对象是 `J~` 不是 `J`；`explained/residual/profile_likelihood` 是错的量 | 48/48 记录 `J_float != J_true`；误剪 0/12 | ✅ 已解窗口从原始 binary64 重算精确 `c`，`E_x` 精确 |
| A-2 | S2 | `certified_bnb.py:437,302` | tightness 判据跑在 float 行上，subnormal 分量被当 0 丢掉 → 假的 `J*=J(b)` 证明 | 构造 `(1, 1+i·2^-1074)`：float 判 True / exact 判 False | ✅ 判据只接受精确行；subnormal 一律不予认证 |
| A-3 | S2 | `certified_bnb.py:422-436` | 用 `J~` 的 argmax 无条件替换返回序列，仍标 `enumerated_4^B` | 未触发 | ✅ 穷举在精确行上进行 |
| B-1 | — | `fast_scan.py:121` | 执行路径确认为 `np.correlate` 顺序累加，(★) 成立 | 重推确认 | 沿用 |
| B-2 | S3 | `hp_correlation.py:183-187` | 界自身累加的正确模型是 `gamma_{2q−1}`，不是 `gamma_{q−1}` | `gamma_{q−1}` 被实际数据违反（比值 1.597） | ✅ 显式单次 `(1+gamma_{2q−1})` |
| B-3 | S1 | `hp_correlation.py:160-188` | subnormal 只计数不拒绝；overflow 的 `inf` 静默进入排序 | subnormal 记录返回 `4.94e-324` 且无标志；overflow 记录 `n_inf=6` | ✅ 返回 `valid` 掩码，无效窗口改求解不信界 |
| B-4 | — | `correlation_bounds.py` | v2 界实测 0/3300 违反，保守 2.6×（非 docstring 所称 3–50×） | 0 违反 | 更正表述，并改到 1.29× |
| B-5 | S3 | `certified_bnb.py:213-215` | 一个 `np.spacing` 不足以覆盖 `np.abs(complex)` 的 `gamma_3` 误差 | 0/3300 违反 | ✅ `modulus_upper`：平方有向外舍入 + 单次 sqrt，紧度比 1.000000 |
| B-6 | — | — | 修复后界更紧且仍 0 违反（3300 对） | 0 违反 | 已记录 |
| C-1 | **S1** | `certified_bnb.py:509-539` | `others` 为空时直接 `CERTIFIED_UNIQUE`；窗口最优 ≠ 联合最优 | **生产几何 4/4 触发**，`safety_level="certified_exact"` 而 `j_exact_is_optimum=False` | ✅ `inner_optimum_certified` 为假即 `UNRESOLVED` |
| C-2 | S2 | `certified_bnb.py:443-447,534` | `j_upper` 两种语义混用；`float(J~*)` 被当 `J*_true` 的上界 | 未触发 | ✅ 候选比较全部走精确有理数 |
| C-3 | — | `certified_bnb.py:373` | **剪枝方向健全**（正面结论） | 重推确认 | 保留严格 `<` |
| C-4 | S2 | `certified_bnb.py:460-461 vs 517` | incumbent 用 float64、tied 集用精确有理数，`best.k` 可能 `!= min(tied)` | 不触发（`B=2` 并列强制 `ΣT` 相同，392 组全为 14） | ✅ incumbent 与 tie-break 同源 |
| C-5 | S3 | `certified_bnb.py:331,476,477` | `y_norm2` 无任何误差界，却进入 `residual`/`profile_likelihood` | rel 偏差 `2.419e-17` | ✅ 精确 `‖y‖²` |
| C-6 | S4 | `:235, :83, :323` | 死代码侧信道 / 从未返回的状态 / 未用参数 | — | ✅ 不复制，R1.2 已删 `sigma` |
| C-7 | S4 | `test_stage3b_r1_1.py:119,230` | 恒真断言 + `hash()` 种子 | — | ✅ 本轮已修 |
| D-1 | S3 | `correlation_bounds.py:187-188` | `(1+g_sum)` 双乘且 `g_sum` 偏小 | `q=1,3` 不充分 | ✅ 单次 `(1+gamma_{2q−1})`；3300 对 0 违反 |
| D-2 | S4 | `exact_rational.py:102-106` | 注释把 `exact_correlations` 误标为 mpmath | — | ✅ 已更正 |
| D-3 | S4 | `correlation_bounds.py:110` | slack 数字与实测不符 | 实测 2.6× | ✅ 已更正 |
| D-4 | S3/S4 | `certified_bnb.py:253`（旧） | `y_norm2` 无误差界；`sigma`/`QPSK_ALPHABET` 未使用 | — | ✅ 精确 `‖y‖²`；删未用参数与导入 |
| D-5 | **S1** | `float_down`/`float_up` | `float(Fraction)` 溢出抛含义不清的 `OverflowError` | 含 `1e308(1+1j)` 的记录崩溃 | ✅ 改抛 `CertificationError` |
| D-6 | S4 | `correlation_bounds.py:238-242`（旧） | 空的 `if zero.any(): pass` 分支 | — | ✅ 改为注释说明 |

**统计**：S1 四条（A-1 的报告数值、B-3、C-1、D-5）· S2 四条 · S3 五条 · S4 六条。
其中 **C-1 是唯一一条推翻 R1.1 已发表结论的**：
R1.1 FINAL_REPORT §1.6 列出的生产几何四个 `CERTIFIED_UNIQUE` 全部无效。

**R1.2 对同一批记录的状态（实测，4 分段 × 2 增益 × 3 SNR = 24 条）**：

| 场景 | R1.1 | R1.2 | `k` 一致 |
|---|---|---|---|
| `B ≤ 8`（18 条） | 全 `CERTIFIED_UNIQUE` | 全 `CERTIFIED_UNIQUE` | ✅ 且 `J*` 与全窗口穷举精确相等 |
| `B=16` complex（3 条） | `CERTIFIED_UNIQUE` | **`UNRESOLVED`**（`inner_uncert=1`） | ✅ `k=2454`，与 Exact ML 同 |
| `B=16` positive_real, −4 dB | **`UNRESOLVED`** | **`CERTIFIED_UNIQUE`** | ✅ |
| `B=16` positive_real, 0/10 dB | `CERTIFIED_UNIQUE` | `CERTIFIED_UNIQUE` | ✅ |
| 确定性并列记录（2 条） | `CERTIFIED_TIED_MIN_K` | `CERTIFIED_TIED_MIN_K` | ✅ `k=3`，`J*=49` / `49/2` 精确 |

两个方向的变化都是实质性的：复增益 `B=16` 从**假认证**变成诚实的 `UNRESOLVED`（C-1 的修复），
正实增益 `B=16` 低 SNR 从 `UNRESOLVED` 变成**真认证**——因为 `O(B)` 有理数闭式解
对任意 `B` 成立，R1.1 没有用它。**认证率与正确性在本轮同时改善，但这不是巧合：
R1.1 的高认证率正是它不检查内层最优性的结果。**

代价如实报告：生产几何复增益单记录耗时从 R1.1 的 5.7–7.7 ms 升到 15.4–18.9 ms（约 2.7×），
正实增益从 5.7–7.1 ms 升到 15.5–28.0 ms。增量全部来自已解窗口的精确 `Fraction` 重算。

---

### 1.6 §7 边界数值门禁的实测行为

任务书 §7 要求这些情形**不得静默跳过误差检查后继续返回 certified**。R1.2 的实测结果：

| 输入 | 行为 | 判定 |
|---|---|---|
| `y` 含 NaN | `CertificationError: y contains NaN or Inf` | ✅ 拒绝 |
| `y` 含 Inf | 同上 | ✅ 拒绝 |
| `complex64` 输入 | `CertificationError: unsupported dtype ... binary64 only` | ✅ 拒绝（误差模型对 24 位尾数不成立） |
| `N < M` | `CertificationError: no legal window exists` | ✅ 拒绝 |
| 空 `y` / 空 `x` | `CertificationError` | ✅ 拒绝 |
| `y` 含 `1e308·(1+1j)`（overflow） | `CertificationError: the exact value … does not fit in binary64` | ✅ 拒绝（D-5 修后） |
| `y` 缩放到 `1e-320`（subnormal） | **返回 `CERTIFIED_UNIQUE`**，`n_bound_invalid=18` | ✅ 正确，见下 |

**subnormal 为何应该返回认证而不是拒绝**，这一条必需说清楚，否则看上去像漏洞：

```
L = 9   solved = 9   pruned = 0   bound_invalid = 18   inner_uncert = 0
status = CERTIFIED_UNIQUE
```

两个事实共同保证它是真证明：

1. **subnormal 仍然是精确的二进有理数。** `Fraction(5e-324)` 逐位精确，
   所以 `exact_e_x`、`exact_correlation_row`、`exact_objective` 全程不受影响。
   失效的只是**相对误差模型**（`gamma_n` 形式），而那只用于 float64 上界。
2. **界无效 ⇒ 该窗口绝不依赖该界被剪掉。** `certified_bnb.py:277-279` 的
   `bound_trustworthy = cb.window_valid(k)` 为假时跳过剪枝分支，于是全部 9 个窗口
   都被精确求解（`solved == L`，`pruned == 0`）。穷举全部窗口后的精确有理数比较
   本身就是完整证明，不需要任何界。

即：subnormal 下算法**退化为全窗口穷举精确求解**，变慢但不失真。
对比 R1：同一条记录上 `correlation_error_bound_v2` 会返回一个有限的 `4.94e-324`
且**没有任何有效性标志**（§1.2 B-3），调用方无从拒绝，剪枝照样进行。

一个设计细节：`upper` 中出现 `inf` 也不报错。`inf` 在严格 `<` 比较下永远为假，
所以这样的窗口**永远不会被剪掉**，而是被精确求解——安全方向是自动的。
R1.1 则是在 `:230` 直接 `raise`，把一条本可完整求解的记录整条拒掉。

---

## 2. R1.2 的完整数学模型

### 2.1 问题

给定原始 binary64 输入 `y ∈ C^N`、参考 `x ∈ C^M`（`|x_i| = 1`）、已知分段展开矩阵
`S ∈ {0,1}^{M×B}`，求解

```
(k*, b*) = argmax_{k ∈ {0..L-1}, b ∈ Q^B}  J_k(b),      L = N - M + 1
J_k(b)   = |b^H c_k|² / E_x                              （复增益）
J_k(b)   = [Re(b^H c_k)]₊² / E_x                         （正实增益）
c_k      = S^H X^H P_k^H y,   c_{k,r} = Σ_{i∈I_r} conj(x_i)·y_{k+i}
E_x      = Σ_{i=1..M} |x_i|²
```

`Q = {1, j, −1, −j}`，`I_r = [n_{r−1}, n_r)`，`Σ_r q_r = M`，`q_r = |I_r|`。
**`B`、`q_r`、`M`、`L` 全部可变**；`B=16, q=20` 只是一组配置输出，不是先验。

### 2.2 认证要证明的两个命题（R1.1 把它们混为一谈）

| | 命题 | R1.1 | R1.2 |
|---|---|---|---|
| **(i) 窗口层面** | `∀k' ≠ k*: J*_{k'} < J*_{k*}` | ✅ 方向健全 | ✅ |
| **(ii) 序列层面** | `J_{k*}(b*) = J*_{k*}` | ❌ **从未证明** | ✅ 精确证明 |

`(k*, b*)` 是**联合**问题的解，只有 (i)∧(ii) 同时成立才是全局最优。
C-1 的根源正是只证了 (i) 就宣布 `CERTIFIED_UNIQUE`。

### 2.3 三层数值语义（不得混淆）

| 层 | 记号 | 定义 | 用途 |
|---|---|---|---|
| 原始精确 | `J_true` | 用 `Fraction` 从 `x,y` 直接算 | **唯一可用于认证的层** |
| 浮点计算 | `J_float` | 用 `all_c[k]` 与 `float(pulse_energy(x))` | 仅用于快速求解器内部 |
| 二者之差 | `J_float − J_true` | 由 §4 的误差界控制 | 只用于**上界**方向 |

`float_versus_true_objective()` 把三者作为**三个独立的数**返回，从不合并。
实测 `J_float ≠ J_true` 在 48/48 条记录上成立，相对差 3.859e-19 – 1.805e-16。

---

## 3. 原始输入的精确有理数表示

### 3.1 为什么精确算术在这里是**可用**的，而不只是"更好"

关键事实链，每一步都是可验证的：

1. **binary64 就是二进有理数。** 任何有限 float64 值 `v = m·2^e`，`m ∈ Z`，
   因此 `Fraction(v)` **逐位精确**，不经十进制字符串、不丢位。
   （`fr()` 的实现禁止 `Decimal(str(v))` 路径，正是为此。）
2. **二进有理数对加减乘封闭。** 故 `c_{k,r} = Σ conj(x_i)·y_{k+i}` 的实部与虚部
   都是二进有理数——`c_k` 是**高斯有理数**。
3. **QPSK 字母表是高斯整数。** `{1, j, −1, −j}` 精确可表示。
4. 故 `b^H c_k` 的实虚部是二进有理数，`|b^H c_k|²` 是**非负二进有理数**，
   `E_x = Σ|x_i|²` 是**正二进有理数**。
5. 因此 **`J_k(b)` 是精确有理数**，两个候选是否数学并列由 `Fraction` 相等判定——
   **这是证明，不是"50 位精度下一致"**。

subnormal 不破坏这条链：`Fraction(5e-324)` 依然逐位精确。失效的只是
`gamma_n` 形式的**相对**误差模型，而它只服务于 float64 上界（§1.6）。

### 3.2 精确 `E_x` 与 float `E_x` 的实测差

```
E_x float  = 9.0
E_x exact  = 46730671726813449516868716146606953 / 5192296858534827628530496329220096
相对差     = 1.84e-17
```

差之所以存在，是因为 `lfm_reference` 的 `cos/sin` 是 float64 近似，
`Re² + Im²` 不精确等于 1。**这是正确行为**：`E_x` 是"这段 binary64 参考信号的能量"，
不是"数学上理想的单位模脉冲的能量"。R1.2 认证的是前者，因为那才是收到的数据。

### 3.3 实现位置

| 量 | 函数 | 复杂度 | 说明 |
|---|---|---|---|
| `E_x` | `exact_e_x(x)` | `O(M)` | 复用 R1.1（已是纯 `Fraction`，冻结未改） |
| `c_{k,r}` | `exact_correlation_row(y,x,seg,k)` | `O(M)` | **只对已求解窗口**做，绝不对全部 `L` |
| `J_k(b)` | `exact_objective(b,c,e_x,gm)` | `O(B)` | 复用 R1.1 |
| `‖y‖²` | `certified_norm2(y)` | `O(N)` 向量 | 见 §8.3：改为**有界 float** 而非精确 |
| 增益 `g` | `exact_gain(b,c,e_x,gm)` | `O(B)` | 精确高斯有理数，含 gauge |

---

## 4. 相关量误差界的完整推导（对应实际执行路径）

### 4.1 执行路径（不是理想路径）

`fast_scan.py:121`：

```python
out[:, b] = np.correlate(y[lo:], x[lo:hi], mode="valid")[:L]
```

`np.correlate` 对任意 dtype 都走 `array_correlate` 的直接双重循环（**不用 FFT**），
内核长度 `q_r`，故每个输出元素是复数域**顺序累加**：

```
c_{k,r} = Σ_{j=0}^{q_r−1} conj(x_{lo+j}) · y_{k+lo+j}
```

### 4.2 单次复数乘积的误差

无 FMA 时，`(a+bi)(c+di)` 是 **4 次舍入实乘 + 2 次舍入实加**：

```
|fl(ac) − ac| ≤ eps·|ac|,  |fl(bd) − bd| ≤ eps·|bd|
|fl(t1 − t2) − (ac − bd)| ≤ eps|ac| + eps|bd| + eps|fl(t1−t2)| ≤ gamma_2·(|ac|+|bd|)
```

虚部同理。记 `T(z,w) = (|Re z|+|Im z|)(|Re w|+|Im w|)`，则

```
|fl(zw) − zw| ≤ |ΔRe| + |ΔIm| ≤ gamma_2 · T(z,w)                          (P1)
```

**`T` 而非 `|z||w|` 是关键**：`T ≤ 2|z||w|`，且当两操作数都满足 `|Re| = |Im|` 时
**取等**。单位模 LFM 样本在 45° 处乘以 QPSK 加权的接收样本，正是这种情形。
实测 `ΣT_i / Σ|x_i||y_i|` 在真实记录上为 **1.563–1.986**，对抗构造下精确达到 **2.0000**。
Stage 3B 用 `Σ|x||y|` 替换 `ΣT`，界可偏小近 2 倍——这是 R1 修复的第一件事。

`T_i` 本身为何便宜：`|·|` 在 IEEE-754 下是**精确**的符号翻转，
故 `T_i` 只由两次加法与一次乘法引入舍入。

### 4.3 累加与合并

顺序累加 `q_r` 个乘积，标准前向误差：

```
|fl(Σ p_i) − Σ p_i| ≤ gamma_{q_r−1} · Σ|p_i|                              (P2)
```

由 `|p_i| ≤ T_i` 与 `|fl(p_i)| ≤ (1+gamma_2)T_i`，代入并用恒等式
`gamma_a + gamma_b + gamma_a·gamma_b = gamma_{a+b}` 合并：

```
┌─────────────────────────────────────────────────────────────┐
│ |fl(c_{k,r}) − c_{k,r}^exact| ≤ gamma_{q_r+1} · Σ_{i∈I_r} T_i │   (★)
└─────────────────────────────────────────────────────────────┘
```

**保守方向核查**：若 numpy 用 FMA 收缩乘积，真实误差更小；若用 pairwise/SIMD 求和，
误差也更小（`gamma_{⌈log2 q⌉} ≤ gamma_{q−1}`）。故 (★) 对一切合理实现都成立。
**唯一的失效前提**是"误差超过 `gamma_{q−1}` 的数据相关重结合"——已在 §12 列为范围限制。

### 4.4 界自身的累加（Gap 1 的正确模型）

`Σ T_i` 由如下循环算出：

```python
acc = np.zeros(L)
for j in range(q):
    acc += ax[lo+j] * ay[lo+j : lo+j+L]
```

这是 **`q` 次舍入乘积 + `q−1` 次舍入累加**，故

```
|acc − S| ≤ gamma_{2q−1} · S ,     S = Σ_{i∈I_r} T_i（精确值）              (P3)
```

**不是 `gamma_{q−1}`**——后者只覆盖加法。实测确认（全部 `(k,r)`，`S` 用 `Fraction`
从原始输入精确算出）：

```
worst |acc − S|/S ÷ gamma_{q−1}   = 1.5968    ← > 1，gamma_{q−1} 被数据违反
worst |acc − S|/S ÷ gamma_{2q−1}  = 0.5323    ← 正确模型，余量约 2 倍
```

要由 `acc` 得到 (★) 的界，需要 `gamma_{q+1}·S ≤ gamma_{q+1}·acc·(1+gamma_{2q−1})`，
于是 R1.2 取

```
e[k,r] = nextafter( acc · (1 + gamma_{2q_r−1}) · gamma_{q_r+1} , +inf )       (†)
```

`(1+gamma_{2q−1})` **只乘一次**。R1.2 自己的第一版把它乘了两次且用 `gamma_{q−1}`，
实测在 `q=1` 与 `q=3` 时 `(1+gamma_{q−1})² < 1+gamma_{2q−1}`——不充分。已修（D-1）。

### 4.5 实测保守度

3300 个 `(window, block)` 对，参照为 `Fraction` 精确相关量：

| 界 | 违反 | 最坏 `err/bound` | 保守倍数 |
|---|---|---|---|
| R1 `gamma_{q+3}·ΣT` | 0 | 0.3890 | 2.57× |
| **R1.2 `(†)`** | **0** | **0.7780** | **1.29×** |

R1.2 的界**更紧**。`q=1` 时 `gamma_2·T_1` 就是单次复数乘积的误差，理论上几乎取等，
实测 0.778 证实了这一点。

### 4.6 从 `c` 的误差到 `U_upper`：`|c|` 不经 `hypot`

需要 `Σ_r |c_exact,k,r|` 的外向界。R1.1 用 `np.abs(all_c)`，其 `hypot` 路径
（平方→加→开方）的标准误差是 `gamma_3`，却只付了 1 个 `np.spacing`（B-5）。
R1.2 完全不对复数求模：

```
|Re c_exact| ≤ |Re c_float| + err        （err 界的是复数模，故也界每个分量）
|Im c_exact| ≤ |Im c_float| + err
a = nextafter(|Re c_float| + err, +inf)  ≥ |Re c_exact|     ← |·| 精确，加法 1 次舍入
b = nextafter(|Im c_float| + err, +inf)  ≥ |Im c_exact|
s = nextafter(nextafter(a²,+inf) + nextafter(b²,+inf), +inf) ≥ a²+b² ≥ |c_exact|²
|c_exact| ≤ nextafter(sqrt(s), +inf)                        ← IEEE-754 要求 sqrt 正确舍入
```

**只有 `sqrt` 一处开方，且 IEEE-754 强制其正确舍入**，与 `hypot` 的复合误差不同。
实测 `mu/|c_exact|` 最坏 = **1.000000**，0/124 违反。

曾试过更朴素的 `|c| ≤ |Re c| + |Im c|`（完全无开方）：严格但每项宽至 `√2`
（实测最坏 **1.414204**），平方后包络宽 2 倍，使 `B=3`、0 dB 的求解窗口数
从 **1 涨到 4**。**存在更紧的严格形式时，用 4 倍求解数换"没有开方"不是美德**，已否决。

行求和：`sum_of_moduli_upper` 对 `B` 个**非负**项用 `gamma_{B−1}` 膨胀
（pairwise 的真实界是 `gamma_{⌈log2 B⌉}`，故这是保守方向）。
最后 `s²` 与 `/E_x` **各付一个外向 ulp**——R1.1 只用了一个尾随 `nextafter` 覆盖两次舍入。

---

## 5. QPSK 内层精确求解的正确性证明

### 5.1 正实增益：`O(B)` 有理数闭式，对**任意** `B` 成立

```
max_{b∈Q^B} [Re(b^H c)]₊ = [ Σ_r max(|Re c_r|, |Im c_r|) ]₊
```

**为何无开方**（这一点极易搞错）：固定 `r`，四个字母表选择给出
`Re(conj(q)·c_r) ∈ {a_r, b_r, −a_r, −b_r}`（其中 `c_r = a_r + i b_r`）。
逐坐标独立可分，故最大值是**这四个有理数之一**，不是它们的模。
`Σ_r` 与平方都保持有理，`E_x` 是有理数 ⇒ **`J*_k` 是精确有理数**。

复杂度 `O(B)` 次有理数运算，**与 `4^B` 无关**。这是本轮最有价值的正面结果：
正实增益在任意 `B` 下都能完整认证，包括 `B=320` 的 samplewise 情形。

并列计数：逐坐标取最大值的多重度之积（`n_tied`）。
Tie-break 与 `phase_sweep.recover_symbols` 一致——按字母表序 `(1, j, −1, −j)`
取**第一个**最大值，故精确解与 float64 解在精确并列时返回**同一**序列。

### 5.2 复增益：`t = tan φ` 有理参数化，对**任意** `B` 精确

**这是本轮的核心数学结果，它推翻了 R1.2 早期草稿写下的"不可能"论断。**

起点是任务书 §4 的恒等式：

```
max_{b∈Q^B} |b^H c| = max_{φ∈[0,π/2)} ψ_c(φ),
ψ_c(φ) = Σ_r max(|Re(e^{−iφ}c_r)|, |Im(e^{−iφ}c_r)|)
```

（证明：`|z| = max_φ Re(e^{−iφ}z)`，交换两个 `max`，内层对 `b_r` 逐坐标可分，
`max_{q∈Q} Re(conj(q)w) = max(|Re w|, |Im w|)`。）

`ψ_c` 以 `π/2` 为周期（`φ → φ+π/2` 使 `w → −i·w`，交换 `|Re|` 与 `|Im|`），
故 `t = tan φ` 在 `t ∈ [0, ∞)` 上扫过整个定义域一次。代入
`cos φ = 1/√(1+t²)`、`sin φ = t/√(1+t²)`：

```
R_r = (a_r + b_r t)/√(1+t²),      I_r = (b_r − a_r t)/√(1+t²)
```

**步骤 1——事件点全是有理数。** `|R_r| = |I_r|` ⟺ `(a+bt)² = (b−at)²`：

```
(a+bt)² − (b−at)² = [(a−b) + t(a+b)] · [(a+b) + t(b−a)] = 0
⟹  t = (b−a)/(a+b)   或   t = (a+b)/(a−b)
```

两根之积 `= −1`，故**恰有一根非负**，落在 `t` 的值域内。
退化情形 `a+b=0` 与 `a−b=0` 各只剩一根 `t=0`（代码在除之前判分母，**不用容差**）。

**步骤 2——只有这些事件点重要。** 在 `|R_r|` 被选中的区间内部 `R_r` 不会变号：
`R_r = 0 ⟹ |R_r| = 0 ≤ |I_r|`，故该处选中的是 `|I_r|`，除非 `I_r` 也为 0；
而 `R_r = I_r = 0` 且 `1+t² ≠ 0` 迫使 `a_r = b_r = 0`（零块，对任何 `φ` 贡献 0）。
对 `I_r` 对称同理。**故被选中分支的符号在每个开区间内恒定。**

**步骤 3——区间内是 `A cos φ + B sin φ`。** 取区间内任一有理测试点 `t₀`
读出各块的分支与符号，则

```
ψ_c = (A + B̃ t)/√(1+t²),     A, B̃ ∈ Q
```

**步骤 4——候选值全是有理数（的平方）。** 令 `g(t) = (A+B̃t)/√(1+t²)`：

```
g'(t) = (B̃ − A t)/(1+t²)^{3/2}
```

唯一内部驻点 `t* = B̃/A`（需 `A ≠ 0`），且**仅当 `A > 0` 时是极大**，
此时 `g(t*)² = A² + B̃²` ∈ Q。端点处 `g(t_e)² = (A+B̃t_e)²/(1+t_e²)` ∈ Q。
`t → ∞` 端无需单独候选：`ψ_c` 在紧 circle `[0, π/2]` 上连续且
`ψ_c(π/2) = ψ_c(0)`，而 `t=0` 总被显式求值（`ψ_c(0) = Σ_r max(|a_r|,|b_r|)`）。

**步骤 5——比较即证明。** `ψ_c ≥ 0` 恒成立，故对非负候选
`g₁ > g₂ ⟺ g₁² > g₂²`，而每个 `g²` 都是有理数。于是

```
┌──────────────────────────────────────────────────────┐
│ J*_k = max_{b∈Q^B} |b^H c_k|² / E_x  对任意 B 是精确有理数 │
└──────────────────────────────────────────────────────┘
```

**无开方、无容差、无精度阶梯、无 `4^B` 穷举、无"高精度近似"。**

**早期草稿错在哪**：它说 `ψ_c` 的全局极大可落在"内部事件点"，而该点 `ψ_c` 属于
`Q` 的无理扩张。**事件点的角度 `φ_r` 确实无理**（含 `arg c_r` 与 `π/4`），
但算法从不需要 `φ_r` 的数值——它需要的是事件的**顺序**和候选值的**大小**，
而 `t = tan φ` 把前者变成有理数排序，把后者变成有理数平方的比较。
"角度无理"推不出"最优值不可精确求得"。

**复杂度**：事件构造 `O(B)` 次有理运算 + 排序 `O(B log B)` 次精确比较
+ 逐区间分支判定 `O(B²)`。位宽可控（输入是二进有理数）：
生产记录 `B=16, M=320` 上，最优值分子 **322 位**、分母 **311 位**。

**实测墙钟**（对从真实记录精确提升的相关行）：

| 配置 | `n_breakpoints` | 精确提升 | 精确扫描 |
|---|---|---|---|
| `B=16, M=320` | 16 | 5.91 ms | **5.43 ms** |
| `B=160, M=160` | 160 | 2.98 ms | 394.61 ms |
| `B=320, M=320` | 320 | 5.00 ms | 1528.46 ms |

**验证**（三条独立参照）：

| 参照 | 覆盖 | 结果 |
|---|---|---|
| `4^B` 精确穷举（结构独立：无事件逻辑、无分支选择、无候选公式） | `B=1..7`，137 例 | **0 失配** |
| 稠密 float `φ` 扫描（40 万点，独立代码路径） | `B=2,5,9,16` | 一致到 **4e-13 – 3.5e-15**（即该参照自身的离散化误差） |
| 生产记录上 vs `phase_sweep.exact_phase_sweep(...).value²` | `B=16` | **相对差 0.00e+00** |

退化用例已覆盖：全零块、`t=0` 处事件（`a=b`）、深度抵消（`±2^-40`）、
大动态范围（`10^12` vs `1`）、重复事件（6 个相同块 → **1** 个事件点）。

### 5.3 三角界取等的精确判据（`O(B)` 快速通道）

```
U_1(k) = (Σ_r |c_{k,r}|)²/E_x = J_k(b)  ⟺  所有非零 conj(b_r)c_{k,r} 同向
```

对 `p = conj(b_r)c_r`、`q = conj(b_s)c_s`，同向 ⟺

```
Im(p·conj q) = 0   ∧   Re(p·conj q) > 0
```

两者都是**纯有理数等式/不等式**——只有交叉相乘，**无开方、无容差**。
成立时 `J*_k = J_k(b)` 得证，代价 `O(B)`，远低于 §5.2 的 `O(B²)`。
故 `certified_bnb` 的顺序是：`B≤8` 穷举（独立 oracle）→ 取等判据（`O(B)`）→ 精确扫描（`O(B²)`）。

**必须在精确相关行上运行**：A-2 已证在 float 行上运行会因 subnormal 分量被当作 0
而产生**假证明**（构造 `(1, 1+i·2^-1080)`：float 行判 True，精确行判 False）。

### 5.4 增益与 gauge

```
复增益   : g = (b^H c_k)/E_x,        gauge 自由度 b→q·b, g→g/q，规范 b₁=1 ⇒ 报告 g·b₁
正实增益 : g = [Re(b^H c_k)]₊/E_x,   无 gauge 自由度，禁止旋转
```

R1.1 用 `complex(np.vdot(symbols, row))/float(e_x_exact)` 算增益——**又是从 `c~` 出发**
（A-1 在报告量上的翻版）。R1.2 用 `exact_gain()` 在精确相关行上算，返回精确高斯有理数。
实测差 1.4e-16 相对量级。

**实测规范不变性**（`g·b` 必须与 gauge 选择无关）：

| 增益 | `\|g_raw − g_true\|/\|g_true\|` | `\|g_gauged − g_true\|/\|g_true\|` | gauge 不变性违反 | `b₁` |
|---|---|---|---|---|
| complex, 0 dB | 1.4031（**不可比**，被 gauge 旋转） | 0.0172 | **0.00e+00** | `1j` |
| complex, 10 dB | 1.4107 | 0.0054 | **0.00e+00** | `1j` |
| positive_real, 0 dB | 0.0207 | 0.0207（**未旋转**） | **0.00e+00** | `1+0j` |
| positive_real, 10 dB | 0.0065 | 0.0065 | **0.00e+00** | `1+0j` |

正实增益下 `g_gauged == g` 且 `b₁` 恒为 `1`，即**没有套用复增益的相位旋转规则**
（任务书 §3.3 的硬性要求）。

---

## 6. B1 上界与安全停止条件

### 6.1 上界

三角不等式给出，对任意 `b ∈ Q^B`：

```
|b^H c_k| = |Σ_r conj(b_r) c_{k,r}| ≤ Σ_r |b_r|·|c_{k,r}| = Σ_r |c_{k,r}|
⟹  U_1(k) = (Σ_r |c_{k,r}|)² / E_x  ≥  J*_k
```

`U_1` 是**真实**相关量的函数。代码只能拿到 `c~`，故必须构造 `U_upper(k) ≥ U_1(k)`：

```
|c_exact,k,r| ≤ modulus_upper(c~[k,r], err[k,r])                     （§4.6，逐块外向）
Σ_r |c_exact,k,r| ≤ sum_of_moduli_upper(...)                          （gamma_{B−1} 膨胀 + 1 ulp）
U_upper(k) = nextafter( nextafter( s_hi², +inf ) / E_x^lo, +inf )     （两次舍入各付 1 ulp）
E_x^lo = float_down(exact_e_x(x))                                     （精确值向下取整，非 gamma 膨胀）
```

每一行的方向都是**向外**，故 `U_upper(k) ≥ U_1(k) ≥ J*_k`。
实测：全部窗口 × 两种增益，`float(J*_k) ≤ U_upper(k)` **零违反**。

`E_x^lo` 由精确有理数向下取整得到，区间宽 **1 ulp**；
R1.1 用的 `certified_e_x` 是 `gamma_{M+2}` 膨胀的 float 区间，宽约 `1e-14` 相对量级。
两者都外向、都健全，但前者紧得多，且不依赖任何求和误差模型。

### 6.2 安全停止条件

```
┌────────────────────────────────────────────────┐
│  max_{k∈R} U_upper(k)  <  J_lower(incumbent)    │   严格小于
└────────────────────────────────────────────────┘
```

`R` 是尚未精确求解的窗口集。窗口按 `U_upper` **降序**访问（`np.argsort(-upper, kind="stable")`，
并列时稳定排序给出**较小 k 优先**），故 `R` 的最大值就是当前窗口的 `U_upper`，`O(1)` 可得。

`J_lower` 取 `float_down(J*_inc)`——即**已证明**的 incumbent 精确目标值向下取整。
于是

```
∀k ∈ R:  J*_k ≤ U_upper(k) ≤ max_{k∈R} U_upper(k) < float_down(J*_inc) ≤ J*_inc
```

**严格小于号是必需的**：`≤` 会剪掉上界恰好等于 incumbent 的窗口，而那可能是并列最优，
与"最小 k"的 tie-break 约定冲突（这正是 legacy B1 的 F6 缺陷）。

**三个方向性保证，逐条落实到代码**：

| 要求 | 实现 | 位置 |
|---|---|---|
| `U_upper` 外向 | `modulus_upper` + `sum_of_moduli_upper` + 双 `nextafter` | `correlation_bounds.py` |
| `J_lower` 内向 | `float_down(精确 J*)`，精确值来自原始输入 | `certified_bnb.py:429` |
| 界无效则**不得**用于剪枝 | `bound_trustworthy = cb.window_valid(k)` 为假即跳过剪枝分支 | `certified_bnb.py:277-279` |

第三条是 R1 缺失的：subnormal 下相对误差模型失效，此时**改为精确求解该窗口**，
而不是拿一个无意义的界去剪。实测 subnormal 记录：`pruned = 0`、`solved = L`，
退化为全窗口穷举精确求解，结论仍然正确（§1.6）。

### 6.3 incumbent 与返回候选必须是同一个

R1.1 的 `best.j_lower`（float）与 `_certify` 的 `tied`（精确有理数）**判据不同源**（C-4）。
R1.2 两者都用 `_best_exact(w)`：

```python
cand_exact = j_star if inner_ok else j_feasible          # 精确有理数
if best is None or cand_exact > _best_exact(best) or (
        cand_exact == _best_exact(best) and (k < best.k or not best.inner_optimum_certified)):
    best, best_lower = w, float_down(cand_exact)
```

剪枝读 `best_lower`，返回用 `best.k`，`_certify` 比 `_best_exact(best)`——**同一个量**。
并列时优先较小 `k`，其次优先内层已认证者，故 `best.k == min(tied_ks)` 由构造保证。

---

## 7. 最终全局最优性证明

`_certify` 发出 `CERTIFIED_*` 之前必须分别证成 §2.2 的 (i) 与 (ii)：

**(ii) 序列层面（先查，因为它是 R1.1 漏掉的那一条）**

```
best.inner_optimum_certified == True
```

其证据来自三条互不相同的精确路径之一：

| `inner_method` | 适用 | 强度 |
|---|---|---|
| `enumerated_4^B` | `B ≤ 8`（复增益） | 穷举全部 `4^B` 精确有理数目标值 |
| `closed_form_positive_real` | **任意 `B`**（正实增益） | `O(B)` 有理数闭式，§5.1 |
| `exact_rational_phase_sweep` | **任意 `B`**（复增益） | `t=tan φ` 有理参数化，§5.2 |
| `tightness_certificate` | 任意 `B`，三角界取等时 | 纯有理数等式，§5.3 |

为假则**直接 `UNRESOLVED`**，理由字符串写明"窗口唯一最优已证、返回序列的窗内最优性未证"。
**不存在**"降级为 float64 选择后仍标 certified"的代码路径。

**(i) 窗口层面**

* **已求解的对手**：逐个比较精确有理数 `_best_exact(w)`。
  `tied = {w : J*_w == J*_best}`，`worse = {w : J*_w < J*_best}`；
  若 `len(tied) + len(worse) != len(solved)`，说明有对手的精确目标值**超过**胜者，
  即 incumbent 跟踪不一致 → `UNRESOLVED`（这是 bug 守卫，不是正常路径）。
* **未求解的窗口**：全部由 §6.2 的严格不等式剪掉，故
  `J*_k < float_down(J*_best) ≤ J*_best`。注意剪枝用的 `best_lower` 与最终
  比较用的 `best_j` 来自**同一个** `_best_exact(best)`，不可能漂移。

**并列判定**：`len(tied) == 1` → `CERTIFIED_UNIQUE`；否则 → `CERTIFIED_TIED_MIN_K`
并返回完整 `tied_ks`，胜者为 `min(tied_ks)`。相等由 `Fraction ==` 判定，
**这是数学并列的证明**，不是"两个 float 相同"也不是"差值小于容差"。

**实测（54 条记录，四方对比）**：

| 方法 | 内层最优性已证 | `CERTIFIED_UNIQUE` | `UNRESOLVED` |
|---|---|---|---|
| R1.1 | **12 / 54** | 48 | 6 |
| **R1.2** | **54 / 54** | **54** | **0** |

R1.1 那 48 个 `CERTIFIED_UNIQUE` 中，**36 个的内层最优性从未被证明**
（全部 `B > 8` 的 cell：非等长 B=14 的 12 条、生产 B=16 的 18 条、samplewise B=32 的 6 条）。
只有 `small_exact_b3`（B=3）那 12 条走了穷举，是真认证。

---

## 8. 数值边界与不能认证的情况

### 8.1 拒绝认证（抛 `CertificationError`）

| 输入 | 理由 |
|---|---|
| `y` 或 `x` 含 NaN / Inf | 误差模型不适用，不存在有限界 |
| dtype 非 binary64（如 `complex64`） | 全部界按 53 位尾数推导，对 24 位**不成立** |
| `N < M` | 无合法窗口 |
| 空 `y` 或空 `x` | 问题无定义 |
| 精确值超出 binary64（如 `E_x ≈ 1e616`） | 有向舍入不存在；`float(Fraction)` 会抛含义不清的 `OverflowError`，已包装（D-5） |

### 8.2 不拒绝，但退化为穷举精确求解

subnormal 记录：界无效 → 该窗口不得靠界剪掉 → 全部窗口精确求解 → 仍给出正确认证（§1.6）。
**这是设计，不是漏洞**：subnormal 仍是精确二进有理数，失效的只是**相对**误差模型。

### 8.3 `‖y‖²`：有界 float，而非精确有理数

C-5 指出 R1.1 的 `float(np.vdot(y,y).real)` 无任何误差界。第一版修法是精确 `Fraction`
累加——严谨，但实测 **N=3200 时耗 26.2 ms**，超过整个认证搜索其余部分之和（23.0 ms），
且它落在所有计时段之外，使 51.4 ms 的运行里有 **28 ms 无从归账**。

改为**有界 float**：`certified_norm2(y)` 返回 `(s, err)`，`err = s·gamma_{N+1}`
向外 1 ulp，推导见 `interval_sum.py` 的 docstring（各项非负，故无抵消，
`gamma` 形式在此是紧的而非仅仅成立）。实测 `N=3200`：`err/s = 3.6e-13`，耗时 **0.063 ms**。

`residual` 与 `profile_likelihood` 继承**恰好**这一不确定度（减去的是精确有理数，
再付一次减法舍入），并由 `y_norm2_abs_err` 字段显式携带。**这是本轮唯一一处
"有界近似"取代"精确"的取舍**，理由是它不参与任何判决，只参与报告。

### 8.4 仍然不能认证的输入

在 §5.2 的精确相位扫描之后，**复增益与正实增益的内层最优对任意 `B` 都可精确求得**，
所以不存在"数学上无法认证"的输入类别。剩下的只有两种：

1. **调用方主动关闭**（`allow_exact_sweep=False`）以换取速度 → `UNRESOLVED`。
   `B=320` 时单次扫描 1.53 s，低 SNR samplewise 要解数百个窗口，这个取舍是真实的。
2. **超出 §4.3 的实现假设**：若将来 numpy 的 `correlate` 改用超出 pairwise 的、
   数据相关的重结合，(★) 需重推。当前实现对一切已知路径保守。

---

## 11. R1.1 与 R1.2 的差异

| 维度 | R1.1 | R1.2 |
|---|---|---|
| 认证对象 | `J~ = \|b^H c~\|²/E~_x`（float 输入的精确值） | **`J = \|b^H c\|²/E_x`（原始 binary64 的精确值）** |
| `E_x` | `float(pulse_energy(x))`，`gamma_{M+2}` 膨胀区间 | `exact_e_x(x)` 精确有理数，区间由有向舍入得，宽 **1 ulp** |
| 已解窗口的 `c_k` | 直接用 `all_c[k]`（float） | 从原始 `x,y` 用 `Fraction` **重算** |
| 复增益内层最优 | `B≤8` 穷举；`B>8` 仅靠 tightness（且跑在 float 行上） | `B≤8` 穷举 → tightness（精确行）→ **`t=tan φ` 有理扫描，任意 `B`** |
| 正实增益内层最优 | 同上 | **`O(B)` 有理数闭式，任意 `B`** |
| 相关量误差界 | `gamma_{q+3}·ΣT`，累加模型 `gamma_{q−1}`（被数据违反） | `gamma_{q+1}·(1+gamma_{2q−1})·ΣT`，**更紧**（1.29× vs 2.57×） |
| `\|c\|` 的外向界 | `np.abs` + 1 个 `np.spacing`（`hypot` 误差未覆盖） | 平方有向外舍入 + 单次正确舍入 `sqrt`，紧度 **1.000000** |
| subnormal / overflow | 只计数，不拒绝；`inf` 静默进入排序 | **validity 掩码**，无效窗口改精确求解；溢出抛 `CertificationError` |
| 剪枝判据 | `max U_upper < best.j_lower`（float 包络） | `max U_upper < float_down(精确 J*_inc)` |
| incumbent 与 tie-break | float64 vs 精确有理数，**两套判据** | 同一 `_best_exact`，**同源** |
| 最终状态 | `CERTIFIED_UNIQUE`（内层未证也发） | 内层未证 → **`UNRESOLVED`**，绝不降级 |
| `‖y‖²` | 裸 float，无界 | 有界 float，`y_norm2_abs_err` 显式携带 |
| 增益 | `np.vdot(symbols, row)/float(e_x)`（float 行） | `exact_gain()` 精确高斯有理数 + 精确 gauge |
| `math.fsum` 依赖 | 有（内向下包络的基础） | **零**（AST 校验），改为精确有理数 + 有推导的 `gamma` 界 |
| 计时分解 | 6 段，**不含**精确提升与范数 | 9 段 + `other_s`，**按构造求和等于 total** |
| 内层认证率（54 条） | 12 / 54 | **54 / 54** |

**R1.1 保留为历史版本，逐字节未改**（`stage3b_r1_1/` 只被 import）。
唯一被修改的既有文件是 `tests/joint_w_m_optimization/test_stage3b_r1_1.py`，
且修改内容正是任务书 §6.1/§6.2 点名要求整改的两处测试缺陷。

---

## 12. 尚未解决的问题

按严重性排序，**不掩饰**：

1. **R1.2 的认证开销使其在 8 个 cell 中有 7 个慢于全窗口 Exact ML。**
   只有 `production_b16|complex` 仍快（33.5 ms vs 102.2 ms，**3.1×**）；
   `samplewise_b32|positive_real` 慢 **45.2×**，`nonuniform|positive_real` 慢 **27.3×**。
   B1 的价值主张是"用更少的精确求解换取速度"，而精确有理数提升的单价太高，
   在参考本身就便宜（正实增益 `O(B)` 闭式 + 向量化扫描）时完全吃掉收益。
   **这不是可以靠调参消除的**，是精确认证的固有代价。详见端到端报告 §10。
2. **`bound_s` 是第二大耗时项（生产几何 10.6 ms，占 32%）**，而相关量本身只要 1.6 ms。
   `correlation_error_bound_r12` 对每个 block 做 `L` 长度的 numpy 切片累加，
   外加新增的 `underflow` 掩码。它算的是**全部 `L` 个窗口**的界，无法像精确提升那样
   只对已解窗口做。可优化（例如按 `Σ T_i` 的上界一次性估计），但本轮未做。
3. **`B = 320` 的 samplewise 复增益下单次精确扫描 1.53 s。**
   低 SNR 时要解数百个窗口 → 数分钟到数十分钟。`allow_exact_sweep=False` 可绕过，
   代价是 `UNRESOLVED`。**"任意 B 都可精确认证"在理论上成立，在预算上未必。**
4. **`UNRESOLVED` 在真实数据上仍未被触发过。** 因为精确扫描对任意 `B` 都成功，
   54 条记录全是 `CERTIFIED_UNIQUE`。该分支目前只由
   `test_disabling_the_sweep_degrades_to_unresolved_rather_than_fake_certifying`
   （显式关闭扫描）与逻辑夹具覆盖。这与 R1.1 的处境相反但同样是缺口：
   **一个从未被真实数据走到的分支，其正确性只有测试证据，没有经验证据。**
5. **`_tightness_certificate` 在 R1.2 中同样几乎不被执行。**
   54 条记录的 `inner_method` 分布是 `exact_rational_phase_sweep` 21、
   `closed_form_positive_real` 27、`enumerated_4^B` 6——**tightness 0 次**。
   它排在扫描之前，但真实噪声下三角界几乎从不取等。R1.1 FINAL_REPORT §3.1
   已把这列为最大空白，本轮**仍未消除**，只是新增了独立的单元测试（正例/反例/不可行序列）。
6. **`(★) 的适用范围未对 numpy 版本做运行时断言。** 推导假设 `np.correlate`
   顺序累加且无超出 pairwise 的重结合。当前 numpy 满足，但代码不在运行时校验，
   只靠 5 条独立累加路径的测试覆盖。若上游改变实现，测试会失败——这是可检测的，
   但不是自动阻止的。
7. **`n_tied` 的语义在两条路径下不一致。** `closed_form_positive_real` 与
   `enumerated_4^B` 给的是全窗口最优序列的总数，
   `exact_rational_phase_sweep` 给的是**所选 `t` 处**的逐坐标并列度之积。
   两者都不影响 `J*` 与窗口级并列判定（那由精确有理数相等决定），
   但报告时必须说明用的是哪一个，否则数字不可比。
8. **未验证 `x` 的单位模假设。** `E_x = M` 只在 `|x_i| = 1` 时成立，而
   `lfm_reference` 的 float64 `cos/sin` 使其只近似成立（§3.2）。认证不依赖该假设
   （`E_x` 是精确算出来的），但任何"每样本信号功率 = `|g|²`"的物理解释依赖它。
