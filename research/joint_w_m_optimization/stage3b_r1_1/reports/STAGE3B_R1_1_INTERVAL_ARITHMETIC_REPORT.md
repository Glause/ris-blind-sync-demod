# Stage 3B-R1.1 — 区间算术报告 (STAGE3B_R1_1_INTERVAL_ARITHMETIC_REPORT)

**分支** `research/joint-w-m-optimization` · **起始 HEAD** `78c1755a`
**对应路线图** §3(问题 A:有符号求和的向内误差界不充分)、§7(边界数值处理)
**代码** `stage3b_r1_1/interval_sum.py` · **测试** `test_stage3b_r1_1.py`(53 项)

---

## 1. 缺陷

`stage3b/certified.py::certified_incumbent` 中:

```python
g = gamma(B)
s_lo = float(re_lo.sum()); s_hi = float(re_hi.sum())
s_lo -= g * abs(s_lo);     s_hi += g * abs(s_hi)     # ← 与"和的幅值"成正比
```

标准浮点求和前向误差界是

```
|fl(Σ r_i) − Σ r_i| ≤ gamma_{n−1} · Σ |r_i|
```

即与**各项绝对值之和**成正比,而非与**结果的绝对值**成正比。二者在抵消时可以相差任意倍数。

### 1.1 顺序累加下的确证反例

`r = (1e16, 1.0, −1e16)`,精确和为 `1.0`:

```
顺序累加:  1e16 + 1.0 = 1e16 (1 低于 ulp(1e16)=2 而被丢弃)  →  1e16 − 1e16 = 0.0
旧界:      [0 − gamma_2·|0|, 0 + gamma_2·|0|] = [0.0, 0.0]     ← 零宽度
真值 1.0 ∈ [0.0, 0.0]?  否
```

测试 `test_the_old_result_scaled_bound_is_unsound_under_sequential_cancellation` 断言的正是**这个界失效**,而不是断言 numpy 有 bug。

### 1.2 为什么此前没被发现

`np.sum` / `ndarray.sum` 使用 **pairwise summation**,对 `[1e16, −1e16, 1.0]` 恰好返回 `1.0`(实测)。所以现有代码路径上旧界**碰巧**没被违反。但这不构成任何保证:

- 任何纯 Python `for` 循环累加(如 `correlation_error_bound` 内部的 `acc += ...`)是顺序的;
- 未来若改用不同的归约实现,行为会变;
- **一个推导不成立的式子不是上界**,与是否找到反例无关。

这一区分与 R1 对相关量误差界的结论完全一致,并在报告中如实标注为"推导无效,未观测到违反"。

---

## 2. 修复

提供两条路径,按冷热分离使用。

### 2.1 冷路径:`math.fsum`(精确到正确舍入)

`math.fsum` 是**正确舍入**的:它先算出输入的精确和,再舍入一次。故

```
|fsum(v) − Σ v| ≤ 0.5 ulp(fsum(v))
```

**与抵消无关、与项数无关**。向外推 1 ulp 即得严格包络,且比任何 `gamma_n` 形式都紧。实现为 `signed_sum_interval_fsum(lo_terms, hi_terms)`,用于每个**已求解窗口**的 incumbent 下界(只跑少数几次,成本无关)。

### 2.2 热路径:向量化 gamma 形式(用绝对值项)

`_upper_envelope` 要对全部 `L` 个窗口计算,必须向量化:

```
s_hi = hi.sum(axis=1) * (1 + gamma_{B−1})     再 nextafter 向上
```

关键是缩放因子用 `Σ|term|`(此处各项为模,非负,故 `Σ|term| = Σ term`)。numpy 的 pairwise 求和误差低于 `gamma_{B−1}`,因此该膨胀**过覆盖**,方向安全。

### 2.3 实测:紧度对比

| 用例 | fsum 区间宽度 | gamma 区间宽度 |
|---|---|---|
| `(1e16, −1e16, 1)` | 2.2e−16 | **8.88e+00** |
| 近零和、大项 | 8.9e−22 | **1.78e+00** |
| 极大动态范围 | 2e+134 | **1.33e+285** |
| 999 项混合 | 2e−30 | **1.11e−10** |
| 全正 4 项 | 3.6e−15 | 1.07e−14 |

fsum 形式在抵消场景下**紧 16 个数量级**。两者对全部 9 个用例都满足 `S_lo ≤ S_exact ≤ S_hi`(mpmath 60 位参照),且测试额外断言 **fsum 区间恒被 gamma 区间包含**(`b.lo ≤ a.lo and a.hi ≤ b.hi`)。

### 2.4 热路径的性能教训(自我修正)

第一版 `_upper_envelope` 对每个窗口调用 `signed_sum_interval_fsum`,即 `L` 次 Python 级调用。实测后果:

| | 修复前 | 修复后 | Stage 3B 向量化版 |
|---|---|---|---|
| production B=16 复增益认证耗时 | **47.31 ms** | **6.85 ms** | 2.6 ms |
| 相对全窗口参考(76.9 ms)的加速 | **1.7×** | **11.2×** | ~30× |

即:**一个同样严格但写成 Python 循环的界,会让"认证版"比它要加速的参考算法只快 1.7 倍**。严格性不需要 Python 循环,需要的是正确的误差项。这条已写进 `_upper_envelope` 的 docstring,避免后人再犯。

---

## 3. `RealInterval` 与 §7 边界处理

所有运算端点均经 `math.nextafter` 向外推。以下情形**抛 `IntervalError` 而非静默继续**:

| 情形 | 行为 |
|---|---|
| 端点为 NaN | 抛出("NaN cannot be rounded outward") |
| 区间反向(`lo > hi`) | 抛出 |
| 加法溢出到 ±inf | 抛出 |
| 乘法溢出到 ±inf | 抛出(实测 `1e300 × 1e300`) |
| 除数区间含 0 | 抛出,消息明确指向 `E_x` 必须被认证为严格正 |
| 空求和 | 抛出 |
| 端点数组形状不一致 | 抛出 |
| 某项区间反向 | 抛出并报告项数 |
| 输入含 inf/NaN | `validate_finite` 抛出,消息说明"误差模型不适用" |

设计原则:**非有限值绝不能流入剪枝比较**。若放任 `inf` 进入,`max_remaining < J_lower` 会恒为 `False` 从而永不剪枝(退化为全扫描,尚可),但 `nan` 会让比较结果不可预测——那才是真正危险的。因此一律在入口处失败。

`certified_bnb_r1_1` 顶层的 `_validate` 另拒绝:NaN/Inf 输入、`N < M`、空数组、`len(x) ≠ M`、`E_x ≤ 0` 或非有限、**非 binary64 dtype**(见 §4)。

---

## 4. dtype 限制:一个被测试抓出的健全性漏洞

初版 `_validate` 把 `np.complex64` 列入可接受 dtype。测试 `test_unsupported_dtype_is_rejected_rather_than_silently_cast` 失败,暴露出这是**真实的健全性漏洞**:整套误差模型(`eps = 2^−53`、`gamma_n`、1 ulp 外推)是为 IEEE-754 **binary64** 推导的。对 binary32(24 位尾数)数据套用 binary64 的界,该界**在数学上就是错的**——它会低估误差约 `2^29` 倍。

修复:只接受 `complex128` 与 `float64`(后者提升到 `complex128` 是精确的),其余一律 `CertificationError`,消息中说明理由。

这一条是本轮"测试驱动出真实缺陷"的第二个例子(第一个是 R1 的 `insertion_matrix`)。

---

## 5. 验收核对(§3.1 / §3.2)

| 要求 | 结论 |
|---|---|
| 重新设计复增益实部求和 | ✅ `_incumbent_lower` 实部走 fsum 区间 |
| 重新设计复增益虚部求和 | ✅ 同上,虚部独立区间 |
| 重新设计正实增益求和 | ✅ `[Re]_+` 分支,零点处向内钳制 |
| incumbent 向内包络 | ✅ 取区间下端再 `nextafter` 向下 |
| 其他有符号区间累加 | ✅ `_upper_envelope`(向量化 gamma + 绝对值项) |
| 逐项 Interval 算术、端点向外舍入 | ✅ `RealInterval` 全部运算 |
| gamma 形式从实际计算路径严格推导 | ✅ §2.2;`gamma_a+gamma_b+gamma_a gamma_b = gamma_{a+b}` 有独立测试 |
| 不用经验 epsilon | ✅ 无自由参数;全部来自 `eps = 2^−53` 与项数 |
| 大正负抵消测试 | ✅ `(1e16,−1e16,1)` 及其重排 |
| 求和结果接近零 | ✅ `near_zero_huge_terms` |
| 不同累加顺序 | ✅ 同一组项的两种排列 + fsum/gamma 两种实现 |
| 正负混合 | ✅ `mixed_no_cancellation`、`alternating` |
| 极小量 | ✅ `subnormal_scale`(含 `5e−324`) |
| 极大动态范围 | ✅ `1e300 / −1e300 / 1e150 / 1` |
| 实部与虚部分别测试 | ✅ `_incumbent_lower` 对两者建独立区间;测试覆盖复增益(两者)与正实增益(仅实部) |
| mpmath 参照验证 `S_L ≤ S_exact ≤ S_U` | ✅ 60 位,9 用例 × 2 实现 |
| **验证方向而非接近程度** | ✅ 全部断言为 `mpf(lo) <= exact <= mpf(hi)`,不用 `approx` |
