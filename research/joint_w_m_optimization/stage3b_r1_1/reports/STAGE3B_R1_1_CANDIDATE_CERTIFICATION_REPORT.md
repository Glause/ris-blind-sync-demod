# Stage 3B-R1.1 — 候选认证报告 (STAGE3B_R1_1_CANDIDATE_CERTIFICATION_REPORT)

**对应路线图** §4(问题 B:修复高精度候选比较)、§5(问题 C:端到端 Certified B1)
**代码** `stage3b_r1_1/exact_rational.py`、`stage3b_r1_1/certified_bnb.py`

---

## 1. 问题 B:float64 转换破坏了高精度比较

R1 的 `refine_candidates` 做了这件事:

```python
c.hp_value = float((val * val) / e_x)      # mpmath -> float
...
order = sorted(range(len(cands)), key=lambda i: (-cands[i].hp_value, cands[i].k))
```

两个推理都不成立:

1. **不同的 50 位值可能舍入到同一个 float64**,于是被判为"并列";
2. **两个 float64 相等也不能证明数学并列**——它们只是舍入到同一个二进制数。

因此 `CERTIFIED_UNIQUE` 与 `CERTIFIED_TIED_MIN_K` 两个结论在 R1 中都缺乏依据。

---

## 2. 解决路径:精确有理数,而非更高精度

§4.3 提示了正确方向。关键观察是**这里不需要"更高精度",需要的是"精确"**:

- binary64 本身**就是**二进有理数 `m·2^e`,`Fraction(float)` 逐位精确复现(测试断言 `fr(0.1) == Fraction(3602879701896397, 2**55)` 且 `fr(0.1) != Fraction(1,10)`);
- `x`、`y` 是 binary64,故精确块相关 `c_{k,r} = Σ conj(x_i)y_{k+i}` 是 **Gaussian rational**(实虚部均为二进有理数);
- QPSK 字母表 `{1, j, −1, −j}` 是 Gaussian 整数,精确可表示;
- 于是 `b^H c` 的实虚部是二进有理数,`|b^H c|²` 是非负二进有理数,`E_x = Σ|x_i|²` 是正二进有理数,从而

```
J_k(b) = |b^H c_k|² / E_x      是精确有理数
```

**推论**:`J_{k1}(b1) == J_{k2}(b2)` 的 `Fraction` 比较是**数学相等的证明**,不是"50 位下一致"。反之不等也是严格不等的证明。精度阶梯、容差、"排序稳定性"全部不再需要。

`exact_rational.py` 提供:

| 函数 | 作用 |
|---|---|
| `fr(v)` | binary64 → 精确 `Fraction`;NaN/inf 抛异常 |
| `qpsk_index_of_exact(z)` | Gaussian 整数**精确**相等判定字母表成员;`1+1e-15j` → `None` |
| `exact_e_x(x)` | `E_x` 的精确有理数(注:对 LFM 参考它**不等于** `M`,因为 `cos²+sin²` 的 float64 值不精确为 1——实测 `E_x` 是一个巨大分子分母的有理数,float 值才是 7.0) |
| `exact_correlations(y,x,seg,ks)` | 从**原始 binary64** `x,y` 直接算精确 Gaussian rational 相关量,不经过任何 float64 中间量 |
| `exact_objective(b,c,e_x,gm)` | `J_k(b)` 的精确有理数;`b` 非精确 QPSK 则抛异常 |
| `exact_window_optimum_from_c` | `B ≤ 8` 时穷举 `4^B` 得**精确** `J_k^*` 与全部并列序列;`B > 8` **抛 MemoryError** 而非给出部分结果 |

### 2.1 验证:相位扫描返回的序列确实是精确最优

用精确相关量 + `4^B` 精确穷举,对全部窗口逐一核对(两种增益模型):

```
complex        windows=5  sweep 的 b 非精确最优的次数: 0   max J* 亏损: 0.000e+00
positive_real  windows=5  sweep 的 b 非精确最优的次数: 0   max J* 亏损: 0.000e+00
```

**这是一个重要的澄清**:Stage 3B 报告说扫描值可能偏离真值 ≤1 ulp,R1 修正为可**高** 1 ulp。但两者说的都是**它报告的 float64 数值**,不是**它找到的序列**。序列本身是精确最优的;不精确的只是把该序列的目标值用 float64 报出来这一步。因此正确做法是:保留序列,用精确有理数重算其目标值——这正是 `exact_objective` 做的事。

---

## 3. §4.3 的警告已被显式落实

> 不能只对近似最优的 b 计算一个精确有理数,就直接认定整个窗口的最优值。

`certify_candidate` 因此返回**两个分开的字段**:

- `j_exact` —— 该 `b` 的精确目标值。恒为 `J_k^*` 的**有效下界**,且因 `b` 经精确字母表校验而**可达**;
- `j_exact_is_optimum` —— 仅当以下之一成立时为 `True`,并附 `optimum_evidence` 字符串:
  - `"enumerated_4^B"`:`B ≤ 8`,穷举确认 `b` 达到窗口最优(并给出 `n_tied_at_window`);
  - `"tightness_certificate"`:见 §3.1 的精确取等判据;
  - 否则为 `False`,`evidence = "upper_bound_only"`,此时 `j_exact` **只是下界**,不得当作 `J_k^*`。

### 3.1 精确取等判据(无开方、无容差)

三角不等式 `U_1 = (Σ_r|c_r|)²/E_x` 与 `J_k(b) = |b^H c_k|²/E_x` 取等,当且仅当所有非零 `conj(b_r)c_{k,r}` **同向**。对 `p = conj(b_r)c_r`、`q = conj(b_s)c_s`:

```
同向  ⟺  Im(p·conj(q)) = 0  且  Re(p·conj(q)) > 0
```

两项都是 Gaussian rational 上的**精确有理数等式/不等式**,交叉相乘即可,不涉及 `|·|` 的开方。`_tightness_certificate` 据此实现。取等一旦成立,`J_k^* = J_k(b)` 就是**被证明的**,候选区间坍缩为一点。

这补上了 `B > 8`(无法穷举)时的关键一环:生产配置 `B=16` 的实测中,认证在 `refine=0` 的情况下仍给出 `CERTIFIED_UNIQUE`——因为只解出 1 个窗口,其余全部被严格剪枝,不存在需要比较的对手。

---

## 4. 问题 C:端到端 `certified_bnb_r1_1`

新入口,**未覆盖任何旧函数**(`stage3b/certified.py`、`multihypothesis.py` 逐字节未动)。§5.2 的十步全部接通:

| # | 步骤 | 实现 | 计时键 |
|---|---|---|---|
| 1 | 全窗口相关 | `fast_block_correlations`(全部 `L`) | `correlation_s` |
| 2 | R1 新相关误差界 | `hp_correlation.correlation_error_bound_v2` | `bound_s` |
| 3 | 上界外包络 | `_upper_envelope`(向量化,`Σ\|term\|` 缩放) | `bound_s` |
| 4 | 合法 QPSK Phase Sweep | `exact_phase_sweep` / `max_positive_real` + **精确**字母表校验 | `exact_solve_s` |
| 5 | incumbent 向内包络 | `_incumbent_lower`(fsum 区间) | `exact_solve_s` |
| 6 | 安全剪枝 | `max_remaining U_upper < J_lower`,**严格** | — |
| 7 | 已解候选区间管理 | `SolvedCandidate` 列表,携带 `j_lower/j_upper/j_exact/evidence` | — |
| 8 | 高精度/精确精化 | `exact_window_optimum_from_c` 或 `_tightness_certificate` | `refine_s` |
| 9 | 最终最优性认证 | `_certify`,三态输出 | `certify_s` |
| 10 | tie-breaking | 最小 `k`,基于**精确有理数**相等 | — |

### 4.1 §5.3 的关键要求:剪枝者与返回者必须是同一个

Stage 3B 用两个变量(`best_explained` 按 float64 值更新、`j_lower` 按包络更新),二者可能指向不同窗口。R1.1 只有**一个** `best: SolvedCandidate`:

```python
if best is None or cand.j_lower > best.j_lower or (
        cand.j_lower == best.j_lower and cand.k < best.k):
    best = cand
...
j_lower = best.j_lower        # 剪枝用的就是它
return ... k=int(best.k)      # 返回的也是它
```

结构上不可能出现"用 B 的下界剪枝、却返回 A"。测试 `test_the_incumbent_that_prunes_is_the_candidate_that_is_returned` 从返回的记录反向验证:每个 `stop` 决策记录的 `j_lower_at_decision` 必须与胜者的 `j_lower` **逐位相等**(`rel=0, abs=0`)。

### 4.2 §5.5 的认证报告

`CertifiedResult` 不止返回 `k` 和一个字符串,而是包含:`n_windows_scored / exact_solved / pruned`、`exact_solve_fraction`、`pruning_ratio`、**每个 `PruneDecision`**(位置、k、动作、当时的 `u_upper`、当时的 `j_lower`、margin)、**每个 `SolvedCandidate`**(`j_lower/j_upper/j_exact/j_exact_is_optimum/optimum_evidence/n_tied_at_window/u_upper`)、`tied_ks`、`max_u_upper`、`terminal_margin`、`n_refinements`、`refinement_kinds`、六段时间分解、`status`、`status_reason`、`safety_level`。

`status_reason` 是人类可读的证据陈述,例如:

> `3 windows have exactly equal rational optima; the smallest k is returned per the documented tie-break`

> `winner's certified lower bound exceeds every rival's certified upper bound; margin=...`

### 4.3 §5.4 状态语义

| 状态 | 含义 | `safety_level` |
|---|---|---|
| `CERTIFIED_UNIQUE` | 胜者的下界严格超过所有对手的**已证上界** | `certified_exact` |
| `CERTIFIED_TIED_MIN_K` | **精确有理数相等**证明数学并列,按最小 k 返回,`tied_ks` 全列 | `certified_exact` |
| `UNRESOLVED` | 区间重叠且无精确分离证据 | **`not_certified`** |
| (`CertificationError`) | §7 的非法/退化输入 | 抛异常,不返回结果 |

`UNRESOLVED` **不会**降级为"用 float64 挑一个然后标 certified"——`safety_level` 由状态直接决定,代码里没有第二条路径。

---

## 5. §4.4 验收标准核对

| 标准 | 结论 |
|---|---|
| 高精度比较不丢失精度 | ✅ 用 `Fraction` **精确**比较,不存在精度损失的概念 |
| 区间重叠时不用 float64 中心值裁决 | ✅ 重叠 → 精确有理数/穷举精化;精化不可用 → `UNRESOLVED`。测试 `test_overlapping_intervals_are_never_decided_by_float64_centres` 断言禁用精化时必须返回 `UNRESOLVED` |
| 唯一最优必须有分离证据 | ✅ `status_reason` 中给出 margin 或"所有对手上界均更低"的陈述 |
| 数学并列必须有精确证据 | ✅ 仅当 `Fraction` 相等才返回 `CERTIFIED_TIED_MIN_K`;不再由"50/80/120 位排序稳定"推断 |
| 无法区分必须返回 UNRESOLVED | ✅ 混合区间且无精确证据时 |

---

## 6. 仍存在的限制

1. **`B > 8` 且上界不紧时无法给出精确 `J_k^*`。** 此时只能用 `U_upper`,若与对手重叠则 `UNRESOLVED`。生产配置 `B=16` 实测未触发(只解 1 个窗口),但**低 SNR 下解出数百窗口时可能触发**,这是 R3 需要测量的。
2. **精确穷举是 `O(4^B)` 有理数运算,极慢。** `B=6` 时认证版比参考慢 100–1000 倍(实测 63–287 ms vs 0.23–0.79 ms)。因此**穷举只应用于小规模正确性验证,不能用于生产规模的计时比较**。基准数据已按此分开呈现(见端到端报告 §3)。
3. **精确相关量 `exact_correlations` 是 `O(|ks|·M)` 的有理数运算**,同样只用于 oracle,不进入求解路径。
4. `E_x` 的精确有理数值不等于 `M`(LFM 的 float64 cos/sin 不精确单位模)。所有精确计算都用**精确的 `E_x`**,不用 `M`,否则一致但错误。
