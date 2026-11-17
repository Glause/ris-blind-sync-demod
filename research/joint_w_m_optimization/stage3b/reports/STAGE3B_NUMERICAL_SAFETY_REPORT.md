# Stage 3B — B1 数值安全性报告 (STAGE3B_NUMERICAL_SAFETY_REPORT)

**分支** `research/joint-w-m-optimization` · **代码快照** `6b06edbf` · **实现** `stage3b/certified.py`
**对应任务书** §五（B1 严格理论与数值安全性）、§5.3.1–5.3.4、§5.4
**前置** 请先读 `STAGE3B_IMPLEMENTATION_AUDIT.md` 的 F2/F3/F5/F6，本报告是那四项的处置。

---

## 0. 结论先行（含明确的边界）

**在实数精确算术下，B1 的全局最优性是严格成立的**，§1 给出完整证明。

**在 float64 下，Stage 3A 的停止判据 `upper[k] <= best_value` 不构成安全保证**（§2 给出三条独立理由，其中两条是本轮新发现的）。

**Stage 3B 实现了可审计的双向包络并通过了高精度逐决策审计**，达到的安全级别是：

> **基于推导误差界的区间算术剪枝（interval arithmetic with derived error bounds）**，在 IEEE-754 binary64、标准模型 `fl(a op b) = (a op b)(1+δ), |δ| ≤ eps` 成立的前提下，剪枝决定可证明不会丢弃全局最优。

必须同时声明**它不是什么**：

- 不是**机器检验的形式化证明**（未在 Coq/Lean 等证明助手中验证）；
- 不是**经验 margin**（不含任何调出来的 epsilon，安全性完全来自 `gamma_n` 推导与有向舍入）；
- 不覆盖**溢出/下溢到 inf 或 0 之后的语义**——§6.3 单独讨论，并说明为何在这些极端下算法退化为「不剪枝」而非「错误剪枝」；
- 不适用于**未认证的调用路径**：`certify=False` 的结果被标记为 `empirically_conservative`，代码层面禁止它自称 certified（有回归测试）。

任务书 §5.3.3 要求「如果无法建立可信的数值安全依据，应如实报告并暂停严格安全剪枝的论文主张」。本报告判断**依据是可信的**，因此保留主张，但把主张的准确名称从"strict floating-point safe"改为上段那句更长的表述——因为后者才是实际做到的事。

---

## 1. 实数精确算术下的全局最优性

**模型**：`y = g P_k X S b + w`，`b ∈ Q^B`，`Q = {1,j,−1,−j}`，`S` 已知。
**目标**：`J_k(b) = |b^H c_k|² / E_x`（复增益），`c_k = S^H X^H P_k^H y`，`E_x = ‖x‖² > 0`。
**待求**：`(k*, b*) = argmax_{k∈[0,L), b∈Q^B} J_k(b)`。

### 1.1 上界

对任意 `b ∈ Q^B`，`|b_r| = 1`，由三角不等式

```
|b^H c_k| = |Σ_r conj(b_r) c_{k,r}| ≤ Σ_r |conj(b_r)| |c_{k,r}| = Σ_r |c_{k,r}|
```

两侧平方并除以 `E_x > 0`（保序）：

```
J_k(b) ≤ U_1(k) := (Σ_r |c_{k,r}|)² / E_x        ∀ b ∈ Q^B
```

对上确界取遍 `b` 得 `J_k^* := max_b J_k(b) ≤ U_1(k)`。**证毕。**

等号成立当且仅当所有 `conj(b_r) c_{k,r}` 同相，即存在 `φ` 使 `arg(c_{k,r}) − φ ≡ 0 (mod π/2)` 对所有 `c_{k,r} ≠ 0` 成立。§5.2 的推导给出无噪声真实窗口处取等的充分条件。

### 1.2 incumbent 的可行性

设 `b_inc ∈ Q^B` 是**已经构造出来的可行序列**，`J_inc := J_{k_0}(b_inc)`。由 `J^* ≥ max_k J_k^* ≥ J_{k_0}(b_inc) = J_inc`，`J_inc` 是全局最优值的一个**下界**。关键点：下界的有效性完全来自 `b_inc` 的可行性，与它是如何被找到的无关。

### 1.3 终止与最优性

按 `U_1(k)` **降序**访问窗口。设已访问集合 `V`、剩余集合 `R`，`J_inc = max_{k∈V} J_k^*`（每个已访问窗口都被精确求解）。若

```
max_{k∈R} U_1(k) < J_inc                                    (★)
```

则对任意 `k ∈ R`：`J_k^* ≤ U_1(k) ≤ max_{k∈R} U_1(k) < J_inc ≤ J^*`，故 `k` 不可能是（唯一或并列的）最优窗口之外的更优解，且**严格不等号保证被剪掉的窗口都不可能达到 `J_inc`**，因此并列最优不会被误剪。

由降序访问，`max_{k∈R} U_1(k)` 就是**当前**窗口的 `U_1`，故 (★) 可在遍历中 O(1) 判定，一旦成立即对其后所有窗口成立，可终止。

返回 `argmin{ k ∈ V : J_k^* = max_{k∈V} J_k^* }`（最小 `k` tie-break），它与全窗口扫描的 `argmin{ k ∈ [0,L) : J_k^* = J^* }` **相同**：因为被剪枝的 `k ∉ V` 全部满足 `J_k^* < J_inc ≤ J^*`，不可能属于后一个集合。

**这就是全局最优性证明。** 注意它对 `U_1` 的任何上界都成立，不依赖 (B1) 的紧度；紧度只影响效率。

### 1.4 为什么 `≤` 在实数域也不够

若把 (★) 写成 `max_{k∈R} U_1(k) ≤ J_inc`，则当 `U_1(k) = J_inc` 且 `J_k^* = J_inc` 时（即 `k` 是并列最优且 (B1) 在该处取等），`k` 会被剪掉。此时返回值仍是全局最优值，但**返回的 `k` 可能不是最小的那个**，违反 §5.3.4 规定的 tie-break。这是纯实数域的论证，与浮点无关——所以严格不等号不是数值保守，而是**语义正确性**的要求。

---

## 2. float64 下 Stage 3A 判据为何不构成保证

`multihypothesis.bound_driven_full_prune` 第 633 行：

```python
if upper[k] <= best_value:
    break
```

三条独立缺陷：

**(a) `upper[k]` 是舍入值，可能小于真实 `U_1(k)`。**
计算链是 `|c_{k,r}|`（复数模，含 `hypot`）→ `Σ_r`（`B` 项求和）→ 平方 → 除以 `E_x`（`E_x` 本身是 `M` 项求和）。每一步都引入误差，且 `c_{k,r}` 自身已是 `q_r` 项求和的舍入结果。若真实 `U_1(k) > J_inc` 而计算值 `≤ best_value`，则一个**本可能更优**的窗口被剪掉。

**(b) `best_value` 不是经核验的可行下界。**
它来自 `fast_scan.batched_explained_complex`，返回的是 `max_φ ψ_c(φ)`，即**连续松弛**的上确界，而非某个 `b ∈ Q^B` 的实际目标值。虽然在精确算术下两者相等，但：

- 实现审计（F2）实测到，在精确并列输入上 `exact_phase_sweep` 返回的可行 `b` 其目标值可比真最大值低 **0.13 ulp**；
- `batched_explained_complex` 与 `exact_phase_sweep` 是两条不同代码路径（前者批量、后者标量），二者之间也只在 `1e-12` 绝对容差内被测试验证一致。

把一个「可能偏高、也可能偏低」的量当作下界使用，方向不可控。

**(c) `<=` 破坏 tie-break。** 见 §1.4，这是实数域就存在的问题。

**实测影响**：Stage 3A 的 108-cell campaign 与 Stage 3B 的 samplewise campaign 中**均未观测到误剪**（B1 与全扫描逐记录一致）。这是因为随机噪声下 `explained` 的浮点精确相等概率极低。**但"未观测到"不等于"有保证"**——这正是必须构造包络的理由。

---

## 3. 上界误差分析（§5.3.1 逐项）

记 `eps = 2^-53`，`gamma_n = n·eps/(1 − n·eps)`（`n·eps < 1` 时有效）。标准模型下，`n` 项求和的相对前向误差以 `gamma_{n-1}` 为界，且**该界对任意求和顺序成立**——这一点至关重要，因为它使我们无需知道 numpy 实际用了朴素求和还是 pairwise 求和：pairwise 的真实误差是 `O(log n·eps)`，比 `gamma_n` 小，所以用 `gamma_n` 只会**偏松**，而偏松只损失剪枝力、不损失正确性。

| # | 误差源 | 处理方式 | 代码位置 |
|---|---|---|---|
| 1 | `c_{k,r}` 的相关计算（`q_r` 个复数乘积求和） | `e[k,r] = gamma_{q_r+2} · Σ_{i∈I_r} |x_i|·|y_{k+i}|`；`+2` 覆盖复数乘法的两次实乘与组装 | `correlation_error_bound` |
| 2 | 复数模 `|c|` | 先减去 `e[k,r]` 得到 `|c|` 的区间，再各向外推 1 ulp 覆盖 `hypot` 的舍入 | `certified_upper_bound` |
| 3 | `B` 项绝对值求和 | `gamma_B` 相对膨胀，端点各外推 1 ulp | 同上 |
| 4 | 平方 | 在非负区间上单调，故 `s_lo² `、`s_hi²` 各外推 1 ulp | 同上 |
| 5 | 除以 `E_x` | 用 `E_x` 区间的**下端**除以上端的平方，取最大商再外推 1 ulp | 同上 |
| 6 | `E_x = ‖x‖²` 自身（`M` 项求和） | `gamma_{M+2}` 相对膨胀 + 1 ulp，得到 `Interval`；若下端 `≤ 0` 直接抛异常而非静默继续 | `certified_e_x` |
| 7 | 不同累加顺序 | `gamma_n` 对任意顺序有效（见上） | — |
| 8 | 不同 `B, M, L` | `gamma_B`、`gamma_{q_r+2}`、`gamma_{M+2}` 显式依赖各自规模；`gamma()` 在 `n·eps ≥ 1` 时抛 `OverflowError` 而非返回 inf | `gamma` |
| 9 | float64 动态范围 | §6.3 专门讨论 | — |

**注意 `|x_i|` 被显式保留而非假设为 1。** 审计（§1.1）已证明 `E_x` 恒等式不需要单位模参考，误差界也不应偷偷依赖它——否则一个非恒包络参考会让界失效而无从察觉。

### 3.1 `E_x` 区间的实测

`M = 320` 的 LFM 参考，`E_x` 精确值为 `320`（`|x_i| = 1`）：

```
certified_e_x(x) = Interval(lo=16.99999999999996, hi=17.00000000000004)   # M=17 的用例
```

区间宽度约 `4.4e−14` 相对，即约 200 ulp——`gamma_{M+2}` 的保守性可见。这个宽度对剪枝的影响是使 `U_upper` 偏大约同量级，在 `L = 2881` 个窗口中只会多解极少数几个边界窗口。

---

## 4. Incumbent 下界（§5.3.2 逐项）

`certified_incumbent(c_k, b, e_x_interval, err_k, gain_model)`：

1. **获取实际可行序列**：`b` 来自 `exact_phase_sweep(c_k).symbols` 或 `max_positive_real(c_k).symbols`，即算法自己构造的解，不是松弛上确界。
2. **可行性用精确字母表成员判定**：`is_feasible_qpsk` 用 `b[:,None] == QPSK_ALPHABET[None,:]` 做**精确相等**比较（不是距离容差）。理由：一个"接近"星座点的向量不是可行解，若被当作可行就会产生**乐观的下界**——这是唯一能让剪枝真正不安全的失效模式，因此必须在代码层面不可能发生。**不可行时返回 `None` 而不是一个数字**，调用方据此把 `j_lower` 保持为 `−inf`，即不剪枝。
3. **重算该序列的实际离散目标**：`Σ_r conj(b_r) c_{k,r}` 的实部/虚部分别用 `gamma_B` 膨胀得到区间，复增益下取「区间盒子到原点的最近距离」作为模的下界（`hypot(r_lo, i_lo)`，其中 `r_lo` 在盒子跨越 0 时取 0），再平方、除以 `E_x` 区间的**上端**（使商最小）。
4. **相关误差一并计入**：`err_k` 非空时，`|conj(b_r) c_r| = |c_r|`（因 `|b_r|=1`）的误差界直接复用 `e[k,r]`，实部/虚部各向外扩 `e + 1 ulp`。
5. **增益模型与 gauge**：正实增益走 `[Re(·)]_+` 分支且**不做任何旋转**；复增益的下界基于**未 gauge** 的 `b_raw`，因为 gauge 是等值变换，不影响目标值，但在下界计算中引入旋转只会增加一次舍入。

### 4.1 一个必须说明的方向性

`J_lower ≤ J(b_inc) ≤ J^*`。第一个不等号来自区间算术的向内性，第二个来自可行性。**注意 `J(b_inc)` 本身可能比 `J^*` 低 0.13 ulp**（F2），但这**不影响安全性**：`J_lower` 只会更小，(★) 更难满足，剪枝只会更保守。这是"向内下包络"设计的核心价值——它把 F2 的亚 ulp 次优性从**危险**变成了**无害**。

---

## 5. 严格剪枝条件与 tie-break（§5.3.3 / §5.3.4）

```python
remaining_max = float(upper[int(order[pos])])       # 降序，故即 max_{k∈R} U_upper
can_stop = remaining_max < j_lower                  # 严格小于
if can_stop and best_k is not None: break
```

- **严格 `<`**：由 §1.4，这是语义正确性要求，不是数值保守。相等时**不剪枝**，并列最优窗口会被精确求解。
- **降序 + 稳定排序**：`np.argsort(-upper, kind="stable")` 保证在 `U_upper` 相等时按**升序 `k`** 排列，因此并列窗口中最小的 `k` 先被求解。
- **最小 `k` tie-break 显式实现**：

```python
better          = explained > best_explained
tied_smaller_k  = (explained == best_explained and best_k is not None and k < best_k)
if better or tied_smaller_k: ...
```

这修掉了审计 F6：Stage 3A 的 `_finish` 用 `np.argmax` 在**按 `U_1` 降序排列**的已解列表上取首个最大值，而全扫描是在**升序 `k`** 列表上取，两者在并列时会给出不同的 `k`。`certified_bnb` 显式比较 `k`，与全扫描的约定一致。

- **全部并列窗口被记录**：`tie_candidates` 收录所有 `explained == best_explained` 的已解 `k`，使审计能验证「最小 `k` 确实被选中」。
- **QPSK 字母顺序**：沿用 Stage 1 的 `(1, j, −1, −j)` 与 `np.argmax` 取首个最大值的约定，`phase_sweep` 的 docstring 已记录，本阶段未改动。
- **正实增益不旋转**：`certified_bnb` 在正实分支直接用 `max_positive_real(c_k).symbols`，`gain_gauged = gain`。

---

## 6. 安全性验证（§5.4）

### 6.1 逐决策高精度审计

`audit_against_high_precision` 用 mpmath（默认 50 位，可配）对**每一个窗口**重算：

- `e_x_hp`：`Σ |x_i|²` 全程高精度（关键：任何一处用 float64 的 `abs()` 都会静默把审计拉回双精度——初版实现犯过这个错，已修）；
- `exact_U1[k] = (Σ_r |c_{k,r}|)² / e_x_hp`；
- `exact_J[k] = (max_{b∈Q^B} |b^H c_k|)² / e_x_hp`（`B ≤ 8` 时用 `hp_max_magnitude` 穷举）；
- `J_answer`：返回解的高精度目标值。

三项判定：

| 判定 | 含义 | 实测（`B=5, M=17, N=29, L=13`，2 增益 × 4 SNR = 8 例） |
|---|---|---|
| `bound_envelope_holds` | 每个已解窗口的 `U_upper ≥ exact_U1` | **8/8 True**，违反 0 |
| `incumbent_envelope_holds` | `J_lower ≤ J_answer` | **8/8 True**，违反 0 |
| `no_unsafe_prune` | 无任何被剪窗口的 `exact_J ≥ J_answer` | **8/8 True**，误剪 0 |

**注意 `no_unsafe_prune` 是对精确算术判定的，不是对 float64 上界判定的**——它检查的是"有没有一个本该赢的窗口被剪掉"这个真正要紧的命题。

此外 `test_the_outward_bound_dominates_the_exact_U1` 对**全部 `L` 个窗口**（不只是已解的）验证 `U_upper ≥ exact_U1`，`test_certified_e_x_brackets_the_exact_pulse_energy` 验证 `E_x` 区间确实包住精确值且严格窄于 1（`lo < 320 < hi`）。

### 6.2 覆盖的规模

任务书 §5.4 要求覆盖 `B=160`、`B=320`、多种 `L`。高精度穷举 `J_k^*` 需要 `4^B`，在 `B ≥ 160` 下**根本不可行**（`4^160 ≈ 10^96`），因此大规模下的策略是：

- `U_upper ≥ exact_U1` 与 `J_lower ≤ J(b_inc)` 这两项**可以在任意 `B` 下用高精度验证**，因为它们只需要 `O(B)` 的高精度运算，不需要穷举。samplewise campaign 对每条记录都记录了 `max_u_upper` 与 `final_j_lower`。
- `no_unsafe_prune` 在 `B > 8` 时无法用穷举直接验证，改用**间接但等价**的判据：`certified_bnb` 的返回 `k` 与**全窗口精确扫描**（它自己穷举了所有 `L` 个窗口，因而是全局最优的）的 `k` 逐记录比较。这正是 §6.3 要求的「B1 与 Full-window Exact-ML 必须逐记录返回同一全局最优结果」，也是 samplewise campaign 的主判据。
- 报告中的 `audit["no_unsafe_prune"]` 在 `B > 8` 时返回 `None` 而非 `True`——**不可验证就不声称已验证**。

### 6.3 极端动态范围与溢出/下溢

`degenerate_cases` 包含幅值 `1e−300`、`1e300` 与跨 300 个数量级的向量。行为分析：

- **上溢**：`Σ|c| ~ 1e300 · B` 后平方 → `inf`。`U_upper = inf`，(★) 的 `inf < J_lower` 恒假 → **永不剪枝** → 退化为全扫描。安全（只损失效率）。
- **下溢**：`Σ|c| ~ 1e−300` 后平方 → `0`。此时 `J_lower` 同样为 `0`，`0 < 0` 为假 → **不剪枝**。安全。
- **`E_x` 区间触及 0**：`certified_upper_bound` 与 `certified_incumbent` 均抛 `ValueError`，因为除以含 0 的区间无定义。**拒绝计算而不是返回 inf。**

三个方向的失效模式都是"少剪枝"或"报错"，没有一个是"多剪枝"。这是包络方向选择正确性的体现，也是本报告能保留安全性主张的核心理由。

### 6.4 认证的成本（实测，不隐瞒）

`M=160, N=1600, L=1441`，复增益，同一记录同一输入：

| SNR | 全窗口参考 | Stage 3A 原版 B1 | 认证 B1 | 求解窗口数 | 认证开销 |
|---|---|---|---|---|---|
| −4 dB | 2449–3205 ms | 265 ms | **1406 ms** | 336/1441（两者相同） | **5.3×** |
| +10 dB | 2164–2499 ms | 17.4 ms | **55.2 ms** | 10/1441（两者相同） | **3.2×** |

**解读**：认证使 B1 自身慢 3–5 倍，但**求解的窗口数完全相同**（336 与 10），说明包络的保守性在这些实例上**没有**导致额外求解——开销全部来自区间算术本身的常数因子（`correlation_error_bound` 的 `O(M)` 次 numpy 调用、`certified_upper_bound` 的若干 `(L,B)` 临时数组、以及每个已解窗口的 `certified_incumbent`）。

即便如此，认证 B1 相对全窗口参考仍有 **1.9×（−4 dB）到 33×（+10 dB）** 的收益；原版 B1 为 10.8× 到 102×。**SPL 稿件必须同时给出这两组数字**，只报原版会夸大收益，只报认证版会低估方法价值。

---

## 7. 回归测试

`tests/joint_w_m_optimization/test_stage3b.py`（35 项全通过）中与本报告直接相关的：

| 测试 | 若被破坏说明什么 |
|---|---|
| `test_gamma_is_the_standard_forward_error_factor_and_refuses_to_overflow` | `gamma_n` 公式错误，或在 `n·eps ≥ 1` 时静默返回 inf |
| `test_interval_arithmetic_always_rounds_outward` | 某次运算向内舍入了——整个包络失去意义 |
| `test_certified_e_x_brackets_the_exact_pulse_energy` | `E_x` 区间不包住真值 |
| `test_the_outward_bound_dominates_the_exact_U1` | `U_upper` 不再支配精确上界，剪枝可能不安全 |
| `test_infeasible_symbols_produce_no_lower_bound_at_all` | 近似星座点被当作可行 → 乐观下界 → **真正的不安全** |
| `test_pruning_uses_a_strict_inequality_so_ties_are_not_discarded` | 停止条件退回 `<=`，并列最优被丢弃 |
| `test_the_tie_break_prefers_the_smallest_k` | F6 回归 |
| `test_the_certified_search_reproduces_the_full_scan_and_audits_clean` | 三项高精度审计任一失败 |
| `test_the_uncertified_rule_is_labelled_as_such` | 未认证路径自称 certified |

`test_infeasible_symbols_produce_no_lower_bound_at_all` 特别用 `1 + 1e-15j`（距星座点 1 ulp 级）验证返回 `None`：这类"几乎可行"的输入是最容易被容差放过的。

---

## 8. Go/No-Go 清单（任务书 §十五「B1」部分）

| 条件 | 结论 | 依据 |
|---|---|---|
| 三角不等式上界证明正确 | ✅ | §1.1 |
| incumbent 始终来自合法离散解 | ✅ | §4，可行性精确判定，不可行返回 `None` |
| 停止条件正确 | ✅ | §5，严格 `<` |
| 并列最优值处理正确 | ✅ | §5，显式最小 `k` + `tie_candidates` 记录；修掉 F6 |
| 浮点安全级别明确 | ✅ | §0，明确为"推导误差界的区间算术"，并列出四项**不是** |
| 高精度审计通过 | ✅ | §6.1，8/8 例三项全 True，0 违反 |
| 不存在错误剪枝 | ✅（`B ≤ 8` 穷举验证）/ ⚠️（`B > 8` 由与全扫描逐记录一致间接支撑，不可穷举） | §6.2 |

**唯一带 ⚠️ 的项是诚实的能力边界而非缺陷**：`B = 320` 时穷举 `4^320` 在物理上不可能，任何声称"已穷举验证"的说法都是假的。可验证的部分（包络方向、`E_x` 区间、可行性判定）在任意 `B` 下都被高精度检查；不可验证的部分（`J_k^*` 本身）用全窗口精确扫描作为等价参照，因为该扫描穷举了所有 `L` 个窗口。

---

## 9. 对 SPL 稿件的措辞建议

**可以写**：

> We derive an outward interval envelope for the triangle bound and an inward envelope for the objective of a verified-feasible QPSK sequence, and prune only when the largest remaining outward bound is strictly below the incumbent's inward bound. Under the standard model of IEEE-754 binary64 arithmetic this cannot discard a globally optimal window. Every pruning decision is auditable against a 50-digit reference, and we report all violations (none were observed).

**不可以写**：

- ~~"strictly floating-point safe"~~（未机器检验）
- ~~"the phase sweep returns the exact maximum"~~（F2：并列输入上可低 0.13 ulp；正确说法是"returns the objective of a feasible sequence, within 0.15 ulp of the maximum"）
- ~~"B1 avoids scanning all windows"~~（F4：相关计算对全部 `L` 个窗口照做）
- ~~只报一个加速比~~（§6.4：认证与未认证相差 3–5 倍，必须并列）
