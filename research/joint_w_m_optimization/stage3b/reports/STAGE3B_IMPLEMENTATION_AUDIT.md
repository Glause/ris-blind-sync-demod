# Stage 3B — 实现与代数审计报告 (STAGE3B_IMPLEMENTATION_AUDIT)

**分支** `research/joint-w-m-optimization` · **代码快照** `6b06edbf` · **审计对象** Stage 1–3A 已冻结的实现
**对应任务书** §三（模型与数学审计）、§四（Phase Sweep 证明）、§五（B1 与 Stage 3A 一致性核查）
**本报告不修改任何冻结文件。** §1.2 列出的 Stage 1–3A 报告、结果、图表与测试全部只读；下文所有"文档与代码不一致"均在此记录而不回改。

---

## 0. 审计方法

每一条数学主张都被转成**可执行的测量**，而不是复述文档。`stage3b/audit_algebra.py` 的每个 `verify_*` 返回 `(被测两值, 偏差, 判定)`，`stage3b/exhaustive_oracle.py` 提供**独立于被测代码**的暴力参照与 mpmath 高精度仲裁。测试见 `tests/joint_w_m_optimization/test_stage3b.py`（35 项，全部通过）。

审计覆盖的分段结构：等长（`[20]×16`）、非等长（`[23]×13+[21]`）、极小（`B=5, M=17` 的 `[3,4,2,5,3]`）、以及 samplewise（`S=I_M`）。

---

## 1. 模型代数：全部通过

| 检查 | 样本数 | 最大偏差 | 判定 |
|---|---|---|---|
| `structure_of_S`（二值、行和为 1、列支撑连续、两两不交、完整覆盖、`S^H S = diag(q)`） | 4 | **0.0**（精确） | ✅ |
| `energy_identity`（`b^H S^H X^H X S b = E_x`） | 8 | **3.97e−16** | ✅ |
| `correlation_definitions`（四条独立路径求 `c_k`） | 16 | **3.58e−16** | ✅ |
| `profile_residual`（`min_g‖y−gA_k b‖² = ‖y‖² − J_k(b)` 及窗内/窗外精确分解） | 48 | **3.24e−16** | ✅ |
| `gain_models_are_distinct`（两种增益闭式解 vs 稠密最小二乘） | 16 | **5.79e−16** | ✅ |
| `complex_gauge`（`g_gauge·b_gauge = g·b`；正实增益不旋转） | 16 | **0.0**（精确） | ✅ |
| `simulator_consistency`（与冻结生产仿真器逐点一致） | 2 | **0.0**（精确） | ✅ |

### 1.1 `E_x` 恒等式成立的条件比文档所述更宽

`model.pulse_energy` 的 docstring 写作「`|x_i| = 1`，故 `E_x = M`」，`segmentation.py` 的证明也以单位模为前提。实测表明**该前提不必要**：只要

1. `S` 的列支撑两两不交且完整覆盖 `{0,…,M−1}`，且
2. `|b_r| = 1`（不要求 `b_r ∈ Q`，任意单位模复数均可），

就有 `b^H S^H X^H X S b = Σ_r d_r |b_r|² = Σ_r d_r = ‖x‖² = E_x`，其中 `d_r = Σ_{i∈I_r}|x_i|²`。用**非单位模**参考（幅值 `U[0.25, 4]`、相位随机）实测，相对偏差 3.97e−16，与单位模情形同级。

这一点值得写进 SPL：它意味着 profile 分母恒定**不依赖 LFM 的恒包络性质**，因此该推导对任意已知参考波形成立，而非仅对 LFM。文档陈述的是一个充分条件被当成了必要条件。

### 1.2 共轭方向是**可观测**的，审计确实测到了

`c_k = S^H X^H P_k^H y` 的四条路径（稠密 `A_k^H y`、逐窗掩码乘、`model.block_correlations`、`fast_scan.fast_block_correlations`）一致到 3.58e−16。

关键在于：把 `x` 的共轭去掉后得到的错误统计量与正确值的分离度实测为 **1.19–1.92**（相对量级），远大于 0。这说明该审计**有能力**发现共轭方向错误，而不是因为两种写法巧合相同而"通过"。一个无法失败的检查不构成证据。

### 1.3 完整记录不可用窗口内残差替代——定量证据

窗口外能量 `‖(I − P_k P_k^H) y‖²` 随 `k` 的**极差占 `‖y‖²` 的 56.16%**。这不是一个可以忽略的常数偏移：若按窗口内残差排序，等价于在不同 `k` 之间比较相差半个总量的偏置项。`profile_likelihood.py` 的 `window_only_residual` 与 `out_of_window_energy` 正是为让这一点可测而存在，审计确认了它们的行为。

### 1.4 与冻结生产仿真器一致

按 `simulation.py` 自身的循环重建调制序列 `m`，再用 `S b` 还原，**重构误差精确为 0.0**（两个用例）。

| 用例 | `n_split` | `n_meta` | 实际块数 | `= n_split`? | 短尾段 |
|---|---|---|---|---|---|
| `M=320, f_mod=1.0 MHz` | 16 | 20 | 16 | ✅ | 无 |
| `M=320, f_mod=875 kHz` | 14 | 22 | **15** | ❌ | **有（末段 12 点）** |

第二个用例是重点：**实际块数 `ceil(M/n_meta)` 可以不等于 `n_split`**。生产生成器在 `i % n_meta == 0` 处切换相位，因此当 `n_meta` 不整除 `M` 时会多出一个短尾段。`Segmentation.from_legacy_simulator` 正确复现了这一行为，其 docstring 也已明确说明。任何把 `B` 当作 `n_split` 的实现都会在非整除配置上错位。

---

## 2. Exact QPSK Phase Sweep

### 2.1 归约链条的实现与证明一致

`max_{b∈Q^B} |b^H c| = max_{φ∈[0,π/2)} Σ_r max(|Re(e^{−jφ}c_r)|, |Im(e^{−jφ}c_r)|)` 的四步归约（模的相位表示 → 有限集与紧区间上最大值可交换 → 固定 φ 时按 `r` 可分 → `conj(q)` 遍历四点给出 `max(|Re|,|Im|)`）在 `phase_sweep.py` 的模块 docstring 中完整给出，且**取等条件被显式证明**（`|b*^H c| ≥ Re(e^{−jφ*}b*^H c) = ψ(φ*) ≥ max_b |b^H c| ≥ |b*^H c|`，四段夹逼）。

事件集 `φ_r = (arg(c_r) − π/4) mod (π/2)`、四fold 对称 `ψ(φ+π/2)=ψ(φ)`、区间内 `ψ = A cos φ + B sin φ`、驻点 `atan2(B,A)` 需落在开区间内、区间长度 `< 2π` 故至多一个驻点平移落入——逐条与代码核对一致。

### 2.2 穷举验证：B=1…8，352 个实例

| 指标 | 结果 |
|---|---|
| 实例数（随机 + 退化 + 特殊相位 + 近并列） | **352** |
| 复增益目标值超出 4 ulp | **0** |
| 正实增益目标值超出 4 ulp | **0** |
| 最坏相对偏差（复 / 正实） | **3.02e−16 / 2.23e−16** |
| 返回非法 QPSK 序列 | **0** |

覆盖的退化情形（`degenerate_cases`）：全零向量、单个零分量、半数零分量、重复事件（全部分量同一射线）、事件落在 `φ=0`（相位为 `π/2` 整数倍）、事件恰在分支切换点（`π/4` 整数倍）、构造出的精确双最优、幅值 `1e−300`、`1e300`、跨 300 个数量级的动态范围、以及 (B1) 取等的公共相位向量。

穷举参照 `exhaustive_oracle.py` **不 import** `phase_sweep`，仅共用字母表常量（共用字母表不是共用算法），满足「穷举参考实现必须独立于 Phase Sweep」的要求。

### 2.3 发现 F1：**目标值的 bitwise 相等不是良定义的最优性判据**

这是本轮最重要的方法论发现。初版测试要求「返回的 `b` 属于穷举 bitwise 最优集」，在 352 例中失败了 14 例。深入仲裁后确认**这不是扫描算法的缺陷**：

对 `c_r = exp(j(r+i)π/8), B=4`：

- 在 60 位精度下重建**精确**的 `c`，扫描返回的 `b` 与穷举最优的 `b` 都精确达到同一真最大值 `3.62450978541155142892098516609`，即两者**数学上同为最优**；
- 但对该 float64 `c`，256 个序列中有 **8 个**数学并列最优，而在 `matmul` 求和顺序下只有 **4 个**落在 bitwise 最大值上；
- 同一个最优向量，用 `np.vdot` 评估与用 `seqs.conj() @ c` 评估，结果相差 **1 ulp（4.44e−16）**。

因此「bitwise 最优集」依赖于求和顺序，用它当判据会**误判一个正确的求解器**。

### 2.4 发现 F2：并列输入上扫描值可比真最大值低最多 **0.13 ulp**

改用正确的判据（高精度最优性 + ulp 容差）后，在 150 个实例（B=1…6，含全部退化族）中：

- **12 例**在高精度下非最优，**全部**落在人为构造的精确并列族 `phase_pi8_*`；
- 最大差距 **0.13 ulp**（≈4e−17 相对），其余为 0.02–0.09 ulp；
- 每例的 HP 并列类恰有 **4 个**成员，扫描返回的是并列类之外的一个向量。

机理：扫描最大化的是**连续松弛** `ψ_c(φ)`，随后在选定的 `φ*` 处按坐标恢复 `b`；`polish` 步骤会重算可达值 `|b^H c|` 并在邻近候选相位中取最优，因此该效应已被大幅压制，但在精确并列时仍残留亚 ulp 量级的损失。

**影响评估（这是关键，不能夸大也不能隐瞒）**：

- 对**估计精度**：0.13 ulp ≈ 4e−17 相对，完全可忽略；
- 对**剪枝安全性**：这正是危险区间。若 incumbent 比某窗口的真实 `J_k^*` 低 0.13 ulp，而停止判据用普通 float64 的 `<=`，则该窗口可能被错误剪掉。
- **结论**：不能声称 `exact_phase_sweep.value` 是「精确最大值」；正确表述是「在 0.15 ulp 内达到最大值，且返回值总是某个可行 `b` 的实际目标值」。`PhaseSweepResult.value` 的 docstring 已正确地将自己描述为 `|b*^H c|`（可达值）而非 `upper_bound`（连续松弛最大值），这一区分是**正确且必要**的。

---

## 3. B1 与 Stage 3A 的一致性核查（任务书 §五 三项 + 审计新增）

### 3.1 F3：Stage 3A 报告 §4.4 的"升序"表述与代码不符——**报告错，代码对**

`STAGE3A_REPORT.md` 第 582 行：

> 用 (B1) 做完整的分支定界：按 `U1_k` **升序**处理窗口，维护已求精确分数的 incumbent，一旦 `U1_k ≤ incumbent` 即可停止——因为 (B1) 保证后续窗口的 `J_k` 都不会超过 `U1_k`。

`multihypothesis.py::bound_driven_full_prune` 第 626 行实际是：

```python
order = np.argsort(-upper, kind="stable")     # 降序
```

**降序才是正确的**：只有按上界从大到小访问，才能由「当前窗口的上界 ≤ incumbent」推出「所有剩余窗口的上界也 ≤ incumbent」，从而合法终止。若真按升序，第一个窗口就会触发终止条件，算法毫无意义。

按 §1.2，冻结的 Stage 3A 报告**不予修改**；此处记录正确表述，供 SPL 稿件采用：

> 按 `U_1(k)` **降序**访问窗口，维护由可行 QPSK 序列得到的 incumbent；当剩余窗口的最大上界不超过 incumbent 时终止。

同时注意：该句里的 `≤` 也需修正为严格 `<`，见 F5。

### 3.2 F4：B1 减少的是**精确求解次数**，不是相关计算——已被代码与计时双重确认

`bound_driven_full_prune` 第一步就是

```python
all_c = fast_block_correlations(y, x, seg)   # 全部 L 个窗口，O(L·M)
upper = bound_triangle(all_c, e_x)           # 全部 L 个窗口，O(L·B)
order = np.argsort(-upper, kind="stable")    # O(L log L)
```

`n_windows_scored` 恒等于 `L`，`extra["exact_solve_fraction"] = n_solved / L`。Stage 3A 报告对此的表述是准确的（§6「诚实的限制」明确写了 `windows_scored` 恒为 `L`）。

Stage 3B 的 `certified_bnb` 进一步把这四段**分别计时**（`correlation_s` / `bound_s` / `sort_s` / `exact_solve_s` / `total_s`），实测见 `STAGE3B_SAMPLEWISE_REPORT.md`。M=320 samplewise 的预飞测量：

| 阶段 | 耗时 | 是否被 B1 省去 |
|---|---|---|
| 相关构造（全部 `L=2881` 窗口） | 19.93 ms | ❌ 不省 |
| B1 上界（全部窗口） | 3.30 ms | ❌ 不省 |
| 上界排序 | 0.12 ms | ❌ 不省 |
| 精确 Phase Sweep（**每次 8.53 ms**） | 取决于剪枝率 | ✅ **这才是 B1 省的部分** |
| 全窗口批量扫描（参考） | 15 218 ms | — |

因此**任何"只计算少量窗口"的表述都是错误的**；正确表述是"只**精确求解**少量窗口"。

### 3.3 F5：`upper[k] <= best_value` 的浮点判据未经认证，且 `<=` 会破坏 tie-break

第 633 行：

```python
if upper[k] <= best_value:
    break                     # valid: every remaining bound is <= this one
```

三个独立问题：

1. **`upper[k]` 是舍入值。** 真实 `U_1(k)`（基于精确相关）可能大于计算值，于是一个真实上界仍超过 incumbent 的窗口可能被剪掉。误差来源包括：块相关求和（`q_r` 项）、复数模、`B` 项绝对值求和、平方、除以 `E_x`，以及 `E_x` 自身（`M` 项求和）。
2. **`best_value` 不是经核验的下界。** 它来自 `explained_energy` → `batched_explained_complex`，返回的是**连续松弛** `max_φ ψ_{c}(φ)`，而非用某个可行 `b` 重算的 `|b^H c|`。结合 F2，它可能比真最大值低 0.13 ulp——方向上恰好使剪枝更激进。
3. **`<=` 剪掉了并列最优。** 若某窗口 `U_1(k)` 恰等于 incumbent 且其 `J_k^*` 也等于 incumbent（(B1) 在真实无噪声窗口取等，见 §5.2 推导），该窗口就是一个并列最优；按 §5.3.4「任何可能包含并列最优的窗口都不得被错误剪枝」与「最小 `k` 优先」，它必须被检查。

修正方案已在 `stage3b/certified.py` 实现：向外上包络 `U_upper`、向内下包络 `J_lower`（由**验证可行**的 `b` 重算）、仅在 `max_remaining U_upper < J_lower`（**严格**）时剪枝、并列时取最小 `k`。见 `STAGE3B_NUMERICAL_SAFETY_REPORT.md`。

### 3.4 F6（审计新增，任务书未点名）：`_finish` 的 tie-break 与全扫描不一致

`multihypothesis._finish` 与 `fast_scan._exact_ml_from_explained` 都用

```python
best_index = int(np.argmax(explained))      # first maximum
```

但两者传入的 `ks` 顺序**不同**：

- 全扫描：`ks = arange(L)`，**升序** → `argmax` 取首个最大值 → **最小 `k`**，与文档约定一致；
- B1：`ks = solved_ks`，按 **`U_1` 降序**追加 → `argmax` 取的是 `U_1` 最大的那个并列者，**未必是最小 `k`**。

因此当两个窗口 `explained` 精确相等而 `U_1` 不同时，全扫描返回较小 `k`，B1 返回 `U_1` 较大的 `k`——**两者可能给出不同的最优时延**，尽管目标值相同。

Stage 3A 报告的「60/60 cell 上 joint 与延迟命中与参考逐记录完全相同」并未暴露此问题，因为随机噪声下 `explained` 的浮点精确相等极罕见。但 samplewise（`B=M`，对称性更高）与低噪声/无噪声场景会显著提高并列概率，因此该缺陷必须在 SPL 之前修掉。`certified_bnb` 的实现显式处理了这一点：

```python
tied_smaller_k = (explained == best_explained and best_k is not None and k < best_k)
if better or tied_smaller_k: ...
```

并把全部并列窗口记录在 `tie_candidates` 中供审计。

### 3.5 F7：`model.insertion_matrix` 存在潜伏缺陷（无调用者，未就地修复）

```python
p[k:k + m_len, np.arange(m_len)] = 1.0
```

混用**切片**与**单个整数数组**时，numpy 取的是**叉积**而非配对，因此整个 `m_len × m_len` 方块被填 1，而不是只填对角。实测证据：

| 量 | 实测 | 应为 |
|---|---|---|
| `insertion_matrix(14, 9, 2).sum()` | **81.0** | 9 |
| `P[2:11, :]` | 全 1 的 9×9 方块 | 单位阵 |
| `P @ arange(9)` | 窗口内每行都是 `36` | `[0,1,2,…,8]` |

一行修复：`p[k + np.arange(m_len), np.arange(m_len)] = 1.0`（两个高级索引 → 逐元素配对）。

**爆炸半径为零**：`git grep insertion_matrix` 显示它只出现在 `model.py` 自身的定义与 `__all__` 中，**无任何调用者**；所有稠密参照路径走的是 `pulse_design_matrix`，而后者经审计与手算 `P_k X S` 一致到 1e−12 以内（`correlation_definitions` 的 `pulse_design_matrix_equals_Pk_X_S`）。因此 **Stage 1–3A 的任何已发表结果都不受影响**。

**为何不就地修复**：`model.py` 的 SHA-256 被记录在冻结的 `stage3a_results.json` 的 `source_files_sha256` 中。修改它会使该溯源哈希无法验证，而 §16.1 的要求恰恰是「不得再出现无法确认实验究竟使用哪一版本代码的情况」。因此 Stage 3B 在 `stage3b/audit_algebra.py` 内提供正确实现 `insertion_matrix_dense`，并以 `insertion_matrix_reference_bug()` 把缺陷证据固化为一条可执行的审计记录（含"为何不修"的理由）。是否单独修复 `model.py` 由作者决定。

这个缺陷的危险性在于它是**静默的**：函数名、docstring、返回形状全部正确，只有实际取值错误。我的初版审计正是用它作为 `c_k` 的稠密参照，导致 16/16 项"失败"——失败的是参照式，不是被测代码。这说明审计工具本身也需要被验证。

### 3.6 F8：`validate_segmentation` 未直接检查列支撑不相交

`validate_segmentation` 检查 `S_binary` 与 `row_sums_all_one`，二者的合取**蕴含**不相交性（每行恰一个 1，故任意两列不可能在同一行同时为 1），但报告字典里没有 `pairwise_disjoint` 这一项。`structure_of_S` 补上了直接测量（`pairwise_overlaps`、`uncovered_samples`），实测均为 0。这不是缺陷，但把一个被蕴含却从未被评估的性质显式化，可防止将来放宽某个前置条件时静默失效。

---

## 4. 复杂度：理论、实现、实测三者必须分开（任务书 §十.4）

`fast_scan.py` 自身的 docstring **已经诚实标注** `O(L B^2)` 与 `O(chunk·B^2)`，这一点应当肯定。问题在于论文叙述若引用标量算法的 `O(B log B)` 就会失真。

| 环节 | 标量算法理论复杂度 | 当前向量化实现复杂度 | M=320 samplewise 实测 |
|---|---|---|---|
| 块相关 `c_k`（全部 `L`） | `O(L M)` | `O(L M)`，`B` 次 `np.correlate` | 19.93 ms |
| B1 上界 `U_1` | `O(L B)` | `O(L B)` | 3.30 ms |
| 上界排序 | `O(L log L)` | `O(L log L)` | 0.12 ms |
| Phase Sweep（单窗口，标量） | `O(B log B)` | `O(B log B)`，含 `O(B)` 的 polish | **8.53 ms** |
| Phase Sweep（全部窗口，批量） | `O(L B log B)` | **`O(L B²)`** | 15 218 ms（chunk=1） |
| 正实增益（全部窗口，批量） | `O(L B)` | `O(L B)` | 9.38 ms |

### 4.1 F9：批量实现的 `O(B²)` 广播，及 chunk 的真实约束是**缓存**而非内存

`_explained_complex_chunk` 用 `p[:, None, :]`（`[n,1,B]`）与 `cos_m[:, :, None]`（`[n,B+1,1]`）广播，生成 `[n, B+1, B]` 的中间量，同时存活的约有 4 个复数数组加 2 个实数数组。单个数组的字节数为 `chunk·(B+1)·B·16`：

| B | chunk=512 | chunk=64 | chunk=8 | chunk=1 |
|---|---|---|---|---|
| 16 | 2.1 MiB | 0.3 MiB | 0.04 MiB | ~0 |
| 160 | 201.2 MiB | 25.2 MiB | 3.1 MiB | 0.4 MiB |
| **320** | **802.5 MiB** | 100.3 MiB | 12.5 MiB | **1.6 MiB** |

实测（M=320, N=3200, L=2881）峰值内存与耗时：

| chunk | 峰值内存 | 全窗口批量耗时 |
|---|---|---|
| 512（`DEFAULT_CHUNK`） | **3682.9 MiB** | 27 150 ms |
| 64 | 460.4 MiB | 26 443 ms |
| 8 | 57.6 MiB | 26 788 ms |
| **1** | **7.2 MiB** | **15 219 ms** |

**两个结论**：

1. `DEFAULT_CHUNK = 512` 在 `B = 320` 下峰值 3.7 GiB，验证了 §6.4「不能直接沿用原默认 chunk」的警告；
2. **chunk=1 不仅省 500 倍内存，还快 1.8 倍**。原因不是内存不足，而是 `[512,321,320]` 的临时量远超 L2 缓存导致访存受限，而 `[1,321,320]` 可完整驻留缓存。

据此 Stage 3B 采用**按缓存容量**推导的 chunk 规则（`cache_aware_chunk`，目标单个临时量 ≤2 MiB）：

| B | 5 | 16 | 24 | 60 | 160 | 320 |
|---|---|---|---|---|---|---|
| chunk | 4369 | **481** | 218 | 35 | 5 | **1** |

`B=16 → 481` 与历史默认值 512 几乎相同，这正好解释了**为什么 Stage 3A 从未遇到该问题**——它的所有配置 `B ≤ 32`，而问题只在 `B = M ≥ 160` 的 samplewise 场景才出现。这条规则是测量得出的，不是猜的。

---

## 5. (B1) 上界在真实窗口取等的条件（任务书 §5.2）

无噪声、真实窗口 `k_0`、`y = g P_{k_0} X S b_true` 时：

```
c_{k_0} = S^H X^H P_{k_0}^H y = S^H X^H X S (g b_true) = diag(d) · (g b_true)
即  c_{k_0, r} = g · d_r · b_true,r ,   d_r = Σ_{i∈I_r} |x_i|²
```

于是 `|c_{k_0,r}| = |g| d_r`，且 `arg(c_{k_0,r}) = arg(g) + arg(b_true,r)`。取 `φ* = arg(g)`，则 `e^{−jφ*} c_{k_0,r} = |g| d_r b_true,r`，其相位恰为 QPSK 四点之一，故 `|Re|` 与 `|Im|` 中必有一个等于模长本身，且 `b = b_true` 时

```
Σ_r max(|Re|,|Im|) = Σ_r |g| d_r = |g| Σ_r d_r = |g| E_x
```

而三角不等式上界 `Σ_r |c_{k_0,r}| = |g| Σ_r d_r = |g| E_x`，**两者相等，(B1) 取等**。

- **充分条件**：`d_r > 0` 对所有 `r`（即每段至少含一个 `|x_i| ≠ 0` 的采样点）、无噪声、增益为单一复标量、`S` 已知且正确。
- **`d_r = 0` 的退化**：此时 `c_{k_0,r} = 0`，该分量对上界与目标都贡献 0，取等仍然成立，但 `b_r` **不可辨识**（任意 QPSK 值都最优）。这是符号恢复的固有歧义，不是算法缺陷；`phase_sweep` 的确定性规则令其取 `b_r = 1`。
- **复增益 vs 正实增益**：正实增益下 `arg(g) = 0` 被约束，只有当 `b_true` 恰好使所有 `d_r b_true,r` 的实部非负且虚部为零时才取等——一般**不取等**，因此 `J_k^+ ≤ J_k` 且上界更松。这与实测一致：正实增益下剪枝率更低（见 samplewise 报告）。
- **有噪声时不得声称取等**，只做 `Δ_k = U_1(k) − J_k^*` 的统计。

---

## 6. Go/No-Go 数学清单（任务书 §十五「数学」部分）

| 条件 | 结论 | 依据 |
|---|---|---|
| 完整记录 Profile-ML 推导正确 | ✅ | §1，48 项残差检查最大偏差 3.24e−16 |
| 任意合法分段下 `b^H S^H X^H X S b = E_x` | ✅ | §1.1，且成立条件比文档更宽 |
| Exact Phase Sweep 有完整证明 | ✅ | §2.1，归约链条与取等条件齐备 |
| 穷举对照通过 | ✅ | §2.2，352 实例、B=1…8、0 失配 |
| 复增益与正实增益严格区分 | ✅ | §1，`J⁺ ≤ J`、正实无 gauge、闭式在 `φ=0` |
| gauge 与 tie-breaking 正确 | ⚠️ **部分** | gauge 精确不变（偏差 0.0）；**tie-breaking 存在 F6 缺陷**，已在 `certified_bnb` 修正，但 Stage 3A 的 `bound_driven_full_prune` 未修 |

**数学部分总体判定：核心推导全部通过**；唯一未通过项是 tie-breaking，且已在 Stage 3B 的新实现中修复并有回归测试（`test_the_tie_break_prefers_the_smallest_k`、`test_pruning_uses_a_strict_inequality_so_ties_are_not_discarded`）。

---

## 7. 发现汇总

| 编号 | 发现 | 严重度 | 影响已发表结果? | 处置 |
|---|---|---|---|---|
| F1 | Stage 3A 报告 §4.4 写"升序"，代码是降序（代码对） | 文档 | 否 | 记录于此，不改冻结报告 |
| F2 | 并列输入上扫描值可比真最大值低 ≤0.13 ulp | 低（精度）/ **高（剪枝安全）** | 否 | 由认证包络吸收，见数值安全报告 |
| F3 | `upper[k] <= best_value` 未经浮点认证且 `<=` 破坏 tie-break | **高** | 否（未观测到误剪） | `certified_bnb` 用严格 `<` + 双向包络 |
| F4 | B1 不省相关计算，只省精确求解 | 表述 | 否（Stage 3A 已正确表述） | 四段分别计时 |
| F5 | incumbent 来自连续松弛而非核验可行值 | **高** | 否 | `certified_incumbent` 强制可行性检查 |
| F6 | `_finish` 的 tie-break 与全扫描不一致 | 中 | 否（60/60 未触发） | `certified_bnb` 显式最小 `k` |
| F7 | `model.insertion_matrix` 叉积索引缺陷 | 中（潜伏） | **否，零调用者** | 不就地修复（溯源哈希），提供正确实现 + 固化证据 |
| F8 | `validate_segmentation` 未直接检查不相交 | 低 | 否 | `structure_of_S` 补直接测量 |
| F9 | 批量扫描 `O(L B²)`；`DEFAULT_CHUNK=512` 在 `B=320` 峰值 3.7 GiB 且更慢 | **高（samplewise 可行性）** | 否（Stage 3A 的 `B ≤ 32`） | `cache_aware_chunk` 按缓存推导 |

**没有任何一条发现推翻 Stage 3A 的已发表数值结果。** F1 是文档表述、F2/F3/F5/F6 是数值安全边界（实测未触发误剪）、F7 无调用者、F9 只在 Stage 3A 未覆盖的 `B ≥ 160` 区间才成为问题。

---

## 8. 复现

```powershell
python -m pytest tests/joint_w_m_optimization/test_stage3b.py -q     # 35 passed
```

审计入口：`research.joint_w_m_optimization.stage3b.audit_algebra.run_full_algebra_audit`（返回全部 `AuditVerdict`，本报告表 1 即其汇总）。
