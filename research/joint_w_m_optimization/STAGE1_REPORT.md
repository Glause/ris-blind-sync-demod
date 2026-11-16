# Stage 1 报告：联合 W–m 研究的数学验证与精确 Profile-ML 原型

> 对应任务书 *Stage 1 Mathematical Validation and Exact Profile-ML Prototype for
> Joint W–m Research*。本报告只覆盖 §7（Stage 1 实现范围）与 §10（报告要求），
> Stage 2 结果见 `STAGE2_ORACLE_REPORT.md`。
>
> 阅读顺序建议：先看 §0 结论与 §4 缺陷记录 —— 本阶段的主要价值不在于写了多少代码，
> 而在于穷举验证暴露出了 **4 个真实的实现缺陷**，其中 1 个会让所有全窗口 ML 结果错乱，
> 另 1 个潜伏在 `alpha` 先验的 DP 里、只在 1 ulp 尺度上发作。

---

## 0. 结论摘要

| 项目 | 结果 |
| --- | --- |
| Stage 1 正确性测试 | **5521 passed / 0 failed**（38.6 s） |
| phase sweep vs `4^B` brute force（§7.3 门槛 `< 1e-9`） | 归一化最大偏差 **0.0**（B = 1..8，每档 200 次独立抽样） |
| full-window exact ML vs 穷举 `(k, b, g)`（§7.4） | 最优目标值、`k`、序列（模全局 gauge）**全部一致** |
| 软窗映射 `A(e_k) == A_k`（§7.5） | **逐位精确**（`max_abs_diff == 0.0`，所有 `k`、所有分段配置） |
| 两种增益模型 | 分开实现、分开断言、分开报告，**从未合并进同一数字** |
| `alpha` | 主模型 `alpha = 0`；`alpha > 0` 仅作先验失配扩展，且 ML 主路径**结构上不暴露 alpha 参数** |
| 修改既有文件 | **0 个**（10 个 commit 全部只新增文件，未触碰任何既有被跟踪文件，见 §1.2） |
| 本阶段发现并修复的实现缺陷 | **4 个**（§4.1），另有 1 处名实不符的 API（§4.2）、1 处 docstring 错误数学主张（§4.3）、以及 8 类我自己写错的测试预期（§4.4） |

**一句话结论**：完整记录 profile likelihood、精确有限事件 QPSK 相位扫描、全窗口精确 ML
三条主线现在都被**穷举参考**钉死在双精度极限上；统计模型与数学算法的正确性已经确立，
可以进入 Stage 2。

---

## 1. 分支、工作区与提交边界

```
仓库          Glause/ris-blind-sync-demod
分支          research/joint-w-m-optimization
base commit   0612f65   （已用 git merge-base --is-ancestor 验证为 HEAD 的祖先）
开工时 HEAD   ddaf106   "research: clarify trellis complexity is independent of segment count"
开工时状态    0 ahead / 0 behind origin/research/joint-w-m-optimization
提交作者      Glause Guo <944167303@qq.com>
              （仓库未配置 user.name / user.email，故用 git -c 单次传参，
                未修改任何全局或仓库级 git 配置文件）
```

**工作区隔离**：任务书 §1 要求使用独立 worktree `../ris-blind-sync-demod-joint-wm`。
用户随后明确指示：「我自己 git fetch origin 过了 然后切换了分支 在这个分支上你可以随便动吧
不要影响我其他分支就行」——即在**当前分支就地工作**，放弃独立 worktree 的要求，但保留
「只碰这个分支 / 只 fast-forward 推送 / 不影响其他分支」的约束。因此本阶段：

- 未创建、未删除、未切换任何 worktree；
- 未 checkout 任何其他分支；
- 未执行 rebase / cherry-pick / force push / merge；
- 未修改任何被 git 跟踪的既有文件（§10 有逐项声明）。

### 1.1 新增文件

```
research/joint_w_m_optimization/
    __init__.py              102 行   包导出与阅读指引
    segmentation.py          329 行   一般分段常数 S 矩阵
    model.py                 340 行   完整记录信号模型、块相关、仿真器
    profile_likelihood.py    340 行   profile likelihood 三条路径 + 稠密参考
    phase_sweep.py           528 行   精确有限事件 QPSK 相位扫描 + brute force 参考
    exact_ml.py              334 行   全窗口精确 ML + 穷举 (k,b,g) 参考
    prior_alpha.py           310 行   alpha 相位转移先验（含 4 状态链式 DP）
    validation.py            373 行   独立参考实现与交叉检查
    STAGE1_REPORT.md                 本报告

tests/joint_w_m_optimization/
    conftest.py              144 行   seed / 分段配置 / 记录工厂 fixture
    test_segmentation.py     292 行    72 tests
    test_profile_likelihood.py 414 行 1496 tests
    test_phase_sweep.py      553 行  1783 tests
    test_exact_ml.py         467 行   859 tests
    test_gain_models.py      889 行  1311 tests
```

### 1.2 提交序列

任务书 §10 要求「小而清晰的 commit」。Stage 1 拆成 10 个 commit，**严格按模块依赖顺序**
提交，因此每个中间 commit 都能独立导入（已逐个用 `git archive` 导出该 commit 的
`research/` 子树并实际 `import` 验证，结果 1/1、2/2、3/3、4/4、5/5、6/6、7/7、7/7）：

```
e7a92ac  research: add general piecewise-constant segmentation model      segmentation.py
f9a5f1f  research: add the full-record signal model and both gain models  model.py
833527c  research: add the exact full-record profile likelihood           profile_likelihood.py
7de2c74  research: add the exact finite-event QPSK phase sweep            phase_sweep.py
016edb0  research: add the full-window exact profile-ML solver            exact_ml.py
2276c8a  research: add the alpha phase-transition prior ...               prior_alpha.py
e39064a  research: add independent validation references                  validation.py
344acbb  research: export the joint W-m Stage 1 package                   __init__.py
7307bd4  tests: add the Stage 1 correctness suite ...                      tests/ (6 files)
(本报告)  research: document the Stage 1 validation results               STAGE1_REPORT.md
```

依赖关系（决定了上面的顺序）：

```
segmentation ─┬─> model ─┬─> profile_likelihood ─┬─> exact_ml
              │          │                       │
              │          └─> phase_sweep ────────┤
              │                                  └─> validation
              └────────────────> prior_alpha <── phase_sweep
```

`__init__.py` 放在最后一个源码 commit：它是纯 re-export，若先提交就会因缺少被导出模块而
无法导入。`research/__init__.py` 已存在于仓库（regular package），但子目录在本阶段之前
没有 `__init__.py`；实测确认此时 `research.joint_w_m_optimization` 作为 namespace package
仍能解析相对导入，所以上述中间 commit 的可导入性成立。

---

## 2. 数学模型与代码实现的对应关系

### 2.1 一般分段常数 QPSK 调制（§2）

分段数 `B`、每段采样数 `q_b`、总采样数 `M` 全部是**自由参数**，只受 `sum_b q_b = M` 约束。
边界 `0 = n_0 < n_1 < ... < n_B = M`，选择矩阵 `S in {0,1}^{M x B}`，调制向量 `m = S b`，
`b in Q^B`，`Q = {1, j, -1, -j}`。

| 数学对象 | 代码 |
| --- | --- |
| `S` | `Segmentation.matrix`（惰性缓存，只读） |
| `m = S b` | `Segmentation.expand(b)` / `expand_symbols(seg, b)` |
| `S^H` 的插入算子视角 | `insertion_matrix(seg)` |
| `D_M`（采样域差分） | `difference_operator(M)` |
| `D_b`（段域差分） | `block_difference_operator(B)` |
| 由 `(T_p, F_s)` 重构 `M` 与边界 | `Segmentation.from_timing(...)`，`M = fix(T_p * F_s)` |
| 复现旧仿真器的默认网格 | `Segmentation.from_legacy_simulator(...)` |

**硬编码禁令的执行方式**：`test_segmentation.py` 用 **AST 扫描**（不是文本 grep）检查
6 个算法模块中的所有整数字面量，断言不存在 `16` 或 `20`。AST 扫描天然跳过注释，且
docstring 是 `str` 常量、被 `isinstance(value, int)` 过滤掉，因此文档里可以正常讨论
「旧配置的 16 × 20」而不触发误报。

同时 `test_default_generator_grid_is_reproduced_but_is_only_a_special_case` 用**计算出来的**
`n_split = max(1, int(2 * T_p * F_s / ...))` 复现旧网格，并在 `M = 321`（不整除）下验证
末段变短、段数取 ceil —— 证明 `16 × 20` 只是默认参数的巧合，不是模型的假设。

### 2.2 完整接收记录模型与 profile likelihood（§3）

```
y = g * P_k X S b + w,      w ~ CN(0, sigma^2 I_N)
A_k = P_k X S                （N x B）
```

`P_k` 是硬窗口选择算子（`P_k^H` 取出 `y[k:k+M]`），`X = diag(x)`，`x` 是单位幅值 LFM 参考
（`|x_i| = 1`，故 `E_x = ||x||^2 = M`）。

增益闭式消元：

```
复增益      g*(k,b) = b^H c_k / E_x,        c_k = A_k^H y = S^H X^H P_k^H y
正实增益    g*(k,b) = [Re(b^H c_k)]_+ / E_x
```

消去 `g` 后的 profile residual：

```
ell(k,b) = ||y||^2 - explained(b, c_k)
explained = |b^H c_k|^2 / E_x          （复增益）
          = [Re(b^H c_k)]_+^2 / E_x    （正实增益）
```

因为 `||y||^2` 与 `(k, b)` 无关，**全窗口 ML 等价于对每个 `k` 最大化 `explained`**。

| 数学对象 | 代码 |
| --- | --- |
| `c_k = A_k^H y`（单窗口，`O(MB)`） | `block_correlations_at(y, x, seg, k)` |
| `c_k`（全部 `k`，批量 `O(LM)`） | `block_correlations(y, x, seg)` |
| `A_k`（稠密，仅参考） | `pulse_design_matrix(x, seg, n_len, k)` |
| `P_k^H y` | `extract_window(y, k, M)` |
| `P_k v` | `embed_window(v, n_len, k)` |
| `g*` | `optimal_gain_direct` / `gain_from_blocks` |
| `ell` | `residual_direct` / `profile_residual_from_blocks` / `min_residual_direct` |
| `-log` 形式的 profile NLL | `profile_nll(residual, sigma)` |

`test_profile_likelihood.py` 用**四条互不共享代码路径**的实现对同一组数据交叉验证：
`numpy.linalg.lstsq` 直接最小二乘、解析 `g` 更新、块相关闭式公式、模块的
`min_residual_direct`。为了让检验真正 off-model，`y` 取**任意复向量**而不是仿真记录。
正实增益一路用 `g >= 0` 射线上的暴力网格搜索 + 局部细化作为参考，只依赖定义式
`||y - g v||^2`，不使用任何闭式展开。

### 2.3 关键恒等式 `A_k^H A_k`

```
A_k^H A_k = S^H X^H P_k^H P_k X S = S^H X^H X S        （因为 P_k^H P_k = I_M）
```

三个结论，全部被测试断言：

1. **与 `k` 无关** —— `test_the_gram_matrix_does_not_depend_on_the_window_start`；
2. **精确对角**，对角元 `d_r = sum_{i in block r} |x_i|^2`；`|x_i| = 1` 时 `d_r = q_r`。
   分段长度不等时 `d_r` **不必相等**（实测 `(4,5)` 给出 `[4.0, 5.000000000000001]`），
   `verify_quadratic_form_identity` 报告 `gram_offdiagonal_max == 0.0`；
3. 对单位模 `b`，`b^H A_k^H A_k b = sum_r |b_r|^2 d_r = sum_r q_r = E_x = M`，
   **与分段长度分布无关** —— 实测 `max_quadratic_form_violation == 0.0`。

第 3 条是「`explained` 只依赖 `b^H c_k`」这一化简成立的前提，也是不需要等长分段的原因。

### 2.4 为什么不能用「窗口内残差」排序（§3 的核心告诫）

精确分解：

```
||y - g P_k X S b||^2 = ||P_k^H y - g X S b||^2 + ||(I - P_k P_k^H) y||^2
                        \_______ in_window ______/   \__ out_of_window __/
```

第二项**依赖 `k`**（窗外噪声能量随窗口位置变化），所以窗口内残差的排序与完整记录 ML
的排序**不等价**。这不是理论担忧，实测分歧率如下（连续 seed 0..19，未挑选）：

| B | 分段长度 | L | 增益模型 | 排序分歧 | 窗外能量极差 |
| --- | --- | --- | --- | --- | --- |
| 2 | (4, 5) | 10 | complex | 15/20 | 24.1 |
| 2 | (4, 5) | 41 | complex | 19/20 | 34.2 |
| 2 | (4, 5) | 81 | complex | **20/20** | 37.2 |
| 4 | (5, 2, 6, 3) | 41 | positive_real | 18/20 | 35.3 |
| 8 | (4,2,5,1,3,6,2,4) | 41 | complex | 19/20 | 38.5 |
| 8 | (4,2,5,1,3,6,2,4) | 81 | positive_real | **20/20** | 40.8 |

`residual_decomposition` 额外返回 `violation` 字段，实测恒为 0（分解本身精确成立）。
结论：**所有排序必须基于完整记录 profile likelihood**，代码中没有提供任何以窗口内残差
排序的求解入口。

### 2.5 精确有限事件 QPSK 相位扫描（§4，本阶段最重要）

出发点：`|z| = max_phi Re(e^{-j phi} z)`。于是

```
max_{b in Q^B} |b^H c|
  = max_{b} max_{phi} Re(e^{-j phi} b^H c)
  = max_{phi} max_{b} sum_r Re( conj(b_r) e^{-j phi} c_r )     （交换 max，有限集）
  = max_{phi in [0, pi/2)} psi_c(phi)
psi_c(phi) = sum_r max( |Re(e^{-j phi} c_r)|, |Im(e^{-j phi} c_r)| )
```

内层 `max_b` 逐坐标可分（这是复增益模型的关键结构），外层只需在一维相位上搜索。

**分支切换边界**：记 `c_r = |c_r| e^{j alpha_r}`，`z_r = e^{-j phi} c_r`。
`|Re z_r| = |Im z_r|` 当且仅当 `alpha_r - phi = pi/4 + n pi/2`，即

```
phi_r = (alpha_r - pi/4) mod (pi/2)  in  [0, pi/2)
```

**每个非零 `c_r` 在 `[0, pi/2)` 内恰好贡献一个事件**（`c_r = 0` 不贡献，因为四个分支得分
都是 0）。事件把 `[0, pi/2)` 切成至多 `B + 1` 个区间；在每个开区间内每个分量的分支固定，
所以

```
psi_c(phi) = A cos(phi) + B sin(phi)      （区间内精确成立）
驻点       phi_0 = atan2(B, A),  幅值 = hypot(A, B)
```

**四重旋转对称性**：`psi_c(phi + pi/2) = psi_c(phi)`（QPSK 字母表在乘 `j` 下封闭），
因此搜索区间只需 `[0, pi/2)`。

**算法**（`exact_phase_sweep`）：
1. 一次算出全部 `phi_r` 与归属（`switch_points_with_owners`）；
2. 排序 → `O(B log B)`，这是复杂度主导项；
3. 按序扫描事件，每个事件 `O(1)` 增量更新受影响的 1 个分量的 `(a, b)` 系数
   （分支系数规则：`+R -> (p, q)`、`-R -> (-p, -q)`、`+I -> (q, -p)`、`-I -> (-q, p)`，
   其中 `c_r = p + jq`）；
4. 每个区间检查两个端点与区间内有效驻点（仅当 `atan2(B,A) + 2 pi n` 落在该区间内）；
5. 取全局最大。

**这是精确的有限事件搜索，不是相位网格采样**。`polish=True` 只是数值保险：在 `phi*` 与
常数个邻近候选相位上重新评估**可达**目标 `|b^H c|` 并保留最优者，它不可能降低结果、
是确定性的、且不改变 `O(B log B)` 复杂度。测试断言 `polish=True/False` 两种模式都精确。

**复杂度审计**（可执行，不只是注释）：`PhaseSweepResult.n_events` / `.n_intervals` 被测试
断言 `n_events <= 非零分量数`、`n_intervals == n_events + 1 <= B + 1`。实测（200 次抽样/档）：

| B | sweep (ms) | brute force `4^B` (ms) | 比值 | 归一化 `\|J_sweep - J_brute\|` | n_events | n_intervals |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.166 | 0.012 | 0.1× | **0.0** | 1 | 2 |
| 2 | 0.192 | 0.030 | 0.2× | **0.0** | 2 | 3 |
| 3 | 0.226 | 0.111 | 0.5× | **0.0** | 3 | 4 |
| 4 | 0.303 | 0.502 | 1.7× | **0.0** | 4 | 5 |
| 5 | 0.425 | 2.187 | 5.1× | **0.0** | 5 | 6 |
| 6 | 0.475 | 8.465 | 17.8× | **0.0** | 6 | 7 |
| 7 | 0.462 | 30.638 | 66.4× | **0.0** | 7 | 8 |
| 8 | 0.504 | 128.192 | **254.4×** | **0.0** | 8 | 9 |
| 10 | 0.435 | — | — | — | 10 | 11 |
| 12 | 0.451 | — | — | — | 12 | 13 |

sweep 耗时在 `B = 1..12` 上**基本持平**（0.17 → 0.50 ms），说明实测行为与 `O(B log B)`
一致、且常数被 numpy 每次调用的固定开销主导。**诚实说明**：在 `B <= 3` 时 brute force
反而更快（比值 0.1–0.5×），sweep 的优势从 `B = 4` 才开始显现，`B = 8` 已达 254 倍。

### 2.6 符号恢复与精确性证明

给定最优相位 `phi*`，逐坐标取分支得分最大者：

```
z = e^{-j phi*} c,   scores = [Re z, Im z, -Re z, -Im z]  对应  b = [1, j, -1, -j]
b_r = Q[argmax_s scores[r, s]]
```

`np.argmax` 返回首个最大值，这就是**确定性 tie-breaking**（含 `c_r = 0` 的退化情形：
四个得分都是 0，取 `b_r = 1`）。

**精确性证明链**（`test_phase_sweep.py` A 节逐条断言）：设 `b*` 为恢复出的序列，

```
|b*^H c| >= Re(e^{-j phi*} b*^H c) = psi_c(phi*) >= max_phi psi_c(phi) >= max_b |b^H c| >= |b*^H c|
```

首尾同为 `|b*^H c|`，故全链取等：`psi_c(phi*) = max_b |b^H c|`，且 `b*` 确实达到该值。

**一处必须澄清的细节**：`phi` 是**恢复相位**，不保证等于 `arg(inner)`。因为可达目标
`|recover_symbols(c, phi)^H c|` 可以**严格大于** `psi_c(phi)`（400 次抽样中 335 次出现
`phi != arg(inner)`）。经 400 次抽样验证，成立的是以下三条**精确**关系，它们被写入
`PhaseSweepResult.phi` / `.inner` 的 docstring 并被测试逐条断言：

```
|inner|                    = value                                  （偏差 0.0）
Re(e^{-j phi} * inner)     = psi_c(phi)                             （偏差 3.6e-15）
psi_c(arg inner)           = value = max_phi psi_c(phi)             （偏差 1.8e-15）
```

而 `inner = value * e^{j phi}` **不成立**（实测偏差可达 0.936）。docstring 明确写了
「do not rely on it」。没有任何测试依赖它。

### 2.7 全局相位 gauge（§4）

`b -> q b`、`g -> g / q`（`q in Q`）使重构信号 `g P_k X S b` 完全不变，这是**不可消除的**
四重歧义。规范选取 `q = conj(b_0)` 使 `b_0 = 1`：

```
apply_gauge(b, g) -> (b_gauge, g_gauge),   b_gauge = q b,  g_gauge = g / q = g * b_0
```

**相位规范化后必须同步调整 `g`**：测试断言 `g_gauge * b_gauge == g * b`（逐元素，`atol=1e-12`）
以及 `gauge_invariance_check` 的 `max_abs_diff_over_rotations <= 2.5e-16`。

**全局相位旋转绝不能被当成符号恢复错误**：所有序列比对都通过
`gauge_class_matches(b1, b2) = any(allclose(b1, q*b2) for q in Q)` 进行。
`test_global_phase_rotation_is_not_counted_as_a_symbol_error` 构造 `c = b_true * M`
（此时 `b_true^H c = B * M` 且所有最大化子都是 `b_true` 的全局旋转），断言恢复结果落在
同一 gauge 轨道内。

### 2.8 两种增益模型的分离处理（§5）

当前 simulator 使用 `g = 10^{SNR_dB/20} > 0`（**正实增益**），这与「随机复增益」是两个
不同的统计模型。二者在本阶段**分开实现、分开求解、分开断言、分开报告**：

| | 复增益 `GainModel.COMPLEX` | 正实增益 `GainModel.POSITIVE_REAL` |
| --- | --- | --- |
| `g*` | `b^H c_k / E_x` | `[Re(b^H c_k)]_+ / E_x` |
| 单窗口最优得分 | `max_phi psi_c(phi)`（需相位扫描） | `psi_c(0) = sum_r max(\|Re c_r\|, \|Im c_r\|)`（**逐坐标可分，无需扫描**） |
| 求解器 | `exact_phase_sweep` | `max_positive_real`（独立实现） |
| gauge 自由度 | 有（`q in Q`） | **无** |
| 返回字段 | `phi != None`、`gauge_rotation != 1` | `phi is None`、`gauge_rotation == 1+0j`、`symbols is symbols_raw` |
| `g` 的取值 | 任意复数 | 实数且 `>= 0` |
| 增益估计误差律 | `E\|g_hat - g\|^2 = sigma^2 / M` | `E\|g_hat - g\|^2 = sigma^2 / (2M)` |

关系式 `max_b [Re(b^H c)]_+ = psi_c(0) <= max_phi psi_c(phi) = max_b |b^H c|` 被测试断言；
实测在通用随机 `c` 上几乎总是**严格**不等（20 次连续抽样中 `>= 19` 次严格）。

**正实增益不存在复增益的 gauge**：`test_positive_real_gain_never_admits_the_complex_gauge`
证明对任意 `q != 1`，`g / q` 要么不是实数、要么是负实数，都落在正实增益集合之外；因此
在正实模型下全局相位旋转**就是**符号错误，不能套用复增益的 gauge 判定。

**没有修改现有默认 simulator**：随机复增益的数据由研究目录内的
`model.simulate_record(gain_model=GainModel.COMPLEX)` 单独生成，
`src/ris_blind_sync/simulation.py` 全程只读。

**增益估计误差律的推导与实测**（这是本阶段新增的统计结论）：

```
c_r = g q_r b_r + n_r,   E|n_r|^2 = q_r sigma^2,   n_r 之间独立（支撑不交）
b^H c = g M + b^H n,     E|b^H n|^2 = sum_r q_r sigma^2 = M sigma^2
g_hat = b^H c / E_x = g + (b^H n) / M
=>  E|g_hat - g|^2 = sigma^2 / M          （复增益）
    g_hat = [Re(b^H c)]_+ / E_x = g + Re(b^H n)/M,  E(Re(b^H n))^2 = M sigma^2 / 2
=>  E|g_hat - g|^2 = sigma^2 / (2M)       （正实增益，圆对称噪声只有一半功率落在实轴）
```

`test_gain_estimator_error_matches_the_predicted_scale` 用 300 次 Monte-Carlo 抽样
（连续 seed，SNR = 25 dB，`sigma = 1`）实测经验二阶矩，与理论值的相对偏差在 30% 容差内
（300 个独立指数分布样本的均值标准差约 5.8%，30% 约等于 5 个标准差），**两种模型分别断言**。

顺带修正了一个我自己写错的容差：原先对含噪记录断言 `atol = 1e-6`，但由上式
`sigma / sqrt(M)` 在 `M = 7`、SNR = 20 dB 时约为 **0.378（3.8%）**，`1e-6` 在物理上
根本不可达。现改为 `6 * sigma / sqrt(M)`（单次失败概率 `exp(-36)`），并把精度**测量**
交给上面那个统计测试，而不是用一个不可能达到的容差假装精确。

### 2.9 `alpha` 相位转移先验（§6）

`alpha` **不是物理调制参数**。历史正则项在 `m = S b` 下化简为

```
(alpha/2) * sum_{i=1}^{M-1} |m_{i+1} - m_i|^2 = (alpha/2) * ||D_M S b||^2
                                              = (alpha/2) * ||D_b b||^2
                                              = (alpha/2) * sum_{r=1}^{B-1} |b_{r+1} - b_r|^2
```

段内差分恒为 0、每个段边界恰好被跨越一次，故**与分段长度分布无关**，只与 `b` 有关。
`sampled_difference_identity` 两侧显式计算并报告 `violation`，实测恒为 **0.0**（含
`(6,1,4,2,5,3)`、`(4,2,5,1,3,6,2,4)` 等不等长/含长度 1 的配置）。
`test_transition_penalty_is_independent_of_the_block_lengths` 进一步验证：固定 `b`，
在 `(3,3,3,3) / (5,2,6,3) / (1,8,2,5) / (7,7,7,7) / (12,1,1,4)` 五种分段下 `||D_M S b||^2`
取值集合的**基数为 1**。

QPSK 转移代价 `|q' - q|^2 = 2 - 2 cos(delta)`：

| 相位跳变 | 0° | ±90° | 180° |
| --- | --- | --- | --- |
| 代价 | **0** | **2** | **4** |
| Gibbs 权重 `exp(-(alpha/2) cost)` | **1** | **exp(-alpha)** | **exp(-2 alpha)** |

正 `alpha` 因此可解释为「相邻调制段倾向同相位」的 Markov/Gibbs 先验。

**策略执行**：
- `ALPHA_MAIN_MODEL = 0.0`。生成器按 i.i.d. 均匀分布抽取 `b`，故独立均匀 QPSK 的 ML 主
  模型必须 `alpha = 0`；
- `LEGACY_ALPHA_TV = 6.0` 只作为旧算法对照，**从不作为可调参数**；
- **不允许为提升某个测试结果调整 alpha** —— 这一条被**结构性**保证：
  `test_the_ml_pipeline_exposes_no_tunable_alpha_knob` 用 `inspect.signature` 断言
  `exact_ml_full_window` / `window_explained_energy` / `solve_window` / `exact_phase_sweep` /
  `max_positive_real` 的参数表里**根本不存在 `alpha`**。想调也没地方调。

**`alpha > 0` 的最优性状态（严格区分，不夸大）**：

| 求解器 | 问题 | 最优性 | 复杂度 |
| --- | --- | --- | --- |
| `dp_fixed_phase(c, phi, alpha)` | 固定 `phi` 的**线性化**内层问题 | **精确**（4 状态链，数据项可分 + 先验成对） | `O(\|Q\|^2 B) = O(16 B)` |
| `grid_dp_map(c, e_x, alpha, gm)` | 相位网格 + 内层 DP | **启发式**，`exact=False` | `O(n_phi * 16 B)` |
| `brute_force_map(c, e_x, alpha, gm)` | 完整 penalised MAP | **精确** | `O(4^B)`，仅小 `B` 可用 |

注意 `explained(b)` 是 `b^H c` 这个**和**的二次函数，而先验耦合相邻分量，所以
`alpha > 0` 时目标在固定 `phi` 下**并不**可分 —— 可分的只是线性化后的内层问题。

**「启发式」不是免责标签，是被测量的**：
- `test_grid_dp_map_never_over_claims_and_reports_an_attainable_value`：3 个 `alpha` ×
  2 个增益模型 × 6 个连续 seed，断言 `heuristic <= exact + tol`（**从不高估**，实测
  overclaims = 0），且 `penalised_objective(returned_symbols) == reported_value`（**可达**）；
- `test_grid_dp_map_is_genuinely_suboptimal_for_some_draws`：在 `(5,2,6,3)`、`alpha = 0.5`、
  12 个连续未挑选 seed 上，断言**确实存在严格 gap**（实测复增益 6/12、正实 7/12，
  最大 gap 分别 0.52 与 0.76）。这个测试的意义是：如果哪天 `exact=False` 变成了空话，
  测试会失败并提醒重新审视。

`alpha -> 0` 的连续性也被断言：`brute_force_map(alpha=0)` 精确等于
`sweep.value^2 / E_x`（复增益）或 `max_positive_real.value^2 / E_x`（正实增益）；
`alpha = 1e-6, 1e-4` 时 MAP 值被夹在 `[main - 2 alpha B, main]` 之间。
`alpha` 很大时链被「冻结」：`alpha = 1000 * (||c||_1 + 1)` 下 `transition_cost(b) == 0.0`
且 `b` 为常序列。

`grid_dp_map` 还拒绝在主模型上被误用：`alpha = 0` 时抛 `ValueError`
（「use the exact sweep at alpha = 0」），`n_phi < 2` 同样抛错。

**连续时间导数正则项的 `F_s` 尺度**：`prior_alpha.py` 的模块 docstring 明确记录，
上述恒等式只对**未归一化**的差分算子成立；若把差分除以采样间隔 `1/F_s` 以逼近连续时间
导数，会带上自己的 `F_s` 尺度，**不得复用同一个 `alpha` 数值**（见 PROPOSAL.md §5.2）。
本阶段没有实现连续时间版本。

### 2.10 软窗映射 sanity check（§7.5，只做数学检查）

```
A(u) = sum_k u_k A_k = W(u) X S,      W(u) = sum_k u_k P_k
```

实现上**不构造 `N x M` 窗口矩阵、也不堆叠 `L` 个设计矩阵**：`A(u)` 的第 `j` 列就是
`u` 与 `x ⊙ S[:, j]` 的**线性卷积**，长度恰为 `L + M - 1 = N`。

核心断言：`u = e_k` 时 **逐位精确**恢复 `A_k`（与单位向量卷积是纯拷贝，不含算术）。
`soft_window_mapping_check` 实测 `max_abs_diff == 0.0`、`n_bit_exact == n_checked`、
`all_exact is True`，覆盖所有分段配置与所有合法 `k`。测试还用 `np.array_equal`
（不是 `allclose`）独立复核了三件事：

```
A(e_k)                        == sum_j e_k[j] * A_j      （按定义逐项累加）
A(e_k)                        == A_k                      （硬窗口设计矩阵）
A(e_k) b                      == P_k (x ⊙ S b)            （矩阵形式 == 样本嵌入，逐位相等）
```

同时验证 `A(u)` 对 `u` 的线性性（`A(u+v) = A(u)+A(v)`、`A(lam u) = lam A(u)`，容差
`1e-12 * scale`），以及长度校验会对错误的 `N` / `len(u)` 抛 `ValueError`。

**没有实现完整的 W–m MM**，而且这一点被**结构性**守护：
`test_no_soft_window_mm_optimiser_is_implemented` 扫描包与 `validation` 的 `__all__`，
断言不存在名字含 `_mm` / `majoris` / `majoriz` / `alternating` / `optimise_w` /
`optimize_w` / `update_u` 的导出符号。

### 2.11 复数梯度与共轭约定（§10）

**约定**：`<u, v> = u^H v`，即 `b^H c_k = sum_r conj(b_r) c_{k,r} = np.vdot(b, c_k)`。
这一约定在 `model.py` / `profile_likelihood.py` / `validation.py` 的模块 docstring 中显式写明。

对实值 `f(b, b^*)`：

```
grad_{Re b} f = 2 Re(df/db^*),        grad_{Im b} f = 2 Im(df/db^*)
```

`f(u, b) = ||y - g A(u) b||^2`，`r = g A(u) b - y`：

```
df/db^* = g^* A(u)^H r = |g|^2 A(u)^H A(u) b - g^* A(u)^H y
df/du_k = 2 Re{ r^H g A_k b }        （u 为实向量）
```

复方向 `d` 的方向导数为 `d/dt f(b + t d)|_0 = 2 Re( (df/db^*)^H d )`。

三个测试用**中心差分**验证（`eps = 1e-6`，随机单位方向 6 个 + 逐坐标方向）：
`check_wirtinger_gradient` 的报告值、测试内**独立重写**的公式、以及逐坐标实/虚部梯度。
注意这里 `b` 取**任意复向量**而非 QPSK 点，因此每个梯度分量都被真正激励到。
实测违反量 `<= 5.6e-9`，而梯度范数量级为 `1e2`，即相对误差 `~1e-11`；判据取
`1e-6 * scale`（若梯度公式写错，偏差会是 `O(scale)`，相差 6 个数量级）。
中心差分在 `eps = 1e-6` 下的舍入底噪约 `1e-8`，故该判据已贴近可达精度极限。

---

## 3. 测试清单与 §7 要求覆盖对照

| 文件 | 用例数 | 对应任务书条目 |
| --- | --- | --- |
| `test_segmentation.py` | 72 | §7.1 |
| `test_profile_likelihood.py` | 1496 | §7.2、§3 |
| `test_phase_sweep.py` | 1783 | §7.3、§4 |
| `test_exact_ml.py` | 859 | §7.4、§3、§5 |
| `test_gain_models.py` | 1311 | §7.5、§5、§6、§10 |
| **合计** | **5521** | |

### §7.1 Segmentation —— 全部覆盖

`B = 2/3/5/任意 B`（实际覆盖 `B = 1..8`）、等长、非等长、6 种采样频率
（`1e6, 2.5e6, 4e6, 10e6, 40e6, 137e6`）、最后一段较短（`(23e-6, 5e-6, 1e6) -> (5,5,5,5,3)`）
与整除无空末段（`(25e-6, 5e-6, 1e6) -> (5,)*5`）；`S[:,0] == 1`（首段从第 0 个采样开始）、
每列支撑为**连续区间**、`sum q_b == M`；6 种非法输入全部 `raise`；`S` 缓存跨实例共享且只读。
**算法内部无写死的 16 或 20**（AST 扫描 6 个模块）。

### §7.2 Profile likelihood —— 全部覆盖

小规模随机复数数据下，「直接完整记录最小二乘」「解析 `g` 更新」「profile likelihood 块公式」
三条路径一致（实际做了**四条**，含模块的 `min_residual_direct`），复增益与正实增益分别验证。
额外覆盖：批量 `c_k` 与稠密 `A_k^H y` 的一致性、残差分解的精确性、
`gram_matrix` / `gram_diagonal` 的 `k` 无关性。

### §7.3 Phase sweep —— 全部覆盖，且**从未修改 brute-force 参考**

`B = 1..8` 对 `4^B` 穷举：比较最大目标值（归一化偏差 **0.0**，远优于要求的 `1e-9`）、
比较恢复序列的目标值（`|b*^H c| == brute`）、断言 `b*` 属于穷举最优集。
另覆盖：全局相位规范、边界 tie（含 `c = [1, e^{j pi/4}]` 这个有 **8** 个最优解、
跨 2 个 gauge 类的非平凡 tie）、零相关分量、数值稳定性（幅值缩放
`1e-8 / 1e-4 / 1 / 1e4 / 1e8`、事件间隔 `~1e-13`、全退化 `c = ones(9)`）。

> 任务书要求「若不一致先修正数学或实现，不允许修改 brute-force 参考结果」。
> 本阶段 `test_phase_sweep.py` 首跑 84 failed，排查后确认**失败全部源于我自己的测试预期，
> 实现与 brute force 均无误**，因此只改我自己的断言与构造（逐条记录见 §4.4）。
> brute-force 参考代码一行未动。

### §7.4 Full-window exact ML —— 全部覆盖

在小 `(N, M, B)` 上穷举**全部合法窗口 `k`** 与**全部 `4^B` QPSK 序列**、构造稠密 `A_k`、
直接解带约束最小二乘：

- 相同最优目标值（`explained` / `residual`，容差 `1e-9 * scale`）；
- 相同 `k`；
- 非退化唯一最优下相同调制序列（模全局 gauge）；
- 覆盖复增益、正实增益、无噪声（`residual == 0`、`explained == |g|^2 M` 精确）、
  5 个 SNR 档（`-5, 0, 5, 12, 25` dB）、多个 seed、5 种分段配置。

穷举参考的规模被测试**自证**：`n_pairs_evaluated == n_windows * 4^B`
（实测 `B=1: 24`、`B=3: 384`、`B=5: 6144`）。

**复杂度分层**（诚实处理指数爆炸）：`exhaustive_full_record_ml` 是 `O(L * 4^B * N)`，
`B = 8` 时不可用于参数化测试。因此：
- `B = 1..5` × 3 seed × 2 增益模型 × 5 SNR：跑完整穷举 `(k, b)` 参考；
- `B = 6`：单 seed 穷举（4096 序列 × L 窗口），证明一致性可以外推；
- `B = 7, 8`：由 `test_phase_sweep.py` 的**逐窗口** `4^B` 参考覆盖
  （把 `4^B` 用在每个 `k` 上而不是每个 `(k, b)` 对上）。

这样整个 `test_exact_ml.py` 只需 **9.7 s**（修复前因 `B = 8` 全穷举而超时 180 s）。

### §7.5 Soft-window sanity check —— 覆盖，且未实现 W–m MM

见 §2.10。`A(e_k) == A_k` 逐位精确；结构性测试确保没有 MM / alternating / `update_u`
类导出符号泄漏进 Stage 1。

---

## 4. 开发过程中发现并修复的问题（§10：保留失败测试与修复记录）

### 4.1 实现缺陷（4 个真实 bug）

**(1) ★ 最严重：`model.block_correlations` 的共轭方向写反，导致全窗口 ML 结果全面错乱**

- 症状：`exact_ml_full_window` 与 `exhaustive_full_record_ml` **全部不匹配**
  （`k` 命中 0/4，residual 偏差 74.4），且呈现 `k_fast ≈ k_ref + 1` 的 off-by-one 模式。
- 定位：构造已知 `k = 3` 的**无噪声**记录，分别对比稠密 `A_k^H y`：
  单窗口路径 `block_correlations_at` 偏差 `3.7e-17`（正确），
  批量路径 `block_correlations[k]` 偏差 `7.47`（错误），`argmax` 落到 `k = 2`。
- 根因：`np.correlate(a, v, 'valid')[k] = sum_n a[n+k] * conj(v[n])`（numpy 2.4.3 实测确认）。
  代码传入 `conj(x) * mask`，被 `np.correlate` 内部**再取一次共轭**，实际算成
  `sum_n y[n+k] * x[n] * mask[n]`。对 LFM 参考这等价于匹配**时间反转**的参考信号，
  相关峰位置随之偏移。
- 修复：改为传**未共轭**的参考 `np.correlate(y, x * mask, mode="valid")`，并在代码注释中
  写明 `np.correlate` 的共轭语义与「因此参考必须以未共轭形式传入」的原因。
- 验证：复增益/正实增益各 6 个 seed，`k` 命中 **6/6** 且 `k_fast == k_true`，
  residual 偏差降至 `6.4e-14` / `5.3e-14`。
- 回归防护：`test_batched_and_single_block_correlations_match_the_dense_product` 注入已知
  `k_true` 的无噪声脉冲，断言 `argmax` **精确**落在 `k_true`，并对每个 `k` 断言批量路径与
  单窗口路径与稠密 `A_k^H y` 三者一致（`atol = 1e-9`）。

> 这个 bug 只被批量路径（全量扫描）触发，单窗口路径是对的 —— 也就是说，
> **如果不写穷举对照测试，它会一直潜伏下去**，而所有「全窗口精确 ML」的结论都会是错的。
> 这直接印证了任务书 §7.3 / §7.4 穷举验证门槛的必要性，以及「先保证统计模型和数学算法
> 正确，再追求性能」这条最高原则。

**(2) `exact_ml.exact_ml_full_window` 构造 `ExactMLResult` 时漏传 `gain_gauged`**

- 症状：`TypeError: ExactMLResult.__init__() missing 1 required positional argument: 'gain_gauged'`。
- 修复：补 `gain_gauged=best.gauged_gain` 字段传递（复增益下 `g_gauge = g * b_0`，
  正实增益下等于 `gain`）。

**(3) `exact_ml.window_explained_energy` 批量路径的边缘条件在 `ks.size == 0` 时误判**

- 原判定 `if ks.size == L and (ks.size == 0 or ks[0] == 0 and ...)`：当 `ks.size == 0`
  且 `L == 0` 时会进入批量路径并调用 `block_correlations`（在 `L = 0` 下会出错）。
- 修复：改为 `if ks.size > 0 and ks.size == L and ks[0] == 0 and np.all(np.diff(ks) == 1):`。

**(4) `prior_alpha.dp_fixed_phase` 的值表累积吸收了 1 ulp 的分支差异（本阶段最后发现）**

- 症状：`test_dp_fixed_phase_at_alpha_zero_reproduces_the_sweep` 在
  `B4_M16_uneq / seed 20251115` 上失败 —— `dp_fixed_phase(c, phi*, 0)` 返回的符号序列
  在第 3 个分量上是 `1+0j`，而 `recover_symbols(c, phi*)` 给出 `-1j`；更糟的是 DP
  **自报的 value 与它自己返回的符号不自洽**（value 对应 `-1j` 的得分）。
- 定位：打印发现两者的 `scores` 矩阵**逐位相同**、逐行 `argmax` 也相同（`[1,3,3,2]`），
  差异出在**回溯**。该行得分 `[a, -a', -a, a']` 中 `a` 与 `a'` 只差约 1 ulp；而未归一化的
  `value_table[r] = scores[r] + max(value_table[r-1])` 把这个差值加到了量级 `~1.93` 的
  累积值上，累积量的 ulp（`~4.4e-16`）比该差值（`~1.1e-16`）更大，差异被**吸收**，
  `argmax` 于是退回首索引 0。
- 修复：对值表每行做**标准 DP 位移归一化**（减去该行最大值）。行内常数不改变任何
  沿前驱轴的 `argmax`，故数学上完全等价；同时把返回值改为**从返回的符号重新计算**，
  使 `value` 与 `b` 自洽由构造保证而非仅「接近」。
- 验证：`alpha = 0` 恒等式在 **18000** 次随机抽样（`B = 1..8` × 6 个相位）下
  **0 处符号不一致**，`|dp_value - psi_c(phi)| <= 3.55e-15`；
  `alpha in {0, 0.5, 2, 6, 50}` × 4 相位的 **4000** 次穷举对照下最大偏差 **0.0**、
  overclaims **0**，且返回值恒等于返回符号的真实目标值。

### 4.2 名实不符的 API（1 处）

`profile_likelihood.gram_diagonal` 的 docstring 说返回稠密 `A_k^H A_k`，函数名说返回对角，
实际返回的是 **2D 矩阵**。`B = 1` 时因广播侥幸通过断言，`B >= 2` 时 56 个用例失败。

修复：拆成两个函数，各司其职，并把数学写全：
- `gram_matrix(x, seg, n_len, k)` —— 稠密参考，`O(N B^2)`；docstring 写明
  `P_k^H P_k = I_M` 故**与 `k` 无关**、精确对角、`d_r` 在不等长分段下**不必相等**；
- `gram_diagonal(x, seg, n_len, k)` —— 闭式 `O(M)`，等于 `block_energies(x, seg)`，
  不构造任何稠密矩阵；`k` 仅为调用对称性而保留。

`Grep` 确认改名前只有测试引用它，可安全重构。新增
`test_gram_matrix_is_independent_of_the_window_start` 断言该 `k` 无关性。

### 4.3 docstring 中未经验证的数学主张（1 处）

`PhaseSweepResult.inner` 原写「At an exact optimum `inner = value * exp(1j*phi)`」。
预验证脚本发现偏差达 **0.936**；400 次抽样确认 `phi != arg(inner)` 出现 **335/400** 次。
根因见 §2.6：`phi` 是恢复相位而非 `psi_c` 的最大化点。已改写 docstring，列出三条
**经验证精确成立**的关系式，并显式标注 `inner = value * exp(1j*phi)` 仅在
`phi == arg(inner)` 时成立、「**do not rely on it**」。符合 §10「不写未经验证的结论」。

### 4.4 我自己写错的测试预期（8 类，实现均无误）

严格遵守「不允许修改 brute-force 参考结果」，以下**全部只改我自己的断言/构造**：

| # | 错误 | 正确认识 |
| --- | --- | --- |
| 1 | `test_global_phase_rotation_...` 漏了 `qpsk_symbols` fixture 参数 | `NameError`，64 处 |
| 2 | 以为 `B = 1` 时 sweep 值等于分支最大值 | `\|b^H c\| = \|conj(b) c_0\| = \|c_0\|` 对**任意** `b` 成立；分支最大值是**正实增益**的答案。讽刺的是我先把**正确**的测试名 `is_the_modulus` 改成了错的，又改了回来 |
| 3 | 以为 `c = [1, e^{j pi/4}]` 的 tie 有 4 个最优解 | 实际 **8** 个（2 个 gauge 类 × 4 重旋转），我漏算 `(j,j) (j,-1) (-j,-j) (-j,1)` |
| 4 | 在区间循环**外**断言 `atan2(B,A)` 落在区间内 | 该值 `2.031 > pi/2`，断言无意义；驻点检验已由 `test_stationary_point_is_the_interval_maximum` 在 `lo <= psi_0 + 2 pi n <= hi` 时正确处理 |
| 5 | `B = 1` 时置零 1/3 的分量 | `n_zero = max(1, 1//3) = 1` → `c[1:]` 为空 → `exact_phase_sweep` 抛 `ValueError`；补空集分支 |
| 6 | ★ gauge 测试的构造写反 | 原代码两行并存：`c = b_true*M`（**代码对**、注释错）与 `c = conj(b_true)*M`（**代码错**）。我「清理死代码」时删掉了正确的那行。数学上 `c_r = conj(b_r) M` 给出 `b^H c = M sum conj(b_r)^2`，而 QPSK 的 `b^2 in {1,-1}` 不恒为 `B`；正确构造是 `c_r = b_r M` → `b_true^H c = B M`。这也解释了为何当时是 54/64 而非 64/64 失败（`B = 1, 2` 侥幸命中） |
| 7 | 笔误 `0.5 * (0.0, np.pi/4)` | 应为 `0.5 * (0.0 + np.pi/4)`；顺带增强了该测试 |
| 8 | ★ 两处含噪/构造容差不合理 | (a) `atol = 1e-6` 对含噪增益估计不可达，改为 `6 sigma / sqrt(M)` 并另立统计测试（§2.8）；(b) 「并列窗口」用例把两个脉冲放在 `n_extra = 4 < M` 处，**互相重叠**，叠加后不是独立副本，故 `n_tied == 1`。改为 `shift = M`、`n_len = 3M`，两副本不重叠，`k = 0` 与 `k = M` 看到**逐位相同**的数据，`n_tied >= 2` 且解释能量恰为 `M` |

### 4.5 测试基础设施问题

- `exhaustive_full_record_ml` 是 `O(L * 4^B * N)`，参数化到 `B = 8` 导致 `test_exact_ml.py`
  超时（180 s，ExitCode 124）。引入 `SMALL_CONFIGS`（`B = 1..5`）+ `SMALL_SEEDS`（3 个）
  分层后降至 9.7 s（§3）。
- `tests/conftest.py`（既有文件）只把 `ROOT/src` 加入 `sys.path`，而研究包在 `ROOT/research`。
  子目录 `conftest.py` 因此**显式插入 `ROOT`**，保证裸 `pytest` 入口也能运行。
  **既有 `tests/conftest.py` 未被修改。**
- 一次 `SearchReplace` 误删换行导致语法错误、一次参数方向写反导致 partial success，
  均立即修回。
- 测试里曾用 `pulse_design_matrix.__globals__["lfm_reference"](...)` 这种丑陋写法取函数，
  已改为正常 `from ...model import lfm_reference`（13 处）。
- 清理了若干死代码：`rec_y = None` 后又被赋值、未使用的 `trials` 计数器、
  `record_noise = None` 绕圈赋值加无意义断言。

### 4.6 既有环境限制（非本阶段引起，未修改相关文件）

```
FAILED tests/test_research_expp.py::test_contiguous_convex_hull_identity_and_curvature
FAILED tests/test_research_expp.py::test_order_penalty_is_not_zero_on_every_legal_window_mixture
FAILED tests/test_research_expp.py::test_general_sam_projection_and_error_bound
3 failed, 5543 passed in 48.81s
```

原因全部是**导入期环境缺失**，与本阶段代码无关：
- `ModuleNotFoundError: No module named 'resource'` —— `resource` 是 POSIX 专有模块，
  Windows 上不存在；由 `research/expp_diagnostics/window_runner.py:7` 引入；
- `ModuleNotFoundError: No module named 'scipy'` —— 环境未安装 scipy。

`tests/test_research_expp.py` 与 `research/expp_diagnostics/` **均未被修改**
（`git status --short` 只显示 untracked 新文件）。全仓 5543 passed 中的 5521 个来自本阶段
新增套件，其余 22 个来自既有测试。

---

## 5. 已知限制与未解决问题

1. **`exhaustive_full_record_ml` 的指数复杂度**：`O(L * 4^B * N)`，`B >= 7` 不可用于
   参数化测试。目前用「小 `B` 全穷举 + 大 `B` 逐窗口 `4^B`」的分层策略覆盖，
   但**没有**对 `B >= 7` 做过完整 `(k, b)` 联合穷举。
2. **`alpha > 0` 只有启发式求解器**：`grid_dp_map` 实测存在严格 gap（§2.9）。
   精确求解需要 `O(4^B)` 穷举，或一个尚未推导出的、能处理
   「`|b^H c|^2` 是和的二次函数 + 先验耦合相邻项」这一结构的精确算法。
   本阶段**不声称** `alpha > 0` 的全局最优性。
3. **`phi` 与 `arg(inner)` 的区别**：已查明并文档化（§2.6），但「为什么可达目标能严格大于
   `psi_c(phi)`」的几何解释尚未写成证明，目前只有数值证据 + docstring 中的关系式。
4. **Doppler 未实现**：`simulate_record(doppler_hz != 0)` 主动抛 `NotImplementedError`，
   不会静默给出错误结果。属 §9 明确延迟项。
5. **连续时间导数正则项的 `F_s` 尺度**：只做了文档说明（§2.9），未实现、未测试。
6. **scipy 缺失**：本阶段所有代码**刻意不依赖 scipy**（只用 numpy），因此不受影响；
   但既有的 3 个测试在本机无法运行（§4.6）。
7. **`sweep` 在 `B <= 3` 时慢于 brute force**（§2.5 实测比值 0.1–0.5×）：numpy 每次调用的
   固定开销主导。这不是算法问题，但意味着小规模场景下不应无脑使用 sweep。
8. **未做浮点可复现性的跨平台验证**：`bit_exact` 类断言（软窗映射、并列窗口）依赖
   IEEE-754 double 与当前 numpy 的确定性；换 BLAS 后端或平台可能需要放宽到 `atol`。
   目前环境见 §6。

---

## 6. 复现方式：命令、依赖与环境

### 6.1 命令

```powershell
# 仅 Stage 1 新增套件（5521 tests，约 39 s）
python -m pytest tests/joint_w_m_optimization -q --no-header

# 分文件
python -m pytest tests/joint_w_m_optimization/test_segmentation.py       -q   #   72 passed
python -m pytest tests/joint_w_m_optimization/test_profile_likelihood.py -q   # 1496 passed
python -m pytest tests/joint_w_m_optimization/test_phase_sweep.py        -q   # 1783 passed
python -m pytest tests/joint_w_m_optimization/test_exact_ml.py           -q   #  859 passed
python -m pytest tests/joint_w_m_optimization/test_gain_models.py        -q   # 1311 passed

# 全仓（含 3 个既有环境性失败）
python -m pytest -q --no-header                                            # 3 failed, 5543 passed
```

`pyproject.toml`（既有文件，未修改）已配置 `pythonpath = ["src"]`、`testpaths = ["tests"]`。

### 6.2 环境（`validation.environment_snapshot()` 实测输出）

```
python    : 3.12.9 (tags/v3.12.9:fdb8142, Feb  4 2025, 15:27:58) [MSC v.1942 64 bit (AMD64)]
numpy     : 2.4.3
platform  : Windows-10-10.0.19045-SP0
machine   : AMD64
pytest    : 9.2.0（--user 安装）
scipy     : 缺失（本阶段代码不依赖；导致既有 3 个测试无法运行）
```

**本阶段新增代码只依赖 `numpy` 与标准库**，不依赖 scipy。

### 6.3 Seed 清单（全部记录，无事后挑选）

```
SEEDS = 20251114 .. 20251137   （连续 24 个，定义在 tests/joint_w_m_optimization/conftest.py）

seed fixture        : SEEDS[:8]  = 20251114 .. 20251121
SMALL_SEEDS         : (20251114, 20251117, 20251120)      # test_exact_ml.py 的穷举参考
dp_seed             : (20251114, 20251117)                # DP vs 穷举
test_exact_ml.py    : range(20251114, 20251122)           # 高 SNR 端到端（8 个）
                      range(20251114, 20251114 + 300)     # 增益误差统计（300 个）
test_gain_models.py : all_seeds[:6] / all_seeds[:12]      # alpha 先验与启发式 gap
                      20251114..20251123                  # 其余固定单 seed
test_profile_likelihood.py : range(10)                    # window-only 分歧率统计
```

**Seed 选取原则**：全部取连续区间的首段，**没有任何 seed 是在看到结果之后挑选的**。
需要「反例存在性」的地方（窗口内残差 ≠ 完整记录 ML、`alpha > 0` 启发式 gap、
两种增益模型严格不等）一律在**连续 seed 上统计出现频次**并断言 `> 0`，
而不是挑一个好看的 seed。

分段配置（`conftest.BLOCK_CONFIGS`，覆盖 `B = 1..8`）：

```
(7,)                       B = 1，无任何转移
(4, 5)                     B = 2，不等长
(3, 3, 3)                  B = 3，等长
(5, 2, 6, 3)               B = 4，不等长
(2, 2, 2, 2, 2)            B = 5，等长
(6, 1, 4, 2, 5, 3)         B = 6，不等长，含长度 1 的段
(3, 3, 3, 3, 3, 3, 3)      B = 7，等长
(4, 2, 5, 1, 3, 6, 2, 4)   B = 8，不等长，含长度 1 与短末段
```

**刻意不使用 16 或 20**，并由 AST 扫描确保算法模块内部也没有这两个字面量。

---

## 7. 未修改的既有文件（明确声明）

以下文件与目录在本阶段**全程只读**。证据：提交前 `git status --short` 始终只显示 untracked
新文件，而 §1.2 的 10 个 commit 逐个只 `git add` 了确切的新增路径（全程未用 `git add -A`），
因此没有任何既有被跟踪文件进入过暂存区：

- `src/ris_blind_sync/` 下**所有**文件，包括 `simulation.py`、`config.py`、`solver/core.py`
  （任务书 §7：不要修改 `src/ris_blind_sync/` 下任何文件；可只读调用现有信号生成器）；
- 默认 V3 solver 与冻结配置；
- TAES 稿件（`manuscript/`）与 PR #1 相关的一切；
- 既有实验结果目录 `results/`、`sandbox/results/`、所有 checkpoint 与 `.pth` 权重；
- 既有研究文档：`research/EXPP_I_THEORY_AND_CODE_AUDIT.md`、
  `research/EXPP_II_WINDOW_MATRIX_FORMULATION.md`、`research/expp_source_audit.md`、
  `research/w_expp_v2/THEORY.md`、`results/w_expp_v2/REPORT.md`、
  `research/joint_w_m_optimization/PROPOSAL.md`；
- 既有测试：`tests/test_research_expp.py`、`tests/conftest.py`、`pyproject.toml`；
- `Decov_of_unknown_location/` 下的全部 MATLAB 代码；
- `ARCHITECTURE.md`、`README.md`、`QUICKSTART.md`、`TASK_REVIEW.md`、`README_DK_NOTE.md`。

分支层面：未 checkout / 修改 / 合并 `main`、`research/expp-i-ii-window-search` 或任何其他分支；
未创建 PR；未 rebase / cherry-pick / force push；只对
`origin/research/joint-w-m-optimization` 做普通 fast-forward push。

---

## 8. 与 PROPOSAL.md 的对应

本报告实现并验证了 `PROPOSAL.md` 的以下小节。

> 注意下表有两套编号：第一列是 **PROPOSAL.md** 的节号，第二列是**本报告**的节号。
> 同理，正文中标注「任务书 §n」的指的是任务书（Stage 1 任务描述）的节号。

| PROPOSAL.md | 本报告 | 状态 |
| --- | --- | --- |
| §2.1 完整接收记录模型 | §2.2 | 已实现并验证 |
| §2.2 为什么不能把软窗口提取当白噪声模型 | §2.4 | 已用实测分歧率证实 |
| §2.3 完整记录似然 | §2.2, §2.3 | 已实现并验证 |
| §3.1 复增益闭式消元 | §2.2, §2.8 | 已实现并验证 |
| §3.2 全局 QPSK 相位歧义 | §2.7 | 已实现并验证 |
| §6.1–6.2 固定窗口下的精确 QPSK 序列优化 | §2.5, §2.6 | **已实现，穷举验证通过** |
| §6.3 联合窗口与调制的全局 ML | §3（§7.4） | **已实现，穷举验证通过** |
| §6.4 对 alpha 相位先验的处理 | §2.9 | 已实现，`alpha > 0` 仅启发式 |
| §5.1 物理一致的完整记录软窗口模型 | §2.10 | **仅 sanity check**，未做 W–m MM |
| §5.2–5.3 消去复增益后的联合目标 / 精确惩罚命题 | — | 属 §9 延迟项 |
| §7 A/B/C 三类算法方向 | — | 属 §9 延迟项 |

§9 明确延迟的工作（联合 W–m MM、大规模 alternating optimization、大规模 multi-hypothesis、
完整 blind synchronization、Doppler、未知段边界估计、多径/杂波/硬件非理想、新生产 solver、
论文修改）**在本阶段一律未触碰**。
