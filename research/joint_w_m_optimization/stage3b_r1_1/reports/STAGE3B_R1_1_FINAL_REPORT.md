# Stage 3B-R1.1 — 最终报告 (STAGE3B_R1_1_FINAL_REPORT)

**分支** `research/joint-w-m-optimization` · **起始 HEAD** `78c1755a`(与任务书给定值一致,`ls-remote` 核实)
**范围** 仅 R1.1。**未启动** R2/R3/R4/R5/R6 或 Stage 4(§11)。
**测试** **6344 passed**(R1.1 新增 53),零失败 · **新增目录** `research/joint_w_m_optimization/stage3b_r1_1/`

---

## 1. §10 八个问题的直接回答

### 1) R1.1 新 B1 是否真正接入完整求解流程?

**是。** `certified_bnb_r1_1` 是新的独立入口(未覆盖 `stage3b/certified.py` 或 `multihypothesis.py`,两者逐字节未动),§5.2 的十步全部在同一次调用内接通:全窗口相关 → R1 新相关误差界 → 上界外包络 → 合法 QPSK Phase Sweep → incumbent 向内包络 → 严格剪枝 → 候选区间管理 → 精确精化 → 最终认证 → tie-break。六段时间分解(`correlation_s`/`bound_s`/`sort_s`/`exact_solve_s`/`refine_s`/`certify_s`)在每次运行中记录。

**但有一条重要限定**:R1.1 的 `certified_bnb_r1_1` 与 Stage 3B 的 `certified_bnb` 是**两个并存的函数**。Stage 3B 那 240 条已发表记录由旧函数产生,本轮**未回改旧函数**(§5.1 要求保留历史行为与源码 SHA)。因此"Stage 3B 报告中的 certified B1"与"R1.1 的 certified B1"不是同一个算法——这一点必须写进任何后续引用。

### 2) 所有剪枝是否都使用正确的外向上界和内向下界?

**是,且方向经实测验证。**

- 外向:`U_upper ≥ J*` 在 240 个窗口 × 2 增益模型上**零违反**,最紧处 `U_upper/J* = 1.000088`;
- 内向:`J_lower ≤ J*` 同样**零违反**;
- 相关量误差界:R1 重推的 `gamma_{q_r+3}·ΣT_i` 在 12 组配置 × **5 条独立累加路径**上零违反;
- 求和误差:R1.1 的 fsum 区间与 gamma 区间在 9 个抵消/退化用例上均满足 `S_lo ≤ S_exact ≤ S_hi`(mpmath 60 位);
- 剪枝条件:`max_remaining U_upper < J_lower`,**严格小于**;测试断言每个 `stop` 决策的 `margin > 0`。

**修复的两处不健全**:① 相关量界用了实数求和公式套复数乘积(可偏小约 2 倍,推导无效);② 有符号求和的误差项与"和的幅值"成正比而非"各项绝对值之和",在抵消时失效(`(1e16,1,−1e16)` 顺序累加下旧界给出零宽度区间 `[0,0]` 而真值为 1)。

### 3) 最终返回候选是否得到独立认证?

**是。** 结构上只有一个 `best: SolvedCandidate`,剪枝读它的 `j_lower`、返回用它的 `k`,不可能出现"用 B 的下界剪枝却返回 A"。测试 `test_the_incumbent_that_prunes_is_the_candidate_that_is_returned` 从返回记录反向验证:每个 `stop` 决策记录的 `j_lower_at_decision` 与胜者的 `j_lower` **逐位相等**(`rel=0, abs=0`)。

胜者的最优性由 `_certify` 独立判定,输出三态之一并附证据字符串。`UNRESOLVED` 时 `safety_level = "not_certified"`,代码中**不存在**"降级为 float64 选择后仍标 certified"的路径。

### 4) 高精度比较是否真正保留精度?

**是,而且比"高精度"更强——是精确的。** R1 的 `refine_candidates` 把 mpmath 结果转成 `float` 再排序,这是不充分的(两个不同的 50 位值可能舍入到同一 float64;两个相等的 float64 也不能证明数学并列)。

R1.1 改用**精确有理数**:binary64 本身就是二进有理数,`Fraction(float)` 逐位精确;QPSK 是 Gaussian 整数;故 `J_k(b) = |b^H c_k|²/E_x` 是**精确有理数**。两个候选是否数学并列由 `Fraction` 相等判定——**这是证明,不是近似**。精度阶梯、容差、排序稳定性检查全部不再需要。

验证:`fr(0.1) == Fraction(3602879701896397, 2**55)` 且 `!= Fraction(1,10)`;`1/3` 与 `1/3 + 1e−30` 在 float64 下相等而在 `Fraction` 下严格不等。

### 5) 数学并列是否有可靠证明?

**有,在可判定的范围内。** 三条路径,按强度递减:

| 路径 | 适用 | 强度 |
|---|---|---|
| `enumerated_4^B` | `B ≤ 8` | **完全证明**:穷举全部 `4^B` 序列的精确有理数目标值 |
| `tightness_certificate` | 任意 `B`,当所有非零 `conj(b_r)c_r` 同向 | **完全证明**:纯有理数等式 `Im(p·conj q)=0 ∧ Re(p·conj q)>0`,无开方无容差 |
| `upper_bound_only` | 其余 | 仅下界;与对手重叠则 → **`UNRESOLVED`** |

`B > 8` 时拒绝穷举并抛 `MemoryError`,而不是给出部分结果冒充精确最优。§4.3 的警告("不能只对近似最优的 b 算一个精确有理数就认定为窗口最优")由 `j_exact` 与 `j_exact_is_optimum` **两个分离字段**落实。

**顺带澄清一个 Stage 3B/R1 的表述**:用精确算术核对后,相位扫描返回的**序列**在所有被测窗口上都是精确最优的(0 处不最优,`J*` 亏损精确为 0);不精确的只是它**报告的 float64 数值**(可高 1 ulp)。所以正确做法是保留序列、用精确有理数重算目标值——这正是 R1.1 的做法。

### 6) 是否存在 UNRESOLVED 情况?

**本轮所有真实记录都未出现 `UNRESOLVED`**:

- 端到端 5 分段 × 2 增益 × 3 SNR:全部 `CERTIFIED_UNIQUE`;
- 开发期 72 条随机记录:全部 `CERTIFIED_UNIQUE`;
- 生产几何 smoke(`B=16, M=320, L=2881`,0/12 dB × 2 增益):全部 `CERTIFIED_UNIQUE`,`refine=0`;
- 确定性并列记录:`CERTIFIED_TIED_MIN_K`(复:`tied=(3,4,12)`;正实:`tied=(3,4,11,12)`)。

`UNRESOLVED` 分支**仅由逻辑夹具覆盖**(`allow_refinement=False` + 重叠区间)。**这是本轮最大的覆盖缺口之一**:生产几何低 SNR 下会解出数百个窗口,区间重叠概率上升,`UNRESOLVED` 可能真实出现,而该路径未经端到端验证。必须由 R3 测量。

### 7) 与 Exact ML 是否逐记录一致?

**是,在所有已测记录上。**

| 场景 | 记录数 | `k` 一致 | `explained` 一致 |
|---|---|---|---|
| 端到端参数化(5 分段 × 2 增益 × 3 SNR) | 30 | ✅ 全部 | ≤1e−12 |
| 开发期随机对照 | 72 | ✅ 全部 | ≤1e−9 |
| 确定性并列记录 | 2 | ✅ 全部 | 精确(49 / 24.5) |
| 生产几何 smoke | 12 | ✅ 全部(测试内 `assert`) | — |

**并且 legacy B1 在并列记录上不一致**:复增益返回 `k=12`、正实返回 `k=11`,而参考与 R1.1 都返回 `k=3`。这是审计发现 F6 **首次在真实数据上被触发**(Stage 3A 的 108-cell 与 Stage 3B 的 240-record 中 `n_tied_windows` 恒为 1,故从未显形)。注意 legacy 的**目标值仍是最优的**(49 / 24.5),它违反的是**tie-break 约定**,不是最优性。

### 8) 认证开销是多少?

**生产几何(`B=16, M=320, N=3200, L=2881`)**:

| 增益 | 全窗口 Exact ML | legacy B1 | R1.1 certified | 认证代价 | certified 加速 | legacy 加速 |
|---|---|---|---|---|---|---|
| complex | 76.85 / 73.86 ms | 2.85 / 3.01 ms | **6.85 / 6.65 ms** | **≈2.4×** | **11.1–11.2×** | 24.6–27.0× |
| positive_real | 2.22 / 2.62 ms | 2.76 / 2.10 ms | **6.15 / 6.14 ms** | ≈2.2× | **0.4×(更慢)** | 0.8–1.2× |

**小规模(`B ≤ 8`,精确穷举生效)**:certified 比参考慢 3–1000 倍(`B=6` samplewise 正实增益:287.53 ms vs 0.23 ms)。**这是设计使然**——`4^B` 次精确有理数穷举是为了产生证明,不是为了速度;生产规模不走该路径(`refine=0`)。两组数字必须分开读,混在一张表里会同时高估和低估方法。

**一条自我修正**:第一版 `_upper_envelope` 写成 `L` 次 Python 循环调用 fsum 区间,虽同样严格,却使生产复增益认证耗时达 **47.31 ms**、加速比只剩 **1.7×**。改为向量化 gamma 形式(用 `Σ|term|` 缩放)后降到 **6.85 ms / 11.2×**。**严格性不需要 Python 循环,需要的是正确的误差项**——这条已写进代码 docstring。

---

## 2. 四个问题的完成状态

| 问题 | 状态 | 关键结果 |
|---|---|---|
| **A** 有符号求和向内界不充分 | ✅ 完成 | fsum 冷路径 + 向量化 gamma(绝对值项)热路径;9 用例方向验证零违反;旧界失效反例固化 |
| **B** 高精度转 float64 后比较 | ✅ 完成 | 改为**精确有理数**比较;`Fraction` 相等即数学并列的证明;三态输出含 `UNRESOLVED` |
| **C** 新认证模块未接入主求解器 | ✅ 完成 | `certified_bnb_r1_1` 十步全接通;单一 incumbent;六段计时;完整认证记录 |
| **D** 并列精化分支覆盖不足 | ✅ 完成 | 记录级构造 `J*` 精确相等而 `U_1` 严格不等;两种增益均达 `CERTIFIED_TIED_MIN_K`;精化确被触发 |

---

## 3. 遗留与风险(不掩饰)

1. **`_tightness_certificate` 零测试覆盖。** 它是 `B > 8` 时获得精确 `J_k^*` 的**唯一**途径,数学推导已给出,但生产几何 `refine=0`、小规模走穷举,所以**该分支从未被执行过**。这是本轮最需要优先补的测试空白。
2. **`UNRESOLVED` 未经真实数据触发**(见 §1 第 6 问)。
3. **正实增益下认证版比全窗口参考慢 2.5 倍。** 若 SPL 要覆盖正实增益,必须明说 B1 在该模型下**没有计算收益**;Stage 3B 已有同样结论,R1.1 使其更强(认证开销放大了差距)。
4. **`B > 8` 且区间重叠 → `UNRESOLVED` 的频率未知。** 低 SNR 生产几何可能显著。R3 必须测量,否则"认证版可用"这一主张缺乏规模证据。
5. **两套 certified 实现并存**(`stage3b.certified.certified_bnb` 与 `stage3b_r1_1.certified_bnb_r1_1`),语义不同。后续实验必须明确使用哪一个,报告中必须注明。
6. **精确穷举不可扩展到生产规模**,所以"精确认证"在 `B=320` 上只能依赖 `U_upper` 与 tightness 判据,不能依赖穷举。

---

## 4. 隔离确认

| 项 | 状态 |
|---|---|
| 分支 | 全程仅 `research/joint-w-m-optimization` |
| 推送 | 仅 fast-forward;**无 force push / merge / rebase / cherry-pick / PR** |
| `main`、`research/expp-i-ii-window-search`、`refactor/taes-paper-and-cleanup`(TAES)、PR #1 | **未触碰** |
| TAES manuscript / 默认 V3 solver / `src/ris_blind_sync/` | **未修改** |
| Stage 1–3A 历史结果、报告、图表、seed | **逐字节未动** |
| **Stage 3B 历史结果与报告** | **逐字节未动**(含 `stage3b/certified.py` 中旧的 `correlation_error_bound`——它仍在 Stage 3B 代码路径上,新界放在 `stage3b_r1/hp_correlation.py`,理由见 R1 报告 §8 的待裁决项) |
| `stage3b_r1/`(R1 产物) | **未修改**,仅被 import |
| 本轮修改的既有文件 | **0 个**(全部为新增) |
| 新增物位置 | `research/joint_w_m_optimization/stage3b_r1_1/` 与 `tests/joint_w_m_optimization/test_stage3b_r1_1.py` |
| 临时脚本 | 已全部删除 |

---

## 5. 交付清单(§10)

| # | 交付物 | 状态 |
|---|---|---|
| 1 | `STAGE3B_R1_1_INTERVAL_ARITHMETIC_REPORT.md` | ✅ |
| 2 | `STAGE3B_R1_1_CANDIDATE_CERTIFICATION_REPORT.md` | ✅ |
| 3 | `STAGE3B_R1_1_END_TO_END_REPORT.md` | ✅ |
| 4 | `STAGE3B_R1_1_TEST_REPORT.md` | ✅ |
| 5 | `STAGE3B_R1_1_FINAL_REPORT.md` | ✅ 本文件 |
| 6 | 代码 | ✅ `interval_sum.py`、`exact_rational.py`、`certified_bnb.py`、`tie_record.py`、`__init__.py` |
| 7 | 测试 | ✅ 53 项新增,全套 6344 通过 |
| 8 | 基准数据 | ✅ `results/r1_1_benchmark.json`(20 行,六段时间分解) |

---

## 6. 停止声明

按 §11,R1.1 到此**停止**。已运行测试、已检查数学与代码、已 commit、已 push。

**未启动**:R2 文献审查、R3 一般分段实验、R4 LS-EXPP 公平基线、R5 综合审计、R6 Go/No-Go、Stage 4 SPL 论文写作。这些由作者另行安排。

**请作者优先裁决两件事**:

1. **是否把 `stage3b/certified.py` 切换到 R1 的新相关误差界与 R1.1 的区间求和?** 当前两套并存,旧界推导已知不成立但仍被 Stage 3B 代码使用。切换会改变 Stage 3B 源码哈希(其结果溯源已完整记录),不切换则仓库中长期存在一个已知推导无效的界。
2. **`_tightness_certificate` 的测试覆盖**是本轮最大的空白(§3 第 1 项)。是否在 R2 之前先补?它是 `B>8` 时唯一的精确认证途径,而 SPL 的主要实验都在 `B ≥ 16`。
