# Stage 3B-R1.1 — 端到端验证报告 (STAGE3B_R1_1_END_TO_END_REPORT)

**对应路线图** §6(问题 D)、§8(端到端正确性验证)、§9(性能测量)
**数据** `stage3b_r1_1/results/r1_1_benchmark.json`(20 行,含六段时间分解)
**本轮未重跑任何历史 campaign**(§9 明确禁止:Stage 3A 108-cell、Stage 3B 240-record、samplewise 完整 campaign 均未触碰)

---

## 1. 问题 D:`J*` 精确相等但 `U_1` 严格不等的记录级构造

### 1.1 为什么 R1 的构造不够

`stage3b_r1/tie_cases.py::two_identical_pulses` 放两个**相同**脉冲,于是两个并列窗口的相关量逐位相同、`U_1` 也相同。降序搜索因稳定排序先遇到较小 `k`,第二个窗口的界只是**等于** incumbent,严格 `<` 拒绝剪枝——并列被解决了,但**精化分支从未被触发**。手工 `Candidate` 夹具能制造区间重叠,却不是记录,无法证明真实求解器在真实数据上会走到 `CERTIFIED_TIED_MIN_K`。

### 1.2 构造

按 §6.1 允许的顺序,先在相关向量层找数学构造。需要两个向量使 `max_b|b^Hc|²` 相等而 `Σ|c_r|` 不等。

**复增益**(目标 `max_b |b^H c|`):

| | 向量 | `max_b\|b^Hc\|²` | `Σ\|c_r\|` | `U_1 = (Σ\|c\|)²/E_x` | 界是否取等 |
|---|---|---|---|---|---|
| `C_DENSE` | `(3+4j, 4+3j)` | `7²+7² = 98` | `5+5 = 10` | `100/E_x` | **否(松)** |
| `C_TIGHT` | `(7+7j, 0)` | `98` | `√98` | `98/E_x` | **是(紧)** |

`J*` 精确相等(98),`U_1` 严格不等(100 vs 98)。

**正实增益**目标函数不同(`Σ_r max(|Re c_r|,|Im c_r|)`),上表那对在它下面**不并列**(实测 `49/2` vs `32`),因此另配一对:

| | 向量 | `Σ max(\|Re\|,\|Im\|)` | `Σ\|c_r\|` | `U_1` |
|---|---|---|---|---|
| `C_DENSE_PR` | `(7+7j, 0)` | `7` | `√98` | `98/E_x` |
| `C_TIGHT_PR` | `(7, 0)` | `7` | `7` | `49/E_x` |

全部元素是小整数 → binary64 精确可表示 → 并列是**有理数恒等式**,不是容差内的巧合。

### 1.3 嵌入合法记录

取 samplewise `S = I_2`(`B = M = 2`),则 `c_{k,r} = conj(x_r)·y_{k+r}`。**参考波形取 `x = 1`(全 1)而非 LFM chirp,这是刻意的**:`lfm_reference` 的 float64 `cos/sin` 使 `|x_r|²` 为 `1 ± 数 ulp` 而非精确 1,相关量会变成 `|x_r|²·c_r`,两个窗口被**不同的**不精确因子加权,精确并列在能被测试之前就消失了(第一版正是这样失败的,`J*(k_small)=9842495…/20086725…` vs `J*(k_large)=1247684…/25462949…`)。取 `x_r = 1` 后相关量逐位等于 `y_{k+r}`,`E_x = M` 精确成立。`x = 1` 仍是合法的单位模参考(零调频率 LFM);这是 tie-break 单元测试,不从中得出任何性能结论。

### 1.4 构造验证(`verify_tie_record`,全部用精确有理数)

| 量 | 复增益 | 正实增益 |
|---|---|---|
| `L` | 17 | 17 |
| `k_small / k_large` | 4 / 12 | 4 / 12 |
| `j_star_exact` | **49** | **49/2** |
| `u1_at_k_small` | 49.0 | 24.5 |
| `u1_at_k_large` | **50.0** | **49.0** |
| `u1_differs` | ✅ | ✅ |
| `larger_k_has_larger_u1` | ✅ | ✅ |
| `tied_ks` | `(3, 4, 12)` | `(3, 4, 11, 12)` |
| `intended_pair_both_tied` | ✅ | ✅ |

并列窗口数多于 2 是**预期**的:`M=2` 时偏移一个采样的窗口仍能看到一个完整脉冲分量,故 k=3(以及正实增益下的 k=11)也并列。测试断言的是"意图中的两个窗口都在并列集内"且"它们的 `U_1` 不同",而非"恰好只有两个并列"。

### 1.5 三方对照(§6.2)

| | 全窗口 Exact ML | Stage 3A legacy B1 | R1.1 Certified B1 |
|---|---|---|---|
| **复增益** 返回 `k` | **3** | **12 ❌** | **3 ✅** |
| 复增益 `explained` | 49.0000000000 | 49.0000000000 | 49.0000000000 |
| 复增益 状态 / tie set | `n_tied=3` | `legacy_uncertified` | **`CERTIFIED_TIED_MIN_K`**, `tied=(3,4,12)` |
| **正实增益** 返回 `k` | **3** | **11 ❌** | **3 ✅** |
| 正实增益 `explained` | 24.5000000000 | 24.5000000000 | 24.5000000000 |
| 正实增益 状态 / tie set | `n_tied=4` | `legacy_uncertified` | **`CERTIFIED_TIED_MIN_K`**, `tied=(3,4,11,12)` |
| 精化次数 / 类型 | — | — | 复 3 / 正实 4,全部 `exact_enumeration` |
| 求解窗口数 | 17(全部) | 3 / 4 | 3 / 4 |

**这是审计报告 F6 第一次在真实数据上被触发。** Stage 3B 的 240 条随机记录 `n_tied_windows` 全为 1,所以这个缺陷从未显形;Stage 3A 的 108-cell campaign 同理。legacy B1 返回 `k=12`/`k=11` 而非最小并列 `k=3`——它的**目标值仍然最优**(49 / 24.5 与参考一致),但**违反文档化的最小-k tie-break**。这正是 F6 预测的行为:`_finish` 在按 `U_1` 降序排列的已解列表上取 `np.argmax`,而降序搜索先解出 `k=12`。

测试 `test_legacy_b1_breaks_the_smallest_k_rule_on_this_record` **断言这个不一致存在**(`assert leg.k != ref.k`),而不是断言它不存在——这样一旦 legacy 代码被修复,测试会失败并提示更新报告,而不是静默过时。

### 1.6 §6.1 六步逐条核对

| 要求 | 实测 |
|---|---|
| 1. 先访问上界更大的窗口 | ✅ `candidates[0].k == 12`(复增益),即 `k_large` |
| 2. 产生重叠区间 | ✅ 49 < 50,胜者下界无法排除对手 |
| 3. 触发高精度精化 | ✅ `n_refinements` = 3 / 4 |
| 4. 确认数学并列 | ✅ 精确有理数相等(`49 == 49`、`49/2 == 49/2`) |
| 5. 返回最小 k | ✅ `k = 3` |
| 6. 输出 `CERTIFIED_TIED_MIN_K` | ✅ 两种增益模型均是 |

---

## 2. §8.1 端到端穷举对照

`test_certified_bnb_matches_full_window_exact_ml`:5 种分段 × 2 增益 × 3 SNR(−4/4/16 dB),每组合随机记录,与 `exact_ml_scan` 逐记录比较。分段覆盖 `[2,3,2]`、`[3]×4`、`[1]×6`(samplewise)、`[2,2,3,1]`(非等长)、`[4,1,4]`(短尾)。

每条记录断言 6 项:

1. `cert.k == ref.k`;
2. `explained` 一致到 1e−12;
3. `status ∈ {CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K}` 且 `safety_level == "certified_exact"`;
4. 窗口记账自洽:`scored == L`、`solved + pruned == scored`;
5. **独立精确交叉验证**:用 `exact_correlations` 从原始 binary64 `y,x` 算精确相关量,再用 `4^B` 精确穷举得 `J_k^*`,断言返回序列的**精确有理数目标值 == 精确窗口最优**;
6. 每个 `stop` 决策的 margin 严格为正。

第 5 项是最强的:它不比较两个 float64 实现,而是把返回的序列代回**精确算术**验证它确实是该窗口的离散最优。

另在开发期做过一次更大规模的随机对照(4 分段 × 2 增益 × 3 SNR × 3 记录 = 72 条):**状态全部 `CERTIFIED_UNIQUE`,与全窗口 Exact ML 0 处不一致**。

---

## 3. §9 性能测量(小规模 + 生产 smoke)

六段时间分解全部记录:`T_corr + T_bound + T_sort + T_solve + T_refine + T_certify`。

### 3.1 生产几何 smoke(`B=16, M=320, N=3200, L=2881`,3 记录/格)

| 增益 | SNR | 全窗口 Exact ML | legacy B1 | **R1.1 certified** | 求解窗口 | 精化 | 状态 |
|---|---|---|---|---|---|---|---|
| complex | 0 dB | 76.85 ms | 2.85 ms | **6.85 ms** | 1.0 | 0 | `CERTIFIED_UNIQUE` |
| complex | 12 dB | 73.86 ms | 3.01 ms | **6.65 ms** | 1.0 | 0 | `CERTIFIED_UNIQUE` |
| positive_real | 0 dB | 2.22 ms | 2.76 ms | **6.15 ms** | 1.0 | 0 | `CERTIFIED_UNIQUE` |
| positive_real | 12 dB | 2.62 ms | 2.10 ms | **6.14 ms** | 1.0 | 0 | `CERTIFIED_UNIQUE` |

加速比(相对全窗口参考):**复增益 11.1–11.2×**、legacy 24.6–27.0×;**正实增益 0.4×(认证版慢约 2.5 倍)**、legacy 0.8–1.2×。

**必须如实指出的三点**:

1. **认证有代价**:复增益下 certified 6.85 ms vs legacy 2.85 ms,即**认证使 B1 慢约 2.4 倍**,换来的是每个剪枝决定的可审计性与最终候选的独立认证。三者(参考/legacy/certified)必须并列报告,只报最有利的数字违反 §6.5。
2. **正实增益下认证版比参考还慢**(0.4×)。原因与 Stage 3B 的结论一致且更强:正实增益的内层问题是 `O(B)` 闭式解,全窗口扫描只要 2.2 ms,而认证的固定开销(相关误差界 + 区间上界)就有约 6 ms。**§10.2 要求的"正实增益下 B1 更慢"这一负面结果在此成立,不予掩饰。**
3. `refine=0` 说明生产几何下**没有触发精化**:只解出 1 个窗口,不存在需要比较的对手,`CERTIFIED_UNIQUE` 由"所有其他窗口被严格剪枝"直接得到。

### 3.2 小规模(`B ≤ 8`,精确穷举生效)

| 配置 | 增益 | SNR | 参考 | legacy | certified | 求解 | 加速(cert) |
|---|---|---|---|---|---|---|---|
| `B=3 q=(2,3,2)` | complex | −4 | 0.57 ms | 0.47 ms | 1.93 ms | 1.0 | 0.3× |
| `B=4 q=3` | complex | −4 | 0.62 ms | 0.59 ms | 7.97 ms | 2.0 | 0.1× |
| `B=6 samplewise` | complex | −4 | 0.76 ms | 0.58 ms | **102.41 ms** | 2.0 | **0.007×** |
| `B=6 samplewise` | positive_real | −4 | 0.23 ms | 0.21 ms | **287.53 ms** | 7.0 | **0.0008×** |
| `B=4 non-uniform` | complex | 8 dB | 0.66 ms | 0.46 ms | 4.81 ms | 1.0 | 0.1× |

**这些数字必须与其用途一起读**:`B ≤ 8` 时 `certified_bnb_r1_1` 对每个已解窗口执行 `4^B` 次**精确有理数**穷举(`B=6` → 4096 次 `Fraction` 运算),目的是产生 `J_k^*` 的**精确证明**,不是速度。因此 `B=6` 下慢 100–1000 倍是**预期的、设计如此的**。生产规模(`B=16`)不走这条路径(见 §3.1,`refine=0`),所以该开销不影响实际加速比。

把这两组数字混在一张表里会同时高估和低估方法;§6.5 要求分开报告,故分列。

### 3.3 确定性并列记录的开销

| 增益 | 状态 | `k` | tie set | 求解/总窗口 | 精化 | 耗时 |
|---|---|---|---|---|---|---|
| complex | `CERTIFIED_TIED_MIN_K` | 3 | (3,4,12) | 3/17 | 3 | 1.47 ms |
| positive_real | `CERTIFIED_TIED_MIN_K` | 3 | (3,4,11,12) | 4/17 | 4 | 0.99 ms |

---

## 4. §7 边界数值:全部拒绝而非静默认证

| 输入 | 行为 |
|---|---|
| `y` 含 NaN | `CertificationError: y contains NaN or Inf; no certified bound exists` |
| `y` 含 Inf | 同上 |
| `x` 含 NaN | `CertificationError: x contains NaN or Inf; …` |
| `N < M` | `CertificationError: N=3 < M=5: no legal window exists` |
| 空 `y` | `CertificationError: empty input array` |
| `len(x) ≠ M` | `CertificationError: reference length 3 != M=5` |
| **`complex64`(binary32)** | `CertificationError`:误差模型为 binary64 推导,对 24 位尾数**不成立** |
| `E_x ≤ 0`(全零参考) | `CertificationError` |
| 上界溢出到 inf | `CertificationError`(在 `_upper_envelope` 内检查 `isfinite`) |
| 相位扫描返回非 QPSK 符号 | `CertificationError`,拒绝继续而非认证一个不可行 incumbent |
| **全零记录 `y ≡ 0`** | **不是错误**:6 个窗口 `J*` 精确同为 0 → `CERTIFIED_TIED_MIN_K`,`k=0`,`tied_ks` 含全部窗口 |

最后一行值得强调:全零记录是**合法退化输入**,正确处理是识别出"所有窗口精确并列"并按最小 k 返回,而不是抛异常或返回一个未认证的答案。测试 `test_a_zero_record_is_an_all_windows_tie_not_an_error` 固定了这一行为。

`RealInterval` 层面的 9 类拒绝(NaN 端点、反向区间、inf、空求和、形状不匹配、反向项区间、除以含零区间、乘法溢出)见区间算术报告 §3。

---

## 5. §8.2 确定性特殊测试覆盖

| 要求 | 覆盖 |
|---|---|
| 两个相同最优窗口 | `two_identical_pulses`(R1)+ `build_tie_record`(R1.1) |
| 上界相等 | `two_identical_pulses`(相关量逐位相同) |
| **上界不等但真实最优相等** | **`build_tie_record`(§1,本轮新增,两种增益)** |
| 极接近但不相等 | `Fraction` 分离测试:`1/3` vs `1/3 + 1e−30`,float64 相等而有理数不等 |
| 区间无法区分 | `candidate_set_overlap_unresolvable` + `allow_refinement=False` → `UNRESOLVED` |
| 零相关向量 | `degenerate_cases["all_zero"]`;全零记录端到端 |
| 极小 `E_x` | `test_zero_energy_reference_is_refused`(全零参考 → 抛异常) |
| 正负求和抵消 | `(1e16, −1e16, 1)` 及 8 个其他用例 |
| 复增益 | 全部上述 |
| 正实增益 | 全部上述(参数化) |

---

## 6. §8.3 相关量认证

沿用 R1 的 `hp_correlation.verify_correlation_bound`(从原始 binary64 `x,y` 出发的 mpmath oracle),覆盖:多种分段(等长/非等长/短尾/单块/samplewise)、**5 条独立累加路径**、极端动态范围(隔点 ×1e150)、非恒包络参考、极小值(SNR=−120 dB)。`B=160/320` 的窗口子集验证见 R1 认证报告 §1.8。R1.1 未改动该 oracle,只是让 `_upper_envelope` 消费它的输出。
