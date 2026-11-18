# Stage 3B-R1 — 并列最优与 Tie-Break 报告 (STAGE3B_R1_TIE_BREAK_REPORT)

**分支** `research/joint-w-m-optimization` · **起始 HEAD** `a0c04821`
**对应路线图** §2.3(问题 C:确定性并列最优测试)、§5.3.4(Tie-breaking 规则)
**代码** `stage3b_r1/tie_cases.py` · **测试** `tests/joint_w_m_optimization/test_stage3b_r1.py`

---

## 0. 问题:原有测试是**空洞通过**的

Stage 3B samplewise campaign 的 240 条记录中,`n_tied_windows` **全部为 1**——即**没有任何一条记录存在并列最优窗口**。

这意味着任何形如

```python
if tied:
    assert k == min(tied_ks)
```

的测试在这份数据上**永远不会执行断言**,却会报告为"通过"。§2.3 明确禁止这种做法:

> 必须确保测试确实执行并列分支,不能使用 `if tied: assert ...` 但测试输入从未产生 tie 的方式来代替确定性构造。

因此本轮**全部改用手工构造的确定性并列输入**,并且每个构造器都**返回它所制造的并列**,使测试可以先断言"并列确实存在",再断言"并列被正确解决"。

---

## 1. 统一 tie-break 规则(§5.3.4)

| 层面 | 规则 | 实现位置 |
|---|---|---|
| 窗口 `k` 并列 | **最小 `k`** | `certified_bnb`:`tied_smaller_k = (explained == best and k < best_k)`;`certify_winner`:按 `J^L` 选胜者,并列取 `min(k)` |
| QPSK 序列并列 | **固定字母顺序 `(1, j, −1, −j)`,`np.argmax` 取首个最大** | `phase_sweep.recover_symbols`(Stage 1,未改动) |
| 复增益全局旋转 | `b → qb, g → g/q` **视为同一解**;规范 `b_0 = 1` | `phase_sweep.apply_gauge` |
| 正实增益 | **不存在 gauge,禁止任何旋转** | `solve_window` 正实分支:`gain_gauged = gain` |
| 剪枝 | **严格 `<`**;`U_upper == J_lower` 时**不剪枝** | `certified_bnb` |

最后一条是语义要求而非数值保守:`<=` 会剪掉一个上界恰等于 incumbent 的窗口,而该窗口可能正是并列最优(§5.2 已证 (B1) 在无噪声真实窗口处**取等**,所以这种相等是真实可达的,不是理论假想)。

---

## 2. 构造的确定性并列用例

### 2.1 记录级:`two_identical_pulses`

```
y = g · (P_{k1} + P_{k2}) X S b ,  零噪声,  k1 < k2,  两脉冲不重叠
```

两个窗口处的块相关**逐位相同**,故 `J_{k1} = J_{k2}` 且 `U_1(k1) = U_1(k2)` **精确相等**。其余窗口只看到部分脉冲或看不到,目标严格更小,因此并列**恰好发生在这两个窗口之间**。

测试 `test_two_identical_pulses_really_do_tie` 先验证构造本身:

```python
assert expl[k1] == expl[k2]          # 精确相等,不是近似
assert expl.max() == expl[k1]
assert set(np.flatnonzero(expl == expl.max())) == {k1, k2}
```

**这一步是防止空洞测试的护栏**:若将来有人改动几何导致并列消失,测试会先在这里失败,而不是在后面静默通过。

### 2.2 认证逻辑级:受控区间

物理记录无法可靠地产生"区间重叠但值不同"的情形,故直接在 `Candidate` 层构造:

| 构造器 | 区间 | 期望结果 | 检验什么 |
|---|---|---|---|
| `candidate_set_strictly_separated` | k=7:[0.90,0.91], k=2:[0.50,0.60], k=9:[0.40,0.55] | `CERTIFIED_UNIQUE`, k=7, **0 次高精度精化** | 区间能排除时不应浪费高精度运算 |
| `candidate_set_overlap_unresolvable` | k=4:[0.800,0.830], k=1:[0.790,0.845] | 禁用精化时必须 `UNRESOLVED` | **不得用 float64 中心值裁决重叠区间** |
| `candidate_set_bound_order_conflicts_with_k` | **k=9:[0.80,0.99]**, k=2:[0.80,0.93] | 胜者为 **k=2** | **上界降序会先遇到 k=9**;返回"第一个被求解的窗口"的实现会错 |
| `candidate_set_exactly_tied` | k=7:[0.90,0.95], k=3:[0.90,0.95] | 胜者为 **k=3** | 精确并列时取最小 k |

第三个构造器是 §2.2 最担心的场景的**最小可复现形式**:较大的 `k` 携带较大的上界,因此降序搜索先求解它;若实现返回"第一个解出的窗口"而非"最小 k 的最优窗口",就会给出 `k=9`。测试断言 `out.k == 2`。

### 2.3 相位扫描内部并列:`phase_sweep_internal_tie`

`c = (1, 1, 0, 0)`(`B=4`):两个非零分量要求 `b_0 = b_1`(4 种),两个零分量完全自由(各 4 种),故最优集有 **4×4×4 = 64 个成员**。测试断言:

- 重复调用返回**逐位相同**的序列(确定性);
- 返回值等于 `4^B` 穷举的真最大值(正确性);
- 全部 4 个全局 QPSK 旋转的目标值**完全相等**(旋转等价)。

### 2.4 正实增益的并列**不**允许 gauge:`positive_real_tie_no_gauge`

同一个 `c = (1,1,0,0)`,正实模型下 `max_b [Re(b^H c)]_+ = 2`,由 `b_0 = b_1 = 1` 取到。若错误地套用复增益的规范旋转 `b → jb`,则 `Re(b^H c) = 0`——**从最优解变成最差解**。测试直接断言这个反差:

```python
assert np.real(np.vdot(r.symbols, c)) == pytest.approx(2.0)
assert np.real(np.vdot(1j * r.symbols, c)) == pytest.approx(0.0, abs=1e-12)
```

---

## 3. 三方对照结果

`test_all_three_solvers_return_the_smallest_tied_k` 在**同一份确定性并列记录**上运行三种求解器,两种增益模型各一遍:

| 方法 | 复增益返回 `k` | 正实增益返回 `k` | 期望 |
|---|---|---|---|
| Full-window Exact ML(`exact_ml_scan`) | `k1` ✅ | `k1` ✅ | `k1`(最小) |
| Stage 3A 原版 B1(`bound_driven_full_prune`) | 见 §3.1 | 见 §3.1 | — |
| 认证 B1(`certified_bnb`,严格 `<`) | `k1` ✅ | `k1` ✅ | `k1`(最小) |

同时断言 `ref.n_tied_windows >= 2`(并列确实被参考算法检测到)与 `cert.explained ≈ ref.explained`(目标值一致)。

### 3.1 关于 Stage 3A 原版 B1 的处理

按 §2.5,原版实现**保留为历史未认证实现,不做修改**(任何行为改动都会使冻结的 Stage 3A 数值失效)。测试只断言它经 `run_legacy_b1` 包装后带有正确标签:

```python
assert leg.safety_level == "legacy_uncertified"
assert leg.certified is False
assert len(leg.uncertainty_reasons) == 4
```

**它的返回值不参与最小-k 断言**,因为审计报告 F6 已证明其 `_finish` 在并列时按 `U_1` 降序取首个最大值,与全扫描的升序约定不一致——在这个构造中 `U_1(k1) = U_1(k2)`,稳定排序使其仍返回 `k1`,但这属于**巧合而非保证**:一旦两个并列窗口的上界不相等(§2.2 第三个构造器的情形),它就可能返回较大的 `k`。这正是认证版必须显式比较 `k` 的原因。

---

## 4. §2.3 覆盖清单逐条核对

| 要求的并列/退化情形 | 覆盖方式 |
|---|---|
| 两个窗口具有相同 profile likelihood | ✅ `two_identical_pulses`(逐位相同的相关量) |
| 两个窗口的上界排序与 k 顺序不同 | ✅ `candidate_set_bound_order_conflicts_with_k` |
| 一个真实最优窗口的上界恰好等于 incumbent | ✅ `two_identical_pulses`(`U_1(k2) == J_{k1}` 精确成立,配合严格 `<` 测试) |
| 多个窗口具有相同最大目标 | ✅ 同上(恰为 2 个,且测试断言并列集合恰为 `{k1,k2}`) |
| Phase Sweep 内部存在多个 QPSK 并列序列 | ✅ `phase_sweep_internal_tie`(64 个成员) |
| 复增益公共 QPSK 旋转等价 | ✅ 断言 4 个旋转的目标值完全相等 |
| 正实增益不存在 gauge 旋转 | ✅ `positive_real_tie_no_gauge`(旋转使目标从 2 降到 0) |

三方比较(§2.3 要求的 Full-window / Plain B1 / Certified B1)见 §3。

---

## 5. 一个仍然存在的覆盖缺口

`certify_winner` 的 `CERTIFIED_TIED_MIN_K` 分支需要**真实相关量**才能触发高精度精化路径(纯逻辑夹具没有 `all_c`)。当前测试用 `allow_refinement=False` 验证了"重叠区间不由 float64 裁决"这一半,而"精化后判定为数学并列并返回最小 k"这另一半**只在记录级并列构造中间接覆盖**——那里 `U_1` 也相等,稳定排序已保证最小 k 先被求解,可能不触发精化。

**建议 R3 补一个专门的构造**:让两个窗口的 `J*` 数学相等但 `U_1` 严格不等(需要精心设计的非对齐相关向量),以强制进入精化分支并验证 `CERTIFIED_TIED_MIN_K`。本轮未完成,如实记录。

---

## 6. 验收标准(§2.3)

| 标准 | 结论 |
|---|---|
| 最优目标一致 | ✅ 三方 `explained` 一致到 1e−12 |
| 最小 k 规则一致 | ✅ 全扫描与认证 B1 均返回 `k1`;原版 B1 在此构造下也返回 `k1` 但**无保证**(§3.1) |
| QPSK 字母表顺序一致 | ✅ 确定性测试 + 穷举对照 |
| gauge 处理正确 | ✅ 复增益旋转不变;正实增益旋转被证明会破坏最优性 |
| 不存在错误剪枝 | ✅ 严格 `<` 保证上界等于 incumbent 的窗口必被求解;`test_pruning_uses_a_strict_inequality_so_ties_are_not_discarded` 断言 `margin > 0` |
| 测试确实进入并列分支 | ✅ 每个构造器都先断言并列存在(§2.1 的护栏) |
