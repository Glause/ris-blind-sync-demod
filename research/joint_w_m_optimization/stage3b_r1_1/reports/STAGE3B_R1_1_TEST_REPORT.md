# Stage 3B-R1.1 — 测试报告 (STAGE3B_R1_1_TEST_REPORT)

**测试文件** `tests/joint_w_m_optimization/test_stage3b_r1_1.py`(53 项)
**全套** `python -m pytest tests/joint_w_m_optimization -q` → **6344 passed in 68.71s**,零失败
**构成** Stage 1–3A 既有 6215 + Stage 3B 35 + Stage 3B-R1 41 + **R1.1 53**

---

## 1. 分组与数量

| 分组 | 项数 | 覆盖 |
|---|---|---|
| 问题 A:有符号求和区间 | 22 | 9 个抵消/退化用例 × 2 种实现的方向验证 + 紧度支配 + 旧界失效演示 + `RealInterval` 运算与 9 类拒绝 + `gamma` 恒等式 |
| 问题 B:精确有理数 | 6 | binary64→`Fraction` 逐位精确、精确字母表判定、精确目标 == 穷举窗口最优、有理数可分离 float64 不可分离的值、不可行序列被拒、`B>8` 拒绝猜测 |
| 问题 C:端到端认证 | 9 | 5 分段 × 2 增益 × 3 SNR 与全窗口 Exact ML 逐记录一致 + 精确交叉验证;剪枝严格性;incumbent 与返回候选同一 |
| 问题 D:确定性并列 | 4 | 复/正实增益各 2 项:构造验证 + 三方对照 + legacy 缺陷固化 |
| §7 边界数值 | 4 | 非有限/维度不匹配/dtype/零能量/全零记录 |
| §9 成本记账 | 1 | 六段时间分解存在且 `refine_s > 0` |
| 其他(导入与夹具复用) | 7 | — |

---

## 2. 测试设计的三条纪律

### 2.1 断言**方向**,不断言接近程度

所有区间测试的形式是

```python
assert mpf(iv.lo) <= exact <= mpf(iv.hi)
```

其中 `exact` 来自 mpmath 60 位。用 `pytest.approx` 会让一个"很接近但在错误一侧"的包络通过——而那正是唯一要紧的失效模式(向内下界偏高会导致误剪)。

### 2.2 先断言并列存在,再断言并列被如何解决

Stage 3B 的 240 条记录 `n_tied_windows` 全为 1,任何 `if tied: assert ...` 都是空洞通过。R1.1 的每个并列测试先调用 `verify_tie_record`,断言

```python
assert v["intended_pair_both_tied"] is True
assert v["u1_differs"] is True
assert v["larger_k_has_larger_u1"] is True
```

**构造失败会让测试立刻失败**,而不是让后续断言静默通过。

### 2.3 让"已知缺陷"成为被测行为

`test_legacy_b1_breaks_the_smallest_k_rule_on_this_record` 断言的是 `leg.k != ref.k`——即**断言 legacy 实现在此记录上违反最小-k 规则**。这不是把 bug 藏起来,而是把它钉住:若将来有人修了 legacy 代码,该测试会失败并提示更新报告,而不是让一份描述过时缺陷的报告继续留在仓库里。

同理 `test_the_old_result_scaled_bound_is_unsound_under_sequential_cancellation` 断言旧界**在顺序累加下失效**;若某天它不再失效(例如构造被改坏),测试会失败。

---

## 3. 本轮由测试驱动出的两个真实缺陷

| # | 缺陷 | 发现方式 | 处置 |
|---|---|---|---|
| 1 | `_validate` 接受 `complex64`,而整套误差模型是为 binary64 推导的 | `test_unsupported_dtype_is_rejected_rather_than_silently_cast` **失败**(DID NOT RAISE) | 修代码,只接受 `complex128`/`float64`;`float64→complex128` 提升是精确的 |
| 2 | `_upper_envelope` 写成 `L` 次 Python 循环,严格但慢 45 ms | 基准测量(非测试):认证版在生产几何只有 1.7× 加速 | 改为向量化 gamma 形式(用 `Σ\|term\|` 缩放);加速恢复到 11.2× |

第 1 项是**健全性**缺陷(binary32 数据套用 binary64 的界,误差被低估约 `2^29` 倍),第 2 项是**性能**缺陷但会直接影响论文主张的可信度——一个只比参考快 1.7× 的"加速算法"没有发表价值。两者都不是靠读代码发现的。

---

## 4. 覆盖缺口(如实列出)

| 缺口 | 原因 | 影响 |
|---|---|---|
| `UNRESOLVED` 状态**未被真实记录触发** | 仅由逻辑夹具(`allow_refinement=False`)覆盖;所有真实记录都落在 `CERTIFIED_UNIQUE` / `CERTIFIED_TIED_MIN_K` | 该分支的运行时行为未经端到端验证。生产低 SNR(解出数百窗口)时可能触发,需 R3 测量 |
| `tightness_certificate` 路径未被测试触发 | 生产几何 `refine=0`;小规模走穷举路径 | 该判据的数学推导已给出(候选认证报告 §3.1),但**无执行覆盖**。这是一个真实的测试空白 |
| `B > 8` 且区间重叠的情形 | 需要精心构造大 `B` 的重叠场景 | 同上,可能在低 SNR 生产几何出现 |
| 大规模(M=160/320)端到端 | §9 禁止本轮跑大规模实验 | R3 的工作 |
| `float16`/`longdouble` 等其他 dtype | 已显式拒绝 | 无(拒绝即正确行为) |

第 2 项最值得优先补:`_tightness_certificate` 是 `B > 8` 时获得精确 `J_k^*` 的**唯一**途径,它目前完全没有测试覆盖。建议 R2/R3 之前补一个直接针对它的单元测试(用手工构造的同向/非同向相关向量)。

---

## 5. 复现

```powershell
python -m pytest tests/joint_w_m_optimization/test_stage3b_r1_1.py -q     # 53 passed
python -m pytest tests/joint_w_m_optimization -q                          # 6344 passed
```

基准数据由一次性脚本生成并落盘为 `stage3b_r1_1/results/r1_1_benchmark.json`(20 行,含六段时间分解)。种子为字面整数,**不使用 `hash(str)`**——Python 每进程随机化字符串哈希,用它派生种子会让基准不可复现(开发期踩过一次,已改)。
