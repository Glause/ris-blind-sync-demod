# Stage 3B-R1 — 缺陷修复报告 (STAGE3B_R1_BUGFIX_REPORT)

**分支** `research/joint-w-m-optimization` · **对应路线图** §2.4(问题 D)、§1.4(历史版本与源码哈希)
**修复对象** `research/joint_w_m_optimization/model.py::insertion_matrix`

---

## 1. 缺陷

```python
p = np.zeros((n_len, m_len), dtype=np.float64)
p[k:k + m_len, np.arange(m_len)] = 1.0        # ← 缺陷
```

文档契约是 `(P_k)_{i,j} = 1` 当且仅当 `i = k + j`。但这里把**一个切片**与**一个整数数组**混用:NumPy 在"单个高级索引 + 切片"的情形下取二者的**叉积**,于是整个 `m_len × m_len` 方块被填 1,而不是 `m_len` 个配对的对角元素。

### 实测证据(`n_len=14, m_len=9, k=2`)

| 量 | 修复前实测 | 应为 |
|---|---|---|
| `P.sum()` | **81.0** | 9 |
| `P[2:11, :]` | 全 1 的 9×9 方块 | 9×9 单位阵 |
| `P @ arange(9)` | 窗口内每行都是 `36`(=0+1+…+8) | `[0,1,2,…,8]` |
| `max\|P − P_correct\|` | **1.0** | 0 |
| `P^H P` | ≠ `I_M` | `I_M` |

窗口外的行仍全为 0——这正是该缺陷隐蔽的原因:形状对、稀疏结构看起来对、窗口定位也对,只有窗口**内部**的值全错。

---

## 2. 修复

```python
idx = np.arange(m_len)
p[k + idx, idx] = 1.0
```

**两个同形高级索引逐元素配对**,恰好实现 `i = k + j`。同时补了一个此前缺失的守卫:

```python
if m_len < 1:
    raise ValueError("m_len must be at least 1")
```

原实现在 `m_len = 0` 时会静默返回一个空矩阵而非报错;`k` 的范围检查原本就有,保留不变。

修复后实测:`P.sum() == m_len`、`P^H P == I_M`(精确)、`P^H y == y[k:k+M]`(精确,`atol=0`)、`P @ np.diag(x) @ S == pulse_design_matrix(x, seg, N, k)`(`atol=1e-15`)。

---

## 3. 源码哈希(§1.4 要求保存修复前后)

| | SHA-256 |
|---|---|
| **修复前** `model.py` | `7e0a54c70d297cf811ee20573d8ba9c93aa9471b2d6fe6de7a435ad4870269bd` |
| **修复后** `model.py` | `57e285bda1b4db4fe16e4586bc7a44ae91cece0bbee7fac4c661169544e8ce6f` |

修复前的哈希**与冻结的 `stage3a_results.json` 中 `source_files_sha256["research/joint_w_m_optimization/model.py"]` 一致**。因此:

> **所有 Stage 1–3A 的已发表实验使用的都是修复前的 `model.py`(哈希 `7e0a54c7…`)。任何在 R1 之后重跑这些实验的尝试都会得到不同的源码哈希,这是预期的,不代表历史结果不可复现——历史结果对应的是历史 commit。**

修复在**独立的新 commit** 中完成,原始 commit 与其 SHA 完整保留(§1.4 第 1、2 项)。未使用 rebase、未改写历史。

---

## 4. 调用路径审计(§2.4 第 4 项)

`git grep -n "insertion_matrix" -- "*.py" "*.md"` 的全部命中:

| 位置 | 性质 | 是否真实调用 |
|---|---|---|
| `model.py:59` | `__all__` 导出项 | — |
| `model.py:95` | 函数定义本身 | — |
| `STAGE1_REPORT.md:126` | 文档表格中写作 `insertion_matrix(seg)` | **否**——签名与真实定义 `(n_len, m_len, k)` 不符,说明它从来不是可执行代码,只是叙述 |
| `stage3b/audit_algebra.py` | 我在 Stage 3B 写的**正确**重实现 `insertion_matrix_dense`,以及固化缺陷证据的 `insertion_matrix_reference_bug()` | 否(不调用被修复的函数) |
| `stage3b/reports/*.md` | 缺陷的文字记录 | — |
| `tests/.../test_stage3b.py` | 断言缺陷存在的测试(本轮已更新) | 是(测试用途) |

**结论:生产代码与研究代码中零个真实调用者。** 所有稠密参照路径(`gram_matrix`、`block_quadratic_form`、`min_residual_direct`、`residual_decomposition`、`check_profile_consistency`、`exhaustive_full_record_ml`)一律走 `pulse_design_matrix`,而后者已由 `correlation_definitions` 审计与手算 `P_k X S` 核对一致到 1e−12 以内。

**因此 Stage 1–3A 的任何已发表数值结果都不受此缺陷影响。**

---

## 5. 与 `pulse_design_matrix` 的一致性(§2.4 第 5 项)

`test_insertion_matrix_agrees_with_pulse_design_matrix` 在非等长分段 `[3,5,2,4]` 上、`k ∈ {0, 4, N−M}` 三处断言:

```python
P @ np.diag(x) @ S  ==  pulse_design_matrix(x, seg, N, k)      # atol = 1e-15
```

两条构造路径独立:左边显式组装 `P_k X S`,右边用 `embed_window_rows(x[:,None] * S, N, k)` 直接把 `X S` 平移到偏移 `k`。二者一致说明修复后的 `P_k` 与整个代码库实际使用的设计矩阵语义相同。

---

## 6. 新增回归测试(§2.4 第 3 项)

| 测试 | 捕获的回归 |
|---|---|
| `test_insertion_matrix_now_matches_its_definition`(5 组参数化,含 `m_len == n_len` 与 `m_len == 1` 的边界) | 恰好 `M` 个 1、全在对角、对角外全 0 |
| `test_insertion_matrix_extracts_and_is_an_isometry` | `P^H y == y[k:k+M]` 且 `P^H P == I_M`——代数真正依赖的两条性质 |
| `test_insertion_matrix_agrees_with_pulse_design_matrix` | 与代码库其余部分语义一致 |
| `test_insertion_matrix_rejects_illegal_arguments` | `M > N`、`k` 越界、`M = 0` 均抛 `ValueError` |
| `test_the_stage1_insertion_matrix_defect_was_repaired_in_r1`(在 `test_stage3b.py` 中,由原测试改写) | 修复被回退时失败 |

**关于被改写的那个测试**:Stage 3B 原有 `test_the_stage1_insertion_matrix_defect_is_documented` 断言"缺陷仍然存在"(当时不修复是为了保护冻结哈希)。§2.4 授权修复后,该断言必然反转。改写为 `test_the_stage1_insertion_matrix_defect_was_repaired_in_r1`,docstring 中完整记录了这段历史与两个 commit 的关系,并额外断言冻结的 `stage3b/audit_algebra.insertion_matrix_reference_bug()` 现在返回 `ok=False`——即"审计函数报告缺陷已消失"本身成为被测行为,使回退无法静默发生。

---

## 7. 未做的事(§2.4 第 6、7 项)

- **未修改任何历史实验结果**:`stage3a_results.json`、`stage3a_records.jsonl.gz`、`stage2_oracle_results.json`、Stage 1–3A 报告与图表全部逐字节未动。
- **未修改生产 solver**:`src/ris_blind_sync/` 整个目录零改动(本轮只读检查过 `simulation.py`)。
- **未修改 `stage3b/`**:`audit_algebra.py` 中的 `insertion_matrix_dense` 保留为独立正确实现,不因 `model.py` 已修而删除——它是那段审计记录的组成部分,且 `correlation_definitions` 仍用它作为稠密参照。

---

## 8. 一个方法论备注

这个缺陷是**由审计工具自身的失败暴露的**:Stage 3B 的 `correlation_definitions` 用 `insertion_matrix` 构造 `c_k` 的稠密参照,结果 16/16 项"失败",偏差量级 1.0(而非 1e−16)。追查后确认失败的是**参照式**,被测的四条路径全部正确。

两点教训,已固化到流程里:

1. **审计工具本身也需要被验证。** 一个错误的 oracle 会制造出看起来非常可信的假阳性。`correlation_definitions` 现在同时断言 `pulse_design_matrix_equals_Pk_X_S`,使参照式与库实现互相校验,而不是单方面信任参照式。
2. **"数量级"是第一道筛子。** 1e−16 是舍入,1.0 是逻辑错误。二者混在同一个"失败"计数里会让人误判问题性质。
