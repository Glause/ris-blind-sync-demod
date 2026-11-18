# Stage 3B-R1 — 实现报告 (STAGE3B_R1_IMPLEMENTATION_REPORT)

**分支** `research/joint-w-m-optimization` · **起始 HEAD** `a0c04821`(与路线图给定值逐字符相符,已 `ls-remote` 核实)
**范围** 路线图 §十一:**本轮只执行 R1**。R2–R6 与 Stage 4 均未启动。
**新增目录** `research/joint_w_m_optimization/stage3b_r1/` · **测试** `tests/joint_w_m_optimization/`
**测试状态** **6291 passed**(Stage 1–3A 既有 6250 + R1 新增 41),零失败

---

## 1. R1 四个问题的处置总览

| 问题 | 路线图 | 处置 | 报告 |
|---|---|---|---|
| **A** 原始相关量的高精度误差审计 | §2.1 | ✅ 重推复数乘积误差界并替换;独立 HP oracle;12 配置 × 5 累加路径验证 | `STAGE3B_R1_NUMERICAL_CERTIFICATION_REPORT.md` §1 |
| **B** incumbent 下界与最终候选一致性 | §2.2 | ✅ 每候选 `[J^L, J^U]` 区间;胜者由 `J^L` 选出;重叠触发 HP 精化;三态输出含 `UNRESOLVED` | 同上 §3 |
| **C** 确定性并列最优测试 | §2.3 | ✅ 记录级与逻辑级双层构造;先断言并列存在再断言解决方式 | `STAGE3B_R1_TIE_BREAK_REPORT.md` |
| **D** 修复 `model.insertion_matrix` | §2.4 | ✅ 独立 commit 修复;前后哈希记录;调用路径审计;5 项回归测试 | `STAGE3B_R1_BUGFIX_REPORT.md` |
| §2.5 旧版 B1 的处理 | §2.5 | ✅ `legacy.py` 包装,标记 `legacy_uncertified` + 4 条理由;**原实现未改动** | 本报告 §3 |

---

## 2. 新增文件

```
research/joint_w_m_optimization/stage3b_r1/
    __init__.py                        范围声明与模块导览
    hp_correlation.py                  问题 A:HP 相关 oracle + 重推的 v2 误差界 + 旧界(保留用于对比)
    candidate_certification.py         问题 B:Candidate/[J^L,J^U]、HP 相位扫描、certify_winner 三态
    tie_cases.py                       问题 C:确定性并列构造(记录级 + 逻辑级)
    legacy.py                          §2.5:Stage 3A B1 的 legacy/uncertified 包装
    reports/
        STAGE3B_R1_IMPLEMENTATION_REPORT.md          本文件
        STAGE3B_R1_NUMERICAL_CERTIFICATION_REPORT.md
        STAGE3B_R1_TIE_BREAK_REPORT.md
        STAGE3B_R1_BUGFIX_REPORT.md

tests/joint_w_m_optimization/
    test_stage3b_r1.py                 41 项新测试
    test_stage3b.py                    1 项测试按 §2.4 授权修复而反转断言(docstring 记录历史)

research/joint_w_m_optimization/model.py    修复 insertion_matrix(独立 commit)
```

**未新增实验目录**:`results/`、`figures/`、`manifests/` 在 R1 下为空,因为 §11 规定"在完成 R1 之前不开展新的大规模实验"。R1 是纯代码审计、数值认证与缺陷修复轮次。

---

## 3. §2.5 旧版 B1 的处理

`multihypothesis.bound_driven_full_prune` **逐字节未改动**——任何行为改动都会使冻结的 Stage 3A 数值与其源码哈希失效(§1.2)。`legacy.py` 只做包装:

```python
r = run_legacy_b1(y, x, seg, gain_model)
r.safety_level          # -> "legacy_uncertified"
r.certified             # -> False
r.uncertainty_reasons   # -> 4 条具体理由
```

四条理由不是装饰性标签,而是可核查的技术陈述:

1. 停止判据 `upper[k] <= best_value` 比较的是普通 float64;`upper[k]` 是 `U_1(k)` 的舍入值,被剪窗口的真实上界可能超过 incumbent;
2. incumbent 来自批量**连续松弛** `max_φ ψ_c(φ)`,而非经验证可行序列的向内包络;
3. 非严格的 `<=` 会丢弃上界恰等于 incumbent 的窗口,而该窗口可能是并列最优,与文档化的最小-k 规则冲突;
4. `_finish` 在**按 `U_1` 降序**排列的列表上取 `np.argmax`,而全窗口扫描在**升序 `k`** 列表上取;精确并列时二者返回不同窗口。

**约束**:包装器暴露与认证版同名的字段,使同输入配对比较是一行改动;但**不得把它的加速数字称为安全认证结果**。Stage 3B samplewise 报告已按此办理(认证 3.8–106.3× 与未认证 8.7–222.3× 并列报告,从未混用)。

---

## 4. 关键量化结果汇总

| 量 | 值 | 出处 |
|---|---|---|
| `ΣT_i / Σ\|x_i\|\|y_i\|` 实测范围 | **1.563 – 1.986**(对抗构造精确 2.0000) | 认证报告 §1.2 |
| 旧界最坏 `err/bound` | 0.348(随机)/ 0.051(对抗) | 认证报告 §1.5 |
| 新界最坏 `err/bound` | 0.189(随机)/ 0.025(对抗) | 同上 |
| 新界违反数 | **0**(12 配置 × 5 累加路径) | 认证报告 §1.7 |
| `J_lower > J*` 违反数 | **0** / 240 窗口 | 认证报告 §2 |
| `U_upper < J*` 违反数 | **0** / 240 窗口 | 同上 |
| 最紧处 `U_upper / J*` | **1.000088** | 同上 |
| **朴素 float64 目标值 > 真值 `J*` 的窗口比例** | **164/240 = 68%** | 认证报告 §2.1 |
| HP 相位扫描 vs `4^B` 穷举 | 150 例 **0 失配**,最坏相对偏差 **2.5e−51** | 认证报告 §3.3 |
| `exact_phase_sweep.value` 相对 HP 真值 | **−1.000 … 0.000 ulp**(可**高于**真值) | 认证报告 §3.4 |
| `insertion_matrix(14,9,2).sum()` | 修复前 **81** → 修复后 **9** | 缺陷报告 §1 |
| `model.py` SHA-256 | `7e0a54c7…` → `57e285bd…` | 缺陷报告 §3 |

---

## 5. 两处对自身前一轮结论的修正

R1 的工作推翻了 Stage 3B 的两处表述,如实记录:

1. **相关量误差界的推导不成立**(认证报告 §1.4)。Stage 3B 的 `correlation_error_bound` 用 `gamma_{q_r+2}·Σ|x||y|`,把复数乘积当一次舍入。正确形式需要 `ΣT_i`,其值可达前者 2 倍。**旧界未被实测违反**,但"未找到反例"不能替代证明,故替换而非放大系数。
2. **相位扫描偏差的方向说反了**(认证报告 §3.4)。Stage 3B 写"可比真最大值低最多 0.13 ulp";用直接计算 `max_b` 的 HP 扫描重测后,`exact_phase_sweep.value` 在并列族上比真值**高** 1.000 ulp。结论方向因此反转:该值既非可靠下界也非可靠上界,**只能经包络处理**。

两处修正都强化了同一个结论:**不能把 float64 的中间量当作认证量使用**。

---

## 6. R1 未解决 / 遗留事项

| 事项 | 状态 | 建议 |
|---|---|---|
| `J_i^U` 初始取 `U_upper(i)`,较松,可能频繁触发 HP 精化 | 未测量触发频率 | R3/R5 在生产几何下统计精化触发率与成本 |
| `CERTIFIED_TIED_MIN_K` 分支需真实相关量才能进入 | 仅间接覆盖 | R3 补"`J*` 相等但 `U_1` 严格不等"的构造(tie-break 报告 §5) |
| `certified_bnb` 尚未接入 `certify_winner` | **本轮只交付了认证模块与其单元测试,未完成端到端接线** | R2 通过后、R3 实验之前完成接线,否则 R3 跑的仍是 Stage 3B 版剪枝 |
| `B > 8` 无法穷举 `J_k^*` | 由与全窗口扫描一致性间接支撑 | 无法根本解决(`4^320` 物理不可行),属永久范围限制 |
| 溢出/下溢后的语义 | 已分析:三种极端下失效模式均为"少剪枝"或"报错",无一为"多剪枝" | 保持现状,在论文中限定适用范围 |

**第 3 项是本报告最需要作者注意的一条**:R1 交付的是**经认证的最优性判定机制**(`certify_winner`)及其验证,但 `stage3b.certified.certified_bnb` 的主循环仍在用 Stage 3B 的胜者选择逻辑。把两者接起来是一个明确的、小规模的改动,但**必须在 R3 大规模实验之前完成**,否则新实验测的还是旧逻辑。我把它列为遗留而非默默完成,是因为接线会改变 `certified_bnb` 的行为,而 Stage 3B 的 240 条已发表记录是用旧逻辑跑出来的——改动前需要作者确认是否接受"R1 之后的 certified_bnb 与 Stage 3B 报告中的 certified_bnb 行为不同"。

---

## 7. 隔离确认

| 项 | 状态 |
|---|---|
| 分支 | 全程仅 `research/joint-w-m-optimization` |
| 推送方式 | 仅 fast-forward;**无 force push / merge / rebase / cherry-pick / PR** |
| `main`、`research/expp-i-ii-window-search`、`refactor/taes-paper-and-cleanup`(TAES) | **未触碰** |
| TAES manuscript / PR #1 | **未触碰** |
| `src/ris_blind_sync/` 生产代码与默认 V3 solver | **未修改**(仅只读检查 `simulation.py`) |
| Stage 1–3A 报告、结果 JSON、JSONL、图表、seed | **逐字节未动** |
| `stage3b/`(上一轮产物,§九 标注为冻结) | **未修改** |
| 唯一被修改的既有文件 | `model.py`(§2.4 明确授权)+ `tests/test_stage3b.py`(因该授权而必须反转的 1 项断言) |
| Worktree | 按作者本轮指示未使用独立 worktree,在主检出直接工作 |

---

## 8. 停止声明

按 §2.6 与 §10.6,R1 到此**停止**:已运行测试(6291 通过)、已检查代码与数学、已更新报告、已 commit、已 push。**不启动 R2**,等待作者 Review 与明确批准。

请作者优先裁决两件事:

1. **§6 第 3 项**——是否接受 `certified_bnb` 在 R1 之后行为改变(接入 `certify_winner`),从而使 Stage 3B 报告中"certified B1"的含义与新代码不同?若接受,接线应在 R2/R3 之前完成。
2. **旧相关界的处置**——`stage3b/certified.py` 中的 `correlation_error_bound`(旧推导)仍在 Stage 3B 的代码路径上。因 `stage3b/` 已被 §九 标为冻结,本轮未改动它,新界放在 `stage3b_r1/hp_correlation.py`。是否需要在新 commit 中把 `certified.py` 切换到新界(同样会使 Stage 3B 的源码哈希变化,但 Stage 3B 结果的溯源已完整记录)?
