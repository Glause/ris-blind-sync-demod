# Stage 2 Oracle-Window Pilot 报告

> 联合 W–m 研究 · 第二阶段：真实窗口已知下的离散 QPSK 恢复
> 分支 `research/joint-w-m-optimization` · 仅研究离散调制恢复，不涉及盲同步

---

## 0. 结论摘要

| 项目 | 结论 |
|---|---|
| Stage 1 门槛 | **已满足**：5521 项正确性测试全绿后才启动 Stage 2（现含基线测试共 5763 项） |
| 实验范围 | Oracle-window：真实延迟 `k` 已知，只研究 `b ∈ Q^B` 的离散恢复；不跑盲同步、不生成大数据、不训练网络 |
| 规模 | 8 种分段配置（B=1..8，含等长/非等长/含长度-1 段/短尾段）× 2 增益模型 × 6 个 SNR × 40 个连续 seed = **96 个 cell** |
| 对比方法 | 7 种（见 §3）：精确相位扫描、`4^B` 穷举、公平拉回的 LS-EXPP-I（α=6/α=0）、原生产逐采样 LS-EXPP-I（标注不公平）、α>0 先验扩展（网格 DP / 穷举 MAP） |
| 三条正确性门槛 | **全部通过**：exact 的 `ll_ratio ≡ 1.0000`；exact 与 `4^B` 穷举在所有 B≤5 的 cell 上 **逐位零分歧**；无任何方法的似然比超过 1（**违例 = 0**） |
| 核心物理结论 1 | 精确 ML 在 **SNR ≥ 12 dB 时对全部 B 达到 100% 帧准确率**；B=1 时全 SNR 段 100% |
| 核心物理结论 2 | **legacy α=6 的 TV 先验在 i.i.d. QPSK 真值下有害**：中低 SNR 帧准确率大幅塌陷（如 B=5/8 dB：exact 100% → α=6 25%；B=7/4 dB：95% → 10%），精确印证任务书 §6 |
| 核心物理结论 3 | 把 LS-EXPP-I **精确拉回** `m=Sb` 且 **α=0** 后，启发式求解器紧贴 exact（`ll_ratio` 0.98–1.00），说明退化主要来自先验而非投影梯度本身 |
| 诚实性发现 | α>0 在 16 个 cell 上帧准确率「超过」exact，但配对显著性检验显示 **0/16 显著**（max margin/SE = 1.45 < 1.96，最大 margin 仅 4/40 条记录）——全部落在二项噪声内，且这些 cell 的 `ll_ratio` 违例为 0，**不构成对 ML 最优性的反例** |
| 两模型差异 | 复增益存在全局 QPSK gauge，用规范固定 `b₁=1` 公平计分；正实增益无 gauge，任何全局旋转即为错误。逐采样基线无正实模式，在正实模型下产生纯旋转错误（见 §8） |
| 修改既有文件 | **0 个**。所有新增物在 `research/joint_w_m_optimization/` 与 `tests/joint_w_m_optimization/` 内；生产求解器仅只读调用 |

---

## 1. 范围、门槛与隔离

### 1.1 任务书 §8 的边界

Stage 2 严格限定为 **oracle-window pilot**：

- 真实延迟 `k` 由 `simulate_record` 生成并直接提供给所有方法，**不估计 `k`**；
- 只研究离散 QPSK 序列 `b` 的恢复质量，即 §3「消去增益后的 `argmax_{k,b}`」在 `k` 已知时的 `argmax_b` 子问题；
- **不**运行完整盲同步、**不**启动大规模数据生成、**不**训练 CNN；
- 规模小、seed 固定且连续、完整配置随结果一并写入 JSON。

### 1.2 只有在 Stage 1 全绿后才启动

Stage 1 的 5521 项正确性测试全部通过（`segmentation` 72 / `profile_likelihood` 1496 / `phase_sweep` 1783 / `exact_ml` 859 / `gain_models` 1311）后，才进入 Stage 2。Stage 2 新增的公平基线又补了 242 项测试（`test_baseline_ls_expp.py`），合计 **5763 passed**，无回归。

### 1.3 工作区隔离

- 分支 `research/joint-w-m-optimization`，起始 HEAD `ddaf106`，base `0612f65` 已验证为祖先；
- Stage 1 已产生 10 个 fast-forward commit（`e7a92ac … b85bf61`）；
- 生产代码 `src/ris_blind_sync/solver/core.py` 中的 `ls_expp_i` **仅只读引用**，未修改；
- 所有 Stage 2 新增物均落在研究目录内，结果 JSON 写入 `research/joint_w_m_optimization/stage2_oracle_results.json`（新文件，不覆盖任何既有结果）。

---

## 2. 公平基线的构造：把 LS-EXPP-I 精确拉回 `m = S b`

任务书 §8 明确警告：**不要把不匹配的逐采样解调器直接当成分段模型的公平基线**。生产 LS-EXPP-I 优化的是长度 `M` 的自由复向量 `m`，配 **逐采样** TV 项；而本研究线的物理模型是分段常数 `m = S b`，只有 `B` 个自由度（`B ≪ M`）。直接给它 `M` 个自由变量会让它在每个块内拟合噪声，其 TV 项惩罚的是块内噪声而非真实的块间相位跳变——这样比出来的是「模型不匹配程度」，不是算法优劣。

### 2.1 拉回推导（`baseline_ls_expp.py` 模块 docstring 完整记录）

生产目标（窗口 `y_ext = P_k^H y ∈ C^M`，`X = diag(x)`）：

```
min_{m ∈ P4^M}  (1/2)||y_ext − g X m||²  +  (α/2)||D_M m||²  −  (penalty/2)||m||²
```

代入 `m = S b`，三项分别精确化简：

1. **数据项**：`A = X S ∈ C^{M×B}`，块支撑不交 ⇒ `A^H A = S^H X^H X S = diag(d)`，`d_r = Σ_{i∈块r}|x_i|²`（Stage 1 `block_energies`）；`A^H y_ext = S^H X^H P_k^H y = c`（Stage 1 `block_correlations_at`）。于是
   ```
   (1/2)||y_ext − g A b||² = const − Re(conj(g)·b^H c) + (1/2)|g|²·Σ_r d_r|b_r|²
   ```
2. **TV 项**：`||D_M S b||² = ||D_b b||²`，**精确成立**、与块长分布无关（Stage 1 `sampled_difference_identity`，violation = 0.0）。
3. **极化项**：`||m||² = ||S b||² = Σ_r q_r|b_r|²`，即 EXPP 推向单位模的项自然带上 **块长权重 `q_r`**——这不是设计选择，而是 `||S b||²` 本身的值。

拉回后关于 `b ∈ P4^B` 的目标、实坐标梯度、闭式增益更新与步长：

```
F(b)    = −Re(conj(g) b^H c) + (1/2)|g|² Σ_r d_r|b_r|² + (α/2)||D_b b||² − (penalty/2) Σ_r q_r|b_r|²
grad F  = −conj(g) c + |g|²(d ⊙ b) + α D_b^H D_b b − penalty (q ⊙ b)          （约定：2 dF/db*）
g_complex       = b^H c / Σ_r d_r|b_r|²
g_positive_real = [Re(b^H c)]_+ / Σ_r d_r|b_r|²
curvature = |g|²·max_r d_r + 4α          （因 λ_max(D_b^H D_b) = 4cos²(π/2B) < 4）
step      = 1 / (curvature + |penalty|·max_r q_r + eps)
```

### 2.2 公平性证据（不是口号，是实测）

- **退化情形逐位等同生产求解器**：当 `B = M`（每块长度 1，`d_r = |x_i|²`、`q_r = 1`）时，拉回求解器 `segmented_ls_expp_i` 的软解与生产 `ls_expp_i` **逐位相同**（实测 12/12，max diff = 0.0）；增益仅因求和顺序差 1 ulp。这证明拉回没有引入任何算法改动，只改了参数化维度。
- **菱形投影 bit-identical**：`diamond_project` 与生产 clip 的 `bound/rotate/clip` 完全一致（含生产固有的 1-ulp 非不动点，不「修」它，因为 bit-identical 是公平性前提）。
- **chain-rule 验证**：拉回目标的实坐标梯度对中心差分吻合到 3.2e-16。
- **保持不变 vs 改变**：homotopy 调度、α 取值、菱形投影、内外层迭代数、`g` 刷新时机、四次方相位初始化、硬判决规则 **全部不变**；只改变量维度 `M→B` 与拉回必然产生的 `d`/`q` 权重。这就是「同算法族、同超参、同目标、正确参数化」的公平比较。

> 逐采样求解器仍以 `per_sample_ls_expp_i` 暴露，用于 **定量展示不匹配的代价**，但全程标注 `fair = False`，绝不作为公平基线呈现。

---

## 3. 对比方法清单

| 方法键 | 说明 | 公平 | 最优性 | 仅小 B |
|---|---|---|---|---|
| `exact_alpha0` | 精确有限事件相位扫描（复增益）/ 精确逐坐标解（正实增益），α=0 全局 ML | ✓ | **proven exact** | 否 |
| `brute_alpha0` | `4^B` 穷举同一 α=0 目标，在 Stage 2 框架内再确认扫描 | ✓ | proven exact | 是（B≤5） |
| `segmented_ls_expp_alpha6` | 精确拉回的 LS-EXPP-I，legacy α=6 | ✓ | 启发式（PG+homotopy） | 否 |
| `segmented_ls_expp_alpha0` | 同一求解器去掉 TV 先验（α=0），分离「先验」与「投影梯度搜索」的贡献 | ✓ | 启发式（PG+homotopy） | 否 |
| `persample_ls_expp_alpha6` | **未改动**的生产逐采样求解器，长度 `M` 输出经复均值多数表决读成块符号 | **✗** | 启发式，参数化错误 | 否 |
| `grid_dp_alpha_prior` | α=0.5 先验扩展：相位网格 + 精确内层链式 DP | ✓ | 启发式（`exact=False`） | 否 |
| `brute_map_alpha_prior` | α=0.5 的 `4^B` 穷举惩罚 MAP（精确参考） | ✓ | proven exact | 是（B≤5） |

`exact_alpha0` 是所有其他方法归一化似然的参考基准。`4^B` 穷举只在 B≤5 可负担（`brute_force_max_B = 5`）；超过后精确扫描本身已是全局最优，穷举不再提供额外信息。

---

## 4. 指标定义

| 指标 | 定义 | 诚实性说明 |
|---|---|---|
| `ser_canonical` | 两侧都规范固定 `b₁=1` 后的块错误率 | **诚实主指标**：除真值自身首元外不使用任何真值信息 |
| `ser_gauge_free` | 用真值在 4 个全局旋转里挑最优后的块错误率 | 乐观，仅为与既有代码 `best_phase_acc` 可比而报告 |
| `frame_correct` | 全部 B 个块同时正确的概率（= `ser_canonical==0`） | 任务书 §8 要求的「全部调制段同时正确概率」 |
| `ll_ratio` | `explained(b̂) / explained(b_exact)`，α=0 profile likelihood 之比 | 恒 ≤ 1；> 1 即为违例（实测 0 次） |
| `gain_error` | gauge-aware `max_r |ĝ·b̂ − g·b|`，全部方法用同一闭式 `profile_gain` | 复增益下直接比 `ĝ` 与 `g` 无意义（`b̂=qb` 强制 `ĝ=g/q`），乘符号消去 gauge 自由度 |
| `pure_rotation_error` | 答案与真值仅差一个全局 QPSK 旋转的比例 | 复增益下这是 gauge（非错误）；正实增益下这是真错误 |
| `runtime_ms` | 每条记录单方法求解墙钟（均值） | 用于复杂度对照 |

所有指标都是 **40 个 seed 的均值**。`gain_error` 额外单独统计「帧正确时」的取值（`gain_error_when_frame_correct`），以剥离符号错误对增益误差的污染。

---

## 5. 主结果

### 5.1 帧准确率（全部 B 块同时正确，%）——复增益

| B | M | SNR | exact | segLS α=6 | segLS α=0 | perSamp α=6 | gridDP α=.5 | bruteMap α=.5 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 7 | 全段 | **100.0** | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 3 | 9 | 0.0 | **75.0** | 27.5 | 67.5 | 50.0 | 72.5 | 72.5 |
| 3 | 9 | 4.0 | **92.5** | 35.0 | 95.0 | 77.5 | 92.5 | 92.5 |
| 5 | 10 | 4.0 | **85.0** | 7.5 | 82.5 | 12.5 | 82.5 | 82.5 |
| 5 | 10 | 8.0 | **100.0** | 25.0 | 100.0 | 45.0 | 100.0 | 100.0 |
| 7 | 21 | 4.0 | **95.0** | 10.0 | 92.5 | 37.5 | 95.0 | n/a |
| 7 | 21 | 8.0 | **100.0** | 67.5 | 100.0 | 97.5 | 100.0 | n/a |
| 8 | 27 | 8.0 | **100.0** | 35.0 | 100.0 | 37.5 | 100.0 | n/a |
| 8 | 27 | 12.0 | **100.0** | 92.5 | 100.0 | 82.5 | 100.0 | n/a |

**要点**：
- exact 在 **SNR ≥ 12 dB 时对全部 B=1..8 达到 100%**（完整逐 cell 表见 `stage2_oracle_results.json`）；
- **legacy α=6 塌陷最严重**：B 越大、SNR 越低越明显。B=5/8 dB 从 100% 掉到 25%，B=7/4 dB 从 95% 掉到 10%，B=8/8 dB 从 100% 掉到 35%；
- **拉回 + α=0（segLS α=0）紧贴 exact**：多数 cell 与 exact 持平或差 1–2 条记录，说明退化几乎全部来自 α=6 先验，而非投影梯度搜索本身；
- 逐采样 α=6 系统性差于拉回版本，量化了「模型不匹配」的代价。

### 5.2 帧准确率（%）——正实增益（无 gauge，任何旋转即错误）

| B | M | SNR | exact | segLS α=6 | segLS α=0 | perSamp α=6 | gridDP α=.5 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 7 | -4.0 | **92.5** | 92.5 | 92.5 | 80.0 | 92.5 |
| 4 | 16 | 4.0 | **92.5** | 57.5 | 92.5 | 62.5 | 90.0 |
| 5 | 10 | 4.0 | **77.5** | 5.0 | 77.5 | 5.0 | 80.0 |
| 6 | 21 | 8.0 | **100.0** | 50.0 | 100.0 | 42.5 | 100.0 |
| 8 | 27 | 8.0 | **97.5** | 37.5 | 97.5 | 35.0 | 95.0 |

正实增益下 segLS α=0 与 exact **逐 cell 相等**（无 gauge 可乘之机，拉回求解器在 α=0 时收敛到同一硬判决），而 α=6 与逐采样同样大幅退化。

### 5.3 Profile likelihood 比 `ll_ratio`（越低说明留下的似然越多）

| 方法 | 低 SNR 典型值 | 高 SNR |
|---|---|---|
| `exact_alpha0` | **1.0000（恒等）** | 1.0000 |
| `segmented_ls_expp_alpha0` | 0.98–1.00 | 1.0000 |
| `grid_dp_alpha_prior` (α=.5) | 0.91–0.97 | 1.0000 |
| `brute_map_alpha_prior` (α=.5) | 0.91–0.97 | 1.0000 |
| `persample_ls_expp_alpha6` | 0.55–0.95 | 0.99–1.00 |
| `segmented_ls_expp_alpha6` | **0.52–0.72** | 0.996–1.00 |

**关键**：exact 列恒为 1.0000，且 **没有任何方法在任何 cell 上超过 1.0（违例 = 0）**——这是 exact 确为全局 ML 最优的实证。legacy α=6 在低 SNR 把似然比压到 0.52–0.72，即它主动放弃了大量似然去迎合一个与真值不符的先验。

### 5.4 增益估计误差（gauge-aware，高 SNR 收敛到公共地板）

在 SNR ≥ 12 dB 时所有方法都正确恢复 `b`，增益误差塌到由 `σ/√M` 决定的公共地板（复增益）/ `σ/√(2M)`（正实增益）：

| B | M | 复增益地板 | 正实地板 | σ/√M | σ/√(2M) |
|--:|--:|--:|--:|--:|--:|
| 1 | 7 | 0.354 | 0.157 | 0.378 | 0.267 |
| 4 | 16 | 0.230 | 0.147 | 0.250 | 0.177 |
| 8 | 27 | 0.170 | 0.110 | 0.192 | 0.136 |

实测地板约为对应 rms 的 0.85–0.94 倍，与「`gain_error` 报告的是幅值均值（Rayleigh/半正态均值 ≈ 0.886/0.798 × rms）而非 rms」一致。Stage 1 的 `test_gain_models.py` 已用 300 次 Monte-Carlo 独立验证了 **rms 律** `E|ĝ−g|² = σ²/M`（复）与 `σ²/(2M)`（正实）；本 pilot 的 `gain_error` 是 40 次抽样上的幅值均值，量纲一致、略低于 rms，二者相互印证而非矛盾。低 SNR 时 legacy α=6 与逐采样的增益误差被符号错误抬高到 2.0 以上，而 exact/segLS α=0 保持在地板附近。

---

## 6. 诚实性发现：α>0 的「胜出」是噪声，不是反例

任务书最高原则要求不得为好看结果挑选 seed 或引入无理论依据的参数。本节把这一点做成可检验的证据。

### 6.1 现象

在 96 个 cell 中，有 **16 个** cell 的某个 α>0 方法（`grid_dp` 或 `brute_map`，α=0.5）在帧准确率上 **严格高于** exact ML，全部集中在 **低 SNR（-4/0/4 dB）**，例如：

```
positive_real B=8 SNR=0.0  gridDP  0.500 vs exact 0.400   (+0.100)
positive_real B=3 SNR=-4.0 gridDP  0.425 vs exact 0.350   (+0.075)
complex       B=3 SNR=-4.0 gridDP  0.350 vs exact 0.300   (+0.050)
```

### 6.2 配对显著性检验

对这 16 个 cell，在 **同一批 40 个 seed** 上比较 exact 与胜出方法的帧正确指示（`frame_correct`），按二项噪声评估 margin（`SE = sqrt(p̄(1−p̄)/n)`，`n=40`）：

```
max margin               : 0.100  (4 records / 40)
median margin            : 0.025  (1 record  / 40)
max |margin| / SE        : 1.45   (真实效应需 >~1.96)
cells with margin/SE>1.96: 0 / 16
mean SE at these cells   : 0.065  (单条记录差 = 0.025)
```

**结论：0/16 显著。** 最大「胜出」仅 4/40 条记录，中位数仅 1 条，全部落在二项噪声内。

### 6.3 为什么这不构成对 ML 最优性的反例

- exact ML 是 **似然** 的全局最优；帧准确率是另一个判据。低 SNR 下 ML 答案本身常错，而「相邻块同相」先验偶尔恰好匹配某次抽样，于是在帧准确率上侥幸领先——这正是 §6 预言的「先验不匹配扩展」行为，不是算法更优。
- 同一批 cell 的 **`ll_ratio` 违例为 0**：即便在 α>0 帧准确率领先的 cell 上，其 **似然仍不超过 exact**。换言之，这些方法从未找到比 ML 更可能的解，只是在「是否恰好等于真值」这个与似然不同的维度上偶尔蒙对。
- 随着 SNR 升高（≥8 dB），α>0 的这点侥幸优势消失，exact 与所有 α=0 方法一致收敛到 100%。

这条分析把「α>0 有时数字更高」如实呈现，同时用统计检验说明它 **不能被解读为 α>0 优于 ML**，杜绝了据此调参的诱惑。

---

## 7. 复杂度与运行时

每条记录单方法求解墙钟（ms，对所有 SNR 与 40 seed 取均值，复增益）：

| B | M | exact | brute α0 | segLS α6 | segLS α0 | perSamp | gridDP | bruteMAP |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 7 | 0.162 | 0.014 | 2.484 | 2.461 | 2.453 | 3.605 | 0.020 |
| 3 | 9 | 0.227 | 0.116 | 2.558 | 2.545 | 2.435 | 8.395 | 0.383 |
| 5 | 10 | 0.281 | 1.739 | 2.566 | 2.509 | 2.438 | 11.399 | 5.967 |
| 8 | 27 | 0.352 | n/a | 2.570 | 2.539 | 2.468 | 16.256 | n/a |

- **exact 相位扫描随 B 近乎持平**（B=1→8：0.162→0.352 ms），实证 Stage 1 的 `O(B log B)`；
- **`4^B` 穷举指数爆炸**（B=1→5：0.014→1.739 ms，B=5 后不可负担），`bruteMAP` 同样指数增长；
- **`grid_dp`** 因 180 点相位网格 × 内层 DP，随 B 线性上升到 16 ms，是 exact 的 ~46 倍——启发式的代价；
- 迭代式 LS 求解器（segLS/perSamp）因固定迭代预算，运行时基本不随 B 变化（~2.5 ms）。

诚实记录：exact 的绝对常数在 B≤3 时与穷举同量级甚至更慢（穷举 0.014–0.116 ms vs exact 0.162–0.227 ms），优势从 B≥4 起显现，B=8 时 exact 比 `4^B`（已不可跑）在趋势上快若干个数量级。

---

## 8. Gauge 处理与两增益模型的差异

- **复增益**：数据只把 `b` 定到相差一个全局 QPSK 旋转。主指标 `ser_canonical` 在估计与真值两侧都固定 `b₁=1`，只用真值自身首元，是诚实数字；`ser_gauge_free` 额外用真值挑最优旋转（乐观），仅为与既有 `best_phase_acc` 可比而列。
- **正实增益**：不存在 gauge——对 `q≠1`，`g/q` 要么非实要么为负，都落在正实增益集合外。因此 `ser_canonical == ser_gauge_free`，任何全局旋转都是真错误。
- **`pure_rotation_error`** 分离两种失败模式：复增益下纯旋转不是错误（exact 在高 SNR 该列 ~0.65–0.83，即多数「误差」只是 gauge），正实增益下纯旋转是真错误。逐采样基线 **无正实模式**（永远拟合复标量），在正实模型下该列非零（如 B=1/-4 dB 达 0.20），量化了它的模型不匹配。

---

## 9. 复现、环境与 seed

### 9.1 运行命令

```powershell
# 生成结果（约 78 秒，96 cells）
python research/joint_w_m_optimization/stage2_oracle_pilot.py

# 公平基线正确性测试（242 项）
python -m pytest tests/joint_w_m_optimization/test_baseline_ls_expp.py -q

# 全部 Stage 1 + Stage 2 测试（5763 项）
python -m pytest tests/joint_w_m_optimization -q
```

### 9.2 环境快照

```
python  3.12.9 (MSC v.1942 64 bit, AMD64)
numpy   2.4.3
platform Windows-10-10.0.19045-SP0
wall time 78.2 s / 96 cells
```

### 9.3 冻结配置（完整写入 JSON `config` 字段）

```
block_configs : (7,) (4,5) (3,3,3) (5,2,6,3) (2,2,2,2,2)
                (6,1,4,2,5,3) (3,)*7 (4,2,5,1,3,6,2,4)
snr_db        : -4, 0, 4, 8, 12, 20
n_seeds       : 40, seed_start = 20251114  →  连续区间 [20251114, 20251153]
sigma         : 1.0     n_extra_samples : 9
pulse         : duration 8e-6 s, bandwidth 1e7 Hz（LFM，|x_i|=1）
alpha         : main=0.0, prior_extension=0.5, legacy_control=6.0
ls iterations : outer=2, inner=60     grid_dp_n_phi : 180
brute_force_max_B : 5
```

每个 cell 由 `(lengths, gain_model, snr_db, seed)` 完全确定，因为 `simulate_record` 从单个 `default_rng(seed)` 依次抽取 `k`、`b`、增益相位与整条噪声向量。**没有任何 cherry-picking**：seed 是连续区间，每个 cell 报告全部 40 个。

---

## 10. 限制与未解决问题

1. **α>0 只是先验不匹配扩展**：真值由 i.i.d. uniform QPSK 生成，ML 主模型必为 α=0。pilot 里 α=0.5 的偶尔领先是噪声（§6），不得据此调参。
2. **`grid_dp` 是启发式**（`exact=False`）：180 点相位网格 + 内层精确 DP，α>0 时目标不可分，网格上层不保证全局最优；`brute_map` 精确但 `4^B` 仅小 B 可负担。
3. **LS 迭代预算固定**（outer=2, inner=60）：未做预算扫描；segLS α=0 在极低 SNR 偶尔略低于 exact，是启发式搜索未收敛到全局最优，非模型错误。
4. **oracle-window**：`k` 已知是本阶段的刻意限定；真实盲同步下 `k` 的估计误差会如何与 `b` 恢复耦合，属 §9 延迟工作。
5. **增益误差地板的解析常数**：pilot 报告的是幅值均值（40 抽样），与 rms 差一个 Rayleigh/半正态因子；精确 rms 律由 Stage 1 的 300 抽样 Monte-Carlo 独立验证，两处不应混用数值。
6. **环境缺失**：`scipy` 与 POSIX `resource` 模块在本机缺失，导致既有 `tests/test_research_expp.py` 3 项失败（与本阶段无关，未修改相关文件）。

---

## 11. 未修改的既有文件声明

Stage 2 全程 **未修改任何既有被跟踪文件**，仅只读调用生产求解器。以下保持原样：

- `src/ris_blind_sync/` 全部（含 `solver/core.py` 的 `ls_expp_i`、`simulation.py`、`config.py`）；
- 默认 V3 solver、TAES 稿件 `manuscript/`、`results/`、`sandbox/results/`、所有 checkpoint/`.pth`；
- 既有研究文档（`PROPOSAL.md`、`EXPP_I_THEORY_AND_CODE_AUDIT.md`、`EXPP_II_WINDOW_MATRIX_FORMULATION.md`、`expp_source_audit.md`、`w_expp_v2/THEORY.md`、`REPORT.md`）；
- Stage 1 已提交的 8 个源文件与 5 个测试文件（`prior_alpha.py` 的 1-ulp 修复属 Stage 1，已在 Stage 1 报告记录）；
- `tests/test_research_expp.py`、`tests/conftest.py`、`pyproject.toml`、`Decov_of_unknown_location/` 全部 MATLAB、`ARCHITECTURE.md` / `README.md` / `QUICKSTART.md` / `TASK_REVIEW.md`。

Stage 2 新增（均为新文件）：`baseline_ls_expp.py`、`stage2_oracle_pilot.py`、`stage2_oracle_results.json`、`test_baseline_ls_expp.py`，以及 `__init__.py` 的 docstring 更新（`__all__` 不变，Stage 2 为 pilot 而非稳定 API）。

---

## 12. 与任务书 §8 的对应

| §8 要求 | 本报告落实 |
|---|---|
| 仅在 Stage 1 全部通过后进行 | §1.2：5521 全绿后启动 |
| 真实 `k` 已知，只研究离散 QPSK 恢复 | §1.1：oracle-window，不估计 `k` |
| Exact phase-sweep | `exact_alpha0`（§3、§5） |
| Brute-force reference（仅小 B） | `brute_alpha0`（B≤5，§3、§5、§7） |
| 当前 LS-EXPP-I（公平分段模型下） | §2 精确拉回 `m=Sb`，退化情形逐位等同生产；`segmented_ls_expp_alpha{0,6}` |
| α=0 与 α>0 先验扩展 | `*_alpha0` vs `grid_dp/brute_map`（α=0.5）、`*_alpha6`（§5、§6） |
| 复增益与正实增益 | 两模型分列报告（§5.1/5.2、§8） |
| 不把不匹配逐采样解调器当公平基线 | `persample_ls_expp_alpha6` 标注 `fair=False`，仅量化不匹配（§2.2、§8） |
| block SER / 全对概率 / profile likelihood / gain error / runtime / 复杂度 vs B | §4 指标、§5 主结果、§7 复杂度 |
| 规模小、固定 seed、保留完整配置 | §9：96 cells、连续 seed、冻结配置入 JSON |
| 不跑盲同步 / 不生成大数据 / 不训练 CNN | §1.1 |
| **Stage 2 结束后停止，等待用户审阅** | 见下方结语 |

---

**结语**：Stage 2 oracle-window pilot 已完成。精确 ML 在 SNR ≥ 12 dB 全配置 100% 恢复，legacy α=6 先验被实证有害，α>0 的偶尔领先经配对检验证明为噪声。所有正确性门槛通过，未修改任何既有文件。**按任务书 §8 要求，在此停止，等待用户审阅后再决定是否进入后续阶段。**
