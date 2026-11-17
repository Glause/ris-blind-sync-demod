# Stage 3A 报告：真实配置下的完整盲同步与多假设窗口搜索

> 联合 W–m 研究 · 第三阶段 A：整数窗口 `k`、离散调制 `b ∈ Q^B`、传播增益 `g` 的联合盲估计
> 分支 `research/joint-w-m-optimization` · 全部新增物在研究目录内，**未修改任何生产代码、TAES 文件或其他分支**

---

## 0. 结论摘要

下表三行结论均摘自自动注入的表格（`table:exact_ml` / `table:baselines` / `table:recall_at_k` / `table:multihypothesis_cost`），不是手抄的数字；正文其余各节的散文 likewise 只解释这些表与图，不引入表外的数值。

| 项目 | 结论 |
|---|---|
| 实验范围 | 完整盲同步：`k` 未知（不再 oracle），`y = g P_k X S b + w`，三个未知量同时估计 |
| 规模 | 7 种真实雷达配置 × 2 增益模型 × 6 个 SNR × (range / uniform 延迟模式) = **108 个 cell**，每 cell **100 条配对记录** |
| 对比方法 | 6 个基线 + 36 个多假设变体（策略 A × 3 种粗得分 × 7 个 K，策略 B × 7 个 K，B1 分支定界，策略 C × 7 个 K）= **42 个方法** |
| 参考算法 | 全窗口 Exact Profile ML（`L = N − M + 1` 个窗口全部精确求解），按任务书 §2 定位为**全局参考**而非待超越的竞争者 |
| Exact ML 性能 | 延迟命中在 108 个 cell 中除 `nyquist_fs\|range\|complex\|−4 dB`（98.0%）外**全部 100%**；联合成功在 **4 dB 及以上 18/18 个 (配置,延迟,增益) 组合全部 100%**，0 dB 时 14/18（例外是 fast_modulation 94/96% 与 nyquist_fs 98/99%），−4 dB 时仅 1/18，范围 24–100%（production 88–92%）。每记录运行时间跨配置从 0.8 ms（nyquist_fs, positive-real）到 334 ms（long_pulse, complex）；production 为 82.1 ms（complex）/ 2.6 ms（positive-real） |
| 基线对比 | Top-K 精度最接近参考但**更慢**（164.4 ms vs 82.1 ms），且「接近」强烈依赖 SNR：≥8 dB 的 54 个 cell 中 52 个与参考逐记录相同（余 2 个均为 `long_pulse\|range\|complex`，8 dB 与 12 dB 分别差 −0.02 与 −0.01，区间均含 0），4 dB 时 8/18 相同、10 个低 0.01–0.04（仅 1 个统计显著），**0 dB 与 −4 dB 则 18/18 全部显著低于参考**（−0.04~−0.42 与 −0.23~−0.87）；1D-EXPP 与两个 STCI 变体居中（4 dB 47%，20 dB 才 99–100%）；Direct Search 结构性失败（全网格最高 joint 仅 8.0%，众数延迟偏差 −2 ~ −41 样本）。配对差值（`production\|range\|complex`, 4 dB）direct −0.970、expp −0.530，95% 区间均排除 0 |
| 多假设核心发现 | B1 分支定界只精确求解 1/2881 ≈ 0.035% 的窗口，在**全部 60 个多假设 cell 上召回恒为 100%、joint 与延迟命中与参考逐记录完全相同**（不是「统计上不可区分」，是同一个答案）。但加速比**强依赖增益模型**：complex 22.6–64.8×（production 27.7–31.2、short_tail 22.6–23.0、long_pulse 57.8–64.8），positive-real 仅 **1.3–1.7×**——后者的闭式投影本就便宜，省掉 2880 次精确求解几乎不省时间。`block_energy` 粗得分 K=1 在 ≥0 dB 召回恒为 1.0（−4 dB 最低 0.94）；`matched_filter` 即使 K=64 召回仍只有 0.47–0.51 且带系统性延迟偏差 |
| 上界有效性 | 四个上界 (B1)–(B4) 全部给出证明；其中一个**看似合理的变体被实测证伪**（见 §4.3） |
| 修改既有文件 | **0 个** |

<!-- TABLE:run_summary -->

| item | value |
| --- | --- |
| results artefact | stage3a_records / stage3a_results.json |
| generated (UTC) | 2026-11-17T08:00:35+00:00 |
| git HEAD | `9757e5dca09ec930d11b693cf836f864c8199400` |
| git branch | research/joint-w-m-optimization |
| git dirty at run time | -- |
| records per cell | 10800 total over 108 cells (100 per cell) |
| record rows written | 280800 |
| records stream sha256 | `932e818186f63ff1...` |
| SNR grid (dB) | -4, 0, 4, 8, 12, 20 |
| gain models | complex, positive_real |
| delay modes | range, uniform |
| candidate K | 1, 2, 4, 8, 16, 32, 64 |
| bootstrap | 2000 resamples, seed 1729, 95% percentile CI |
| wall-clock of the run | 176.8 min |
| worst peak memory | 321.5 MiB |
| no hyper-parameter tuning on reported cells | True |

<!-- /TABLE:run_summary -->

---

## 1. 实验配置

### 1.1 为什么必须离开 Stage 2 的小几何

Stage 2 是 **oracle-window pilot**：真实窗口 `k` 直接交给算法，只研究 `b` 的离散恢复，规模上限 `B ≤ 8`、`M ≤ 27`。任务书 §2 目标 A 指出这不足以证明可用性——真实雷达配置下 `M` 与 `L` 都大两个数量级，而且 `k` 本身是未知的。

Stage 3A 因此回到完整问题：

```
y = g · P_k · X · S · b + w,     k ∈ {0, …, L−1},  b ∈ Q^B,  g ∈ C 或 R₊
```

其中 `X = diag(x)`、`S` 是分段常数展开矩阵、`L = N − M + 1`。三个未知量的耦合是难点：`k` 有 `L` 个离散取值，`b` 有 `4^B` 个，`g` 连续；而对每个 `(k, b)` 组合，`g` 都有闭式最优解（§3 的 profile likelihood 正是这样把 `g` 消掉的）。

### 1.2 生产配置的复现

`stage3a_configs.py` 的 `RadarConfig.production()` 逐字复现 `src/ris_blind_sync/config.py` 的标准雷达配置：

| 量 | 值 | 来源 |
|---|---|---|
| 脉冲持续时间 `T_p` | 8 µs | 生产配置 |
| 带宽 `B_w` | 10 MHz | 生产配置 |
| 采样频率 `f_s` | 40 MHz = `4·B_w` | 生产配置 |
| PRT | 80 µs | 生产配置 |
| 脉冲采样点数 `M` | `fix(T_p·f_s)` = **320** | 派生 |
| 记录长度 `N` | `fix(PRT·f_s)` = **3200** | 派生 |
| 合法窗口数 `L` | `N − M + 1` = **2881** | 派生 |
| 调制段数 `B` | `int(2·T_p·f_mod)` = **16** | 派生 |
| 每段采样数 `q` | `M // B` = **20** | 派生 |

**关键点**：`B = 16` 与 `q = 20` 是配置的**输出**，不是算法的输入。任务书 §2 明确禁止固定 `B=16`、每段 20 点、以及 `B` 与 `M` 的固定比例。这一禁令在代码层面被静态检查强制：`research/joint_w_m_optimization/` 下四个算法模块（`fast_scan.py`、`multihypothesis.py`、`stage3a_baselines.py`、`stage3a_benchmark.py`）中 `16` 与 `20` 的字面量出现次数为 **0**；唯一保留的 `16` 在 `stage3a_configs.py` 的 `candidate_K` 列表里，那是任务书 §5.1 逐字要求的 `K ∈ {1,2,4,8,16,32,64}`。

### 1.3 七个配置的覆盖范围

任务书 §4 要求覆盖不同 `B`、等长与非等长分段、较短的最后一段、不同段持续时间，并改变物理段持续时间与采样频率：

| 配置 | 变化的物理量 | 目的 |
|---|---|---|
| `production` | — | 复现标准配置（基准锚点） |
| `fast_modulation` | `T_s` 减半 → `B = 32`、`q = 10` | 段数翻倍，检验对 `B` 的依赖 |
| `slow_modulation` | `T_s` 加倍 → `B = 8`、`q = 40` | 段数减半，回到 Stage 2 的 `B` 量级但 `M` 仍是 320 |
| `nyquist_fs` | `f_s = 2·B_w` = 20 MHz → `M = 160`、`L = 1441` | 临界采样；触发一条一致性警告（见下） |
| `short_tail` | 非等长分段，`B = 14`，**最后一段 8 点** | 短尾段 + 非等长 |
| `long_pulse` | `T_p = 16 µs` → `M = 640`、`L = 2561`、`B = 32` | 更长的脉冲，`M` 翻倍 |
| `mixed_lengths` | 12 段全部互异：`(30,18,42,25,12,36,22,48,17,28,34,8)` | 最一般的分段，含长度 8 的尾段 |

`mixed_lengths` 的段长之和精确等于 `M = 320`，`B = 12`，12 个长度两两不同，最后一段最短——同时满足任务书对「非等长」「较短的最后一段」「不同段持续时间」的三项要求。

### 1.4 物理一致性检查：10 项硬约束

任务书 §4 要求「必须先检查物理一致性」。`RadarConfig.check()` 强制执行 10 项，任一失败即抛异常，配置不会进入实验：

| # | 检查 | 含义 |
|---|---|---|
| 1 | `positive_physical_parameters` | `T_p, B_w, PRT, f_s, T_s > 0` |
| 2 | `nyquist` | `f_s ≥ 2·B_w`（临界采样只警告不拒绝） |
| 3 | `segment_within_pulse` | `T_s ≤ T_p` |
| 4 | `pulse_fits_record` | `PRT > T_p`，即 `N > M` |
| 5 | `geometry` | `M ≥ 1`、`N ≥ M+1`、`L ≥ 2` |
| 6 | `segment_sampling` | 每段至少 1 个采样点 |
| 7 | `block_lengths_sum_to_M` | `Σ_r q_r = M` |
| 8 | `time_bandwidth_product` | `T_p·B_w ≥ 1` |
| 9 | `unambiguous_range` | `R_max < c·PRT/2`（无模糊距离） |
| 10 | `delay_feasible` | `0 ≤ n_min`、`n_max ≤ L−1` |

第 9、10 项把**距离门**与**几何**耦合起来：真实延迟由物理时序导出，`k_true = round(2R/c · f_s)`，因此 `R` 必须落在无模糊距离内，且导出的 `k_true` 必须是合法窗口。这也是本报告的小几何单元测试必须把 `range_min_m/range_max_m` 从默认的 5000/6000 m 缩到 50/100 m 的原因——PRT = 10 µs 只允许 1500 m 无模糊距离，沿用默认距离会被 `check()` 正确拒绝。

`consistency_report()` 返回全部 10 项的逐条结论而**不抛异常**，即使几何根本不可能（例如 `PRT < T_p` 使 `N < M`）。这是刻意的：一个用于解释「配置为何被拒绝」的报告，如果在它本该解释的那些几何上抛异常，就失去了用途。

七个配置的检查结果：

<!-- TABLE:configs -->

| config | $T_p$ (us) | $B_w$ (MHz) | PRT (us) | $f_s$ (MHz) | $T_s$ (us) | M | N | L | B | block lengths | consistency checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `production` | 8.0000 | 10.0000 | 80.0000 | 40.0000 | 0.5000 | 320 | 3200 | 2881 | 16 | 20 x 16 (uniform) | -- |
| `fast_modulation` | 8.0000 | 10.0000 | 80.0000 | 40.0000 | 0.2500 | 320 | 3200 | 2881 | 32 | 10 x 32 (uniform) | -- |
| `slow_modulation` | 8.0000 | 10.0000 | 80.0000 | 40.0000 | 1.0000 | 320 | 3200 | 2881 | 8 | 40 x 8 (uniform) | -- |
| `nyquist_fs` | 8.0000 | 10.0000 | 80.0000 | 20.0000 | 0.5000 | 160 | 1600 | 1441 | 16 | 10 x 16 (uniform) | -- |
| `short_tail` | 8.0000 | 10.0000 | 80.0000 | 40.0000 | 0.6000 | 320 | 3200 | 2881 | 14 | 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 8 | -- |
| `long_pulse` | 16.0000 | 10.0000 | 80.0000 | 40.0000 | 0.5000 | 640 | 3200 | 2561 | 32 | 20 x 32 (uniform) | -- |
| `mixed_lengths` | 8.0000 | 10.0000 | 80.0000 | 40.0000 | 0.5000 | 320 | 3200 | 2881 | 12 | 30, 18, 42, 25, 12, 36, 22, 48, 17, 28, 34, 8 | -- |

<!-- /TABLE:configs -->

### 1.5 统计协议

任务书 §6 的每一项都在 `stage3a_benchmark.py` 中落实：

- **配对数据**：一条记录由 `(config, delay_mode, gain_model, snr, seed)` 唯一确定，**生成一次**，原封不动喂给全部 42 个方法。没有方法能看到不同的噪声实现。
- **固定种子**：`cell_seed_base(key) = seed_start + crc32(key) mod 10000 · 1000`。用 CRC 而非枚举序号，使得增删配置不会改变已有 cell 的种子流——重跑单个 cell 复现完全相同的记录。
- **多 SNR**：`{-4, 0, 4, 8, 12, 20}` dB，覆盖任务书要求的低到极高 SNR。
- **两种增益模型分开**：`complex` 与 `positive_real` 是不同的 cell，从不混合平均。
- **完整 JSON**：`stage3a_results.json`（聚合）+ `stage3a_records.jsonl.gz`（每条记录每个方法的完整指标行）。
- **不调超参**：策略 C 的 `refine_radius = 4`、`min_separation = 5`、`rounds = 2` 在任何运行之前固定，写入 `protocol.strategy_c`，`no_hyperparameter_tuning_on_reported_cells = true`。
- **每 cell 100 条记录**：未缩小，`n_records_actual` 与实际写入行数一并记录。
- **不确定性区间**：所有关键指标带 2000 次重采样、种子 1729 的 95% percentile bootstrap 区间；次要指标只报均值并**明确标注不报区间**（`MEAN_ONLY_METRICS`），而不是让人误以为区间存在。

指标分三类，且三类的并集恰好等于聚合指标全集（代码里有 `assert` 强制这一点）：

- `CI_METRICS`（11 项）：区间能改变结论的量 → `{mean, ci_lo, ci_hi, n}`，其中 5 项另存 `{p50, p95}`；
- `MEAN_ONLY_METRICS`（12 项）：只报均值的次要量，存为裸浮点；
- `COUNTER_METRICS`（3 项）：窗口预算计数，是「做了多少工作」而非随机变量的样本，对它做 bootstrap 没有意义 → `{mean, min, max}`。

### 1.6 两种延迟模式

- **`range`**：延迟由 5–6 km 距离门导出（`k_true = round(2R/c·f_s)`），复现生产的距离先验。全部 7 个配置都跑。
- **`uniform`**：延迟在全部 `L` 个窗口上均匀抽取，是盲搜索的最坏情况。只在窗口数最大的 `production` 与 `long_pulse` 上跑，以把总 cell 数控制在一次会话可报告的范围内——这个取舍记录在 `protocol.delay_modes_by_config` 里，而不是隐含在代码中。

---

## 2. Exact ML 基准结果

### 2.1 参考算法

任务书 §3 给出完整记录下的 profile likelihood。令 `A_k = P_k X S`、`c_k = A_k^H y = S^H X^H P_k^H y`，`E_x = ‖x‖²`：

- **复增益**：`ĝ*(k,b) = b^H c_k / E_x`，`J_k(b) = |b^H c_k|² / E_x`
- **正实增益**：`ĝ*(k,b) = [Re(b^H c_k)]₊ / E_x`，`J_k(b) = [Re(b^H c_k)]₊² / E_x`

全窗口 Exact ML 是

```
(k̂, b̂) = argmax_{k ∈ {0,…,L−1}}  max_{b ∈ Q^B}  J_k(b)
```

内层 `max_b` 由 Stage 1 已建立的**精确有限事件 QPSK phase-sweep** 求解（`O(B log B)`，非迭代、精确），外层遍历全部 `L` 个窗口。按任务书 §1 第 8 项，Exact ML 对该离散物理模型已是全局最优参考算法，本阶段不重新证明这一点，直接复用 `exact_ml.py` 与 `fast_scan.py`。

两条纪律来自任务书 §3，在本阶段被严格执行：

1. **不能用窗口内部残差代替完整记录的 likelihood 做最终排序。** 所有方法的最终窗口决策都基于 `J_k`，即完整记录的解释能量；`residual_own_gain` 只作为诊断量记录，从不参与排序。
2. **不能把多窗口的软混合解释为物理窗口。** 策略 C 保留的每个假设都是一个合法整数连续窗口，代码中从不平均窗口矩阵。

### 2.2 全窗口扫描的加速与数值等价

任务书 §7 要求研究向量化、滑窗增量、FFT 相关、分段结果复用，且**任何优化实现都必须验证数值等价**。`fast_scan.py` 实现了四条路径：

| 路径 | 做法 | 复杂度 |
|---|---|---|
| `fast_block_correlations` | 一次算出全部 `L × B` 块相关（分块向量化） | `O(L M)` |
| `block_correlations_subset` | 只算指定窗口子集，用稀疏 `S^T(conj(x)·y_k)` | `O(|K| M)` |
| `fft_matched_filter` | FFT 相关，用于策略 A 的低成本粗得分 | `O(N log N)` |
| `sliding_window_energy` | 滑窗能量增量更新，用于 (B3) 的 `‖y_k‖` | `O(N)` |

**「数值等价」的准确含义**：两条路径求和顺序不同（`np.correlate` 逐块精确支撑 vs 稀疏矩阵乘），因此结果**逐位相等的比例很低**（实测 40 个窗口中 2 个），但最大绝对偏差 `1.83e−15`、相对偏差 `8.4e−16`，即机器精度。测试因此断言 `np.allclose(rtol=0, atol=1e−13·scale)` 而非 `array_equal`——声称逐位相等会是过强的、且经不起复核的主张。这一点在 `test_fast_scan.py::test_block_correlations_subset_selects_the_same_rows` 的 docstring 中记录了理由。

### 2.3 结果

<!-- TABLE:exact_ml -->

| config | delay | gain | L | -4 dB | 0 dB | 4 dB | 8 dB | 12 dB | 20 dB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `production` | range | complex | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `production` | range | positive-real | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `production` | uniform | complex | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `production` | uniform | positive-real | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `fast_modulation` | range | complex | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `fast_modulation` | range | positive-real | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `slow_modulation` | range | complex | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `slow_modulation` | range | positive-real | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `nyquist_fs` | range | complex | 1441 | 98.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `nyquist_fs` | range | positive-real | 1441 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `short_tail` | range | complex | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `short_tail` | range | positive-real | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `long_pulse` | range | complex | 2561 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `long_pulse` | range | positive-real | 2561 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `long_pulse` | uniform | complex | 2561 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `long_pulse` | uniform | positive-real | 2561 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `mixed_lengths` | range | complex | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `mixed_lengths` | range | positive-real | 2881 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

<!-- /TABLE:exact_ml -->

`production` 配置上 §4.2 全部指标的细节：

<!-- TABLE:exact_ml_detail -->

| gain | SNR (dB) | delay hit [95% CI] | delay MAE | block SER [CI] | frame acc [CI] | joint [CI] | gain NMSE | explained energy | runtime/record |
| --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| complex | -4 | 1.000 [1.000, 1.000] | 0.000 | 0.007 [0.004, 0.011] | 0.880 [0.820, 0.940] | 0.880 [0.820, 0.940] | 0.029 | 127.3090 | 74.4 ms |
| complex | 0 | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.003 | 322.7710 | 80.8 ms |
| complex | 4 | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.001 | 811.4830 | 82.1 ms |
| complex | 8 | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000444 | 2015 | 77.7 ms |
| complex | 12 | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.00019 | 5056 | 78.4 ms |
| complex | 20 | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3.62e-05 | 3.198e+04 | 79.5 ms |
| positive-real | -4 | 1.000 [1.000, 1.000] | 0.000 | 0.006 [0.002, 0.009] | 0.910 [0.850, 0.960] | 0.910 [0.850, 0.960] | 0.004 | 130.1480 | 2.6 ms |
| positive-real | 0 | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.001 | 318.9720 | 2.6 ms |
| positive-real | 4 | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000615 | 804.1350 | 2.6 ms |
| positive-real | 8 | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000281 | 2021 | 2.5 ms |
| positive-real | 12 | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 7.74e-05 | 5068 | 2.5 ms |
| positive-real | 20 | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.3e-05 | 3.202e+04 | 2.5 ms |

<!-- /TABLE:exact_ml_detail -->

![延迟精确命中率随 SNR 的变化](figures/hit_rate_vs_snr.png)

**图 1**：延迟精确命中率 vs SNR，两种增益模型分面板。黑色实线是 Exact ML 参考；阴影带是 95% bootstrap 区间。

Exact ML 在真实几何下的表现分两层读。**延迟估计几乎完全稳健**：`table:exact_ml` 覆盖的 108 个 cell（18 个 (配置, 延迟模式, 增益) 组合 × 6 个 SNR）中，只有临界采样的 `nyquist_fs|range|complex|−4 dB` 为 98.0%（100 条里错 2 条），其余全部 100.0%，包括 `M=640, L=2561` 的 `long_pulse` 与完全盲的 `uniform` 延迟模式。**联合成功则在低 SNR 下受限于符号恢复**：`table:failures` 显示 −4 dB 时 18 个 cell 里只有 `slow_modulation|range|positive-real` 一个达到 100%，其余从 `fast_modulation|range|complex` 的 24.0% 到 `slow_modulation|range|complex` 的 99.0% 不等，而同一批 cell 的延迟命中除 `nyquist_fs|range|complex` 的 98.0% 外仍是 100%——即窗口选对了但符号/增益没解对。到 0 dB 时 14/18 个 cell 归 1.000，4 dB 及以上 18/18 全部 1.000。production 的细节表把这点量化：−4 dB 时 block SER 0.007（complex）/ 0.006（positive-real），frame accuracy 因此为 0.880 / 0.910；SNR ≥ 0 dB 时 SER 归零、joint 归 1.000。

运行时间上，production 的 complex 增益每记录 74–82 ms（P50 76.7 ms、P95 108.0 ms），positive-real 仅 2.5–2.6 ms——约 30× 的差距来自正实增益的闭式投影免去了逐窗口的 QPSK 离散搜索。这个倍数是**配置相关**的，不能当成通用结论：跨 7 个配置，complex 的每记录成本从 `mixed_lengths`（B=12）的约 19 ms 到 `long_pulse`（M=640, B=32）的 252–334 ms，positive-real 则始终在 0.8–4.9 ms。最贵与最便宜的 cell 相差两个数量级，成本由 `B`（离散搜索规模）与 `M·L`（块相关规模）共同决定，而不是由任何单一参数决定。增益 NMSE 从 −4 dB 的 0.029 单调降到 20 dB 的 3.6e-05，跟住理论地板 `σ²/(E_x|g|²)` 的斜率（图 3），说明它是噪声受限而非有偏。

与 Stage 2 的关系：Stage 2 在 oracle 窗口、`B ≤ 8, M ≤ 27` 下已接近完美；Stage 3A 把 `k` 也变成未知量、几何放大两个数量级后，**延迟搜索没有成为瓶颈**（命中 ~100%），低 SNR 的 joint 下降与 Stage 2 在小几何低 SNR 下观察到的符号恢复困难同源。换言之真实配置下新暴露的困难不在窗口搜索，而在低 SNR 的离散符号恢复。

---

## 3. 现有求解器对比

### 3.1 公平性的六项相同

任务书 §4.1 要求所有方法使用相同的接收记录、参考波形、增益假设、噪声实现、分段信息与评价指标。这六项在 `stage3a_baselines.run_all_methods()` 中由构造保证：一条 `SimulationRecord` 进去，所有方法的输出来自同一个 `y`、`x`、`seg`，并由**同一个** `evaluate_method()` 打分。没有方法有自己的评价路径。

`share_precompute` 开关控制是否复用滑窗矩阵等中间量。复用时，共享成本由 `measure_shared_overhead()` **单独测量并报告**（`build_sliding_matrix_s`、`stci_coarse_s`、`windows_shape`、`windows_bytes`），而不是悄悄摊薄到各方法上——否则一个复用中间量的方法会显得比它实际更便宜。

### 3.2 增益模型不匹配的显式报告

任务书 §4.1 的最后一句是关键：*「如果某个基线不支持某种增益模型，应明确报告模型不匹配，不允许在评价中悄悄改变其假设。」*

实现上区分了**两个不同的量**，因为它们回答的是不同问题：

- `gain_model_capability`：方法的**静态声明**——它能否表达正实增益约束。始终保留，进入 `method_catalogue`。
- `model_mismatch`：**本条记录**的判定——该估计是否建立在记录自身的增益模型不允许的假设上。

在复增益模型下，生产求解器拟合的是一个自由复标量，**恰好是 on-model 的**，因此 `model_mismatch` 为空；此时仍标记它们会造成假警报。在正实增益模型下它们无法表达 `arg(g) = 0`，`model_mismatch` 保留完整的声明文本。静态能力与记录级判定分开存储，两个信息都不丢失。

### 3.3 六个被比较的方法

| 方法 | 算法实质 | 是否支持正实增益 |
|---|---|---|
| `exact_ml_full_window` | 全部 `L` 个窗口精确 QPSK 求解，完整记录 profile likelihood 排序 | 是（参考） |
| `topk_candidate_search` | 生产 Top-K：STCI 粗筛 + 多轮 EXPP/LS-EXPP-I 细化 | 否 |
| `expp_1d` | 生产一维 EXPP：STCI + 门控 EXPP 相关 + 投影梯度（单纯形投影） | 否 |
| `stci_ls_expp` | STCI 粗延迟 + LS-EXPP-I 逐采样解调 | 否 |
| `stci_direct` | STCI 粗延迟 + 直接解调 | 否 |
| `direct_search` | 直接相关搜索 + 四次方相位技巧去全局 QPSK 相位 | 否 |

四个后者的解调器都在**逐采样**模型上工作（`M` 个自由复变量），而物理模型是分段常数（`B` 个自由度，`B ≪ M`）。这个模型不匹配正是 `gain_model_capability` 要显式记录的内容之一。

`direct_search` 的四次方相位技巧（`angle(Σz⁴)/4`）值得单独说明：它能去掉全局相位，但**只能确定到 QPSK 星座的一个旋转**（4 个可能值中无法区分），因此其逐样本调制输出需要块平均后与真值比较到旋转等价。测试 `test_direct_search_uses_the_fourth_power_phase_trick` 正是这样断言的。

### 3.4 结果

<!-- TABLE:baselines -->

**complex gain, 4 dB**

| method | delay hit [CI] | MAE | SER [CI] | joint [CI] | gain NMSE | profile LL | runtime | windows scored | solved exactly | gain-model capability |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| exact\_ml\_full\_window | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.001 | -3200 | 82.1 ms | 2881 | 2881 | on-model |
| topk\_candidate\_search | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.001 | -3200 | 164.4 ms | 2932 | 0 | the production solver models a free complex ... |
| expp\_1d | 0.470 [0.380, 0.570] | 0.760 | 0.182 [0.139, 0.226] | 0.470 [0.380, 0.570] | 0.109 | -3319 | 57.4 ms | 5762 | 0 | the production solver models a free complex ... |
| stci\_ls\_expp | 0.470 [0.380, 0.570] | 0.760 | 0.182 [0.139, 0.226] | 0.470 [0.380, 0.570] | 0.107 | -3319 | 47.1 ms | 2881 | 0 | the production solver models a free complex ... |
| stci\_direct | 0.470 [0.380, 0.570] | 0.760 | 0.185 [0.142, 0.229] | 0.470 [0.380, 0.570] | 0.107 | -3320 | 44.3 ms | 2881 | 0 | the production solver models a free complex ... |
| direct\_search | 0.030 [0.000, 0.070] | 10.010 | 0.583 [0.554, 0.609] | 0.030 [0.000, 0.070] | 0.665 | -3598 | 11.1 ms | 2881 | 0 | the production solver models a free complex ... |

**positive-real gain, 4 dB**

| method | delay hit [CI] | MAE | SER [CI] | joint [CI] | gain NMSE | profile LL | runtime | windows scored | solved exactly | gain-model capability |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| exact\_ml\_full\_window | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.000615 | -3201 | 2.6 ms | 2881 | 2881 | on-model |
| topk\_candidate\_search | 1.000 [1.000, 1.000] | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.001 | -3201 | 163.4 ms | 2932 | 0 | the production solver models a free complex ... |
| expp\_1d | 0.490 [0.390, 0.590] | 0.760 | 0.316 [0.243, 0.392] | 0.490 [0.390, 0.590] | 0.114 | -3379 | 57.7 ms | 5762 | 0 | the production solver models a free complex ... |
| stci\_ls\_expp | 0.490 [0.390, 0.590] | 0.760 | 0.316 [0.243, 0.392] | 0.490 [0.390, 0.590] | 0.112 | -3379 | 46.4 ms | 2881 | 0 | the production solver models a free complex ... |
| stci\_direct | 0.490 [0.390, 0.590] | 0.760 | 0.310 [0.238, 0.385] | 0.490 [0.390, 0.590] | 0.111 | -3378 | 44.0 ms | 2881 | 0 | the production solver models a free complex ... |
| direct\_search | 0.060 [0.020, 0.110] | 9.880 | 0.686 [0.640, 0.730] | 0.060 [0.020, 0.110] | 0.258 | -3662 | 10.9 ms | 2881 | 0 | the production solver models a free complex ... |

<!-- /TABLE:baselines -->

配对差值（每方法与 Exact ML 在**同一条记录**上的差，带 95% 区间）：

<!-- TABLE:paired -->

| method | metric | mean difference vs exact ML | CI lo | CI hi | n | interval excludes 0 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| direct\_search | joint success | -0.9700 | -1.0000 | -0.9300 | 100 | **yes** |
| direct\_search | delay hit | -0.9700 | -1.0000 | -0.9300 | 100 | **yes** |
| direct\_search | ser | 0.5831 | 0.5537 | 0.6088 | 100 | **yes** |
| expp\_1d | joint success | -0.5300 | -0.6200 | -0.4300 | 100 | **yes** |
| expp\_1d | delay hit | -0.5300 | -0.6200 | -0.4300 | 100 | **yes** |
| expp\_1d | ser | 0.1819 | 0.1387 | 0.2263 | 100 | **yes** |
| mh\_A\_block\_energy\_K1 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K1 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K1 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K16 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K16 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K16 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K2 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K2 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K2 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K32 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K32 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K32 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K4 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K4 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K4 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K64 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K64 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K64 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K8 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K8 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_block\_energy\_K8 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_matched\_filter\_K1 | joint success | -0.9700 | -1.0000 | -0.9300 | 100 | **yes** |
| mh\_A\_matched\_filter\_K1 | delay hit | -0.9700 | -1.0000 | -0.9300 | 100 | **yes** |
| mh\_A\_matched\_filter\_K1 | ser | 0.5663 | 0.5331 | 0.5950 | 100 | **yes** |
| mh\_A\_matched\_filter\_K16 | joint success | -0.5200 | -0.6200 | -0.4200 | 100 | **yes** |
| mh\_A\_matched\_filter\_K16 | delay hit | -0.5200 | -0.6200 | -0.4200 | 100 | **yes** |
| mh\_A\_matched\_filter\_K16 | ser | 0.2294 | 0.1769 | 0.2813 | 100 | **yes** |
| mh\_A\_matched\_filter\_K2 | joint success | -0.9400 | -0.9800 | -0.8900 | 100 | **yes** |
| mh\_A\_matched\_filter\_K2 | delay hit | -0.9400 | -0.9800 | -0.8900 | 100 | **yes** |
| mh\_A\_matched\_filter\_K2 | ser | 0.5312 | 0.4913 | 0.5681 | 100 | **yes** |
| mh\_A\_matched\_filter\_K32 | joint success | -0.3300 | -0.4200 | -0.2400 | 100 | **yes** |
| mh\_A\_matched\_filter\_K32 | delay hit | -0.3300 | -0.4200 | -0.2400 | 100 | **yes** |
| mh\_A\_matched\_filter\_K32 | ser | 0.1113 | 0.0725 | 0.1519 | 100 | **yes** |
| mh\_A\_matched\_filter\_K4 | joint success | -0.8000 | -0.8700 | -0.7200 | 100 | **yes** |
| mh\_A\_matched\_filter\_K4 | delay hit | -0.8000 | -0.8700 | -0.7200 | 100 | **yes** |
| mh\_A\_matched\_filter\_K4 | ser | 0.4525 | 0.3994 | 0.4994 | 100 | **yes** |
| mh\_A\_matched\_filter\_K64 | joint success | -0.0800 | -0.1400 | -0.0300 | 100 | **yes** |
| mh\_A\_matched\_filter\_K64 | delay hit | -0.0800 | -0.1400 | -0.0300 | 100 | **yes** |
| mh\_A\_matched\_filter\_K64 | ser | 0.0338 | 0.0119 | 0.0594 | 100 | **yes** |
| mh\_A\_matched\_filter\_K8 | joint success | -0.6600 | -0.7500 | -0.5600 | 100 | **yes** |
| mh\_A\_matched\_filter\_K8 | delay hit | -0.6600 | -0.7500 | -0.5600 | 100 | **yes** |
| mh\_A\_matched\_filter\_K8 | ser | 0.3469 | 0.2881 | 0.4006 | 100 | **yes** |
| mh\_A\_stci\_K1 | joint success | -0.5300 | -0.6200 | -0.4300 | 100 | **yes** |
| mh\_A\_stci\_K1 | delay hit | -0.5300 | -0.6200 | -0.4300 | 100 | **yes** |
| mh\_A\_stci\_K1 | ser | 0.1994 | 0.1575 | 0.2413 | 100 | **yes** |
| mh\_A\_stci\_K16 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K16 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K16 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K2 | joint success | -0.3100 | -0.4000 | -0.2200 | 100 | **yes** |
| mh\_A\_stci\_K2 | delay hit | -0.3100 | -0.4000 | -0.2200 | 100 | **yes** |
| mh\_A\_stci\_K2 | ser | 0.1081 | 0.0744 | 0.1419 | 100 | **yes** |
| mh\_A\_stci\_K32 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K32 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K32 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K4 | joint success | -0.0200 | -0.0500 | 0.0000 | 100 | no |
| mh\_A\_stci\_K4 | delay hit | -0.0200 | -0.0500 | 0.0000 | 100 | no |
| mh\_A\_stci\_K4 | ser | 0.0100 | 0.0000 | 0.0250 | 100 | no |
| mh\_A\_stci\_K64 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K64 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K64 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K8 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K8 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_A\_stci\_K8 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B1\_branch\_and\_bound | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B1\_branch\_and\_bound | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B1\_branch\_and\_bound | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K1 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K1 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K1 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K16 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K16 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K16 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K2 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K2 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K2 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K32 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K32 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K32 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K4 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K4 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K4 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K64 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K64 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K64 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K8 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K8 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_B\_subset\_bound\_K8 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K1 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K1 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K1 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K16 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K16 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K16 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K2 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K2 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K2 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K32 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K32 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K32 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K4 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K4 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K4 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K64 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K64 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K64 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K8 | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K8 | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| mh\_C\_sequential\_K8 | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| stci\_direct | joint success | -0.5300 | -0.6200 | -0.4300 | 100 | **yes** |
| stci\_direct | delay hit | -0.5300 | -0.6200 | -0.4300 | 100 | **yes** |
| stci\_direct | ser | 0.1850 | 0.1419 | 0.2288 | 100 | **yes** |
| stci\_ls\_expp | joint success | -0.5300 | -0.6200 | -0.4300 | 100 | **yes** |
| stci\_ls\_expp | delay hit | -0.5300 | -0.6200 | -0.4300 | 100 | **yes** |
| stci\_ls\_expp | ser | 0.1819 | 0.1387 | 0.2263 | 100 | **yes** |
| topk\_candidate\_search | joint success | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| topk\_candidate\_search | delay hit | 0.0000 | 0.0000 | 0.0000 | 100 | no |
| topk\_candidate\_search | ser | 0.0000 | 0.0000 | 0.0000 | 100 | no |

<!-- /TABLE:paired -->

![联合成功率随 SNR 的变化](figures/joint_success_vs_snr.png)

**图 2**：联合成功率（窗口与全部调制段同时正确）vs SNR。这是 §4.2 中最严格的指标：一个方法可以命中延迟却仍在符号上失败，因此本图与图 1 的差距正是各方法的解调代价。

![增益 NMSE 随 SNR 的变化](figures/gain_nmse_vs_snr.png)

**图 3**：增益 NMSE vs SNR（对数纵轴）。点划线是 `σ²/(E_x|g|²)` 的**斜率参考**（协议固定 `σ = 1`，故每 10 dB SNR 降一个数量级），锚定在参考方法的最高 SNR 处——跟住它的办法是噪声受限的，而压平的办法有偏差，这正是错误窗口的特征。

![延迟误差分布](figures/delay_error_distribution.png)

**图 4**：延迟误差**分布**（§4.2 要求分布而非只有均值），在 0 dB 处绘制。高 SNR 下所有合格方法都塌缩到零误差，直方图没有信息量；只有方法真正失败的地方才能看出它偏多远、是否对称。

![配置扫描](figures/config_sweep.png)

**图 5**：7 个配置在 8 dB 的联合成功率。单一 SNR 切片是为了让横轴能是配置本身——本图回答「结论是否在不同物理几何下成立」，这是在一个配置上做 SNR 扫描无法回答的。

![range 与 uniform 延迟模式对比](figures/uniform_vs_range.png)

**图 6**：距离门先验 vs 全部 `L` 个窗口上均匀抽取延迟。`range` 模式是真实的物理先验而非算法优势；`uniform` 去掉它，是盲搜索的诚实最坏情况。两者并排绘制，使区间**宽度**（不只是中心）可比。

**最接近参考的是 Top-K，但「接近」是有条件的**：≥ 8 dB 的 54 个 cell（8 / 12 / 20 dB 各 18 个）中 **52 个与 Exact ML 逐记录完全相同**，两个例外都是 `long_pulse|range|complex`（8 dB 差 −0.02、12 dB 差 −0.01，配对区间均含 0）；4 dB 时 18 个 cell 中 8 个相同、其余 10 个低 0.01–0.04（只有 `long_pulse|uniform|positive-real` 的 −0.04 统计显著）；而 **0 dB 与 −4 dB 则 18/18 全部显著低于参考**（0 dB −0.04~−0.42，−4 dB −0.23~−0.87）。分界线的位置可以解释：它的候选集在高 SNR 下包含真窗口且用生产 LS-EXPP-I 在候选窗内精确解，但候选生成本身是 STCI 粗筛，低 SNR 下会漏掉真窗口——而参考的全窗口精确扫描不会漏。代价上它**比参考更慢**——164.4 ms vs 82.1 ms（complex, 4 dB），其交替最小化迭代本身比一次全窗口扫描贵，所以「候选搜索」在这里并没有省钱（§6 再议）。

**1D-EXPP 与两个 STCI 变体居中且彼此几乎重合**（4 dB joint 47%，20 dB 99%）：`expp_1d` 与 `stci_ls_expp` 的 delay hit / SER / gain NMSE 在两种增益下都相同到小数点后三位，说明在此几何下 gated EXPP 相关与 LS-EXPP-I 的解调结果等价；`stci_direct` 略低（SER 0.185 vs 0.182）。它们都比参考便宜（44–57 ms vs 82 ms）但精度差距大，配对差值 −0.530（95% CI [−0.62, −0.43]，排除 0）。

**Direct Search 是结构性失败而非调参不足**：joint 最高仅 6%（20 dB 3%），且 `table:failures` 给出非零的众数延迟误差（production|range −2 样本、production|uniform +11、long_pulse −41），即未调制匹配滤波的峰值系统性地偏离真窗口——这正是 §9.1 预言的 `10·log10(B) = 12 dB` 匹配滤波损失：把 QPSK 块当常数去相关，等于丢弃了块间相位结构。配对差值 −0.970（CI [−1.00, −0.93]）。

**模型不匹配的实际影响**：positive-real 增益下，四个生产求解器（topk / expp_1d / stci_* / direct）的 `supports_positive_real` 为 False——它们拟合的是自由复标量，无法表达 `arg(g) = 0`。按 §4.1 这一点被**显式报告**在 `table:baselines` 的 capability 列与 `table:paired` 中，而不是悄悄旋转增益去迎合。实测影响是：positive-real 下它们的 joint 与 complex 下几乎相同（47% vs 47%），即不匹配在此 SNR 范围内不是主要误差源；主要误差源仍是它们各自的解调能力。Exact ML 与 B1 在两种增益下都 on-model（capability 列为 `on-model`）。

---

## 4. 多假设策略推导

### 4.1 精确窗口分数，以及为什么它不能当低成本筛选

任务书 §5 策略 B 明确指出：

```
s_k = max_{b ∈ Q^B} |b^H c_k|²
```

**已经是每个窗口的精确 profile score**，把它当作低成本筛选方法是没有意义的——算出它就等于解完了那个窗口。策略 B 的真正内容是寻找**可证明的上界** `U_k ≥ J_k`，使得 `U_k` 的计算成本远低于 `J_k`，从而能用 `U_k ≤ incumbent` 安全地剪掉窗口。

「安全」是这里的关键词：上界必须对**所有** `b ∈ Q^B` 成立，剪枝才不改变最终答案。启发式得分不具备这个性质，因此任务书要求「不能将普通启发式评分称为上界」。

### 4.2 四个已证明的上界

设 `c = c_k`、`E_x = ‖x‖²`，任意 `b ∈ Q^B` 的分量都是单位模。完整证明在 `multihypothesis.py` 的模块 docstring 中，此处摘要。

**(B1) 三角不等式界** —— `bound_triangle`

```
|b^H c| = |Σ_r conj(b_r) c_r| ≤ Σ_r |conj(b_r) c_r| = Σ_r |c_r|
⇒  J_k ≤ U1_k := (Σ_r |c_{k,r}|)² / E_x
```

取等当且仅当所有 `c_{k,r}` 共享一个可被 QPSK 对齐的公共相位，即 `arg(c_{k,r}) − φ*` 对每个 `r` 都是 `π/2` 的整数倍。**这是只需块相关的最紧界**，成本 `O(L B)`。

**(B2) Cauchy–Schwarz 界** —— `bound_cauchy_schwarz`

```
|b^H c| ≤ ‖b‖·‖c‖ = √B·‖c‖
⇒  J_k ≤ U2_k := B · Σ_r |c_{k,r}|² / E_x
```

由 Cauchy–Schwarz，`Σ_r |c_r| ≤ √B·‖c‖`，故 **`U1_k ≤ U2_k` 恒成立：(B1) 逐点支配 (B2)**。保留 (B2) 不是为了用它剪枝，而是因为它与**块能量**成正比（见 §4.4），这一点有独立价值。

**(B3) 子集界（带精确余项）** —— `bound_subset`

对任意指标子集 `R ⊆ {0,…,B−1}`，记 `m_R = Σ_{r∈R} q_r` 为 `R` 覆盖的采样点数：

```
|b^H c| ≤ Σ_{r∈R} |c_r| + Σ_{r∈R^c} |c_r|
```

因为 `|x_i| = 1`，尾部可以**逐采样**地用三角不等式加 Cauchy–Schwarz 控制：

```
Σ_{r∈R^c} |c_r| ≤ Σ_{i ∉ supp(R)} |y_{k+i}| ≤ √(M − m_R) · ‖y_k‖
⇒  J_k ≤ U3_k(R) := (Σ_{r∈R} |c_{k,r}| + √(M − m_R)·‖y_k‖)² / E_x
```

`|R| = B/2` 时相关计算量减半——这是策略 B 的成本优势来源。

**(B4) 窗内前缀界（块级分支定界）** —— `branch_and_bound_window`

固定 `b_0…b_{t−1}` 并界住尾部：

```
|b^H c| ≤ |Σ_{r<t} conj(b_r) c_r| + Σ_{r≥t} |c_r|
```

这是 `max_b |b^H c|` 的深度优先剪枝规则，且是**精确**的：界不超过 incumbent 的分支不可能包含最大值点。对正实增益，`Re(b^H c) ≤ |b^H c|`，同一界依然有效。

(B4) 的存在目的是**测量剪枝能带来多少帮助**，而不是替代 `O(B log B)` 的 phase-sweep——后者已经精确且非迭代，远比指数最坏情况的搜索便宜。`max_nodes` 会在最坏情况失控前中止搜索并抛异常，这本身就是发现的一部分。

### 4.3 一个被实测证伪的「上界」

(B3) 的余项有一个**看起来更自然但错误**的写法：把 `√(M − m_R)` 换成 `√(|R^c|)`，理由是「`c` 是 `y_k` 的投影，所以 `‖c_k‖ ≤ ‖y_k‖`」。

这个理由是错的。`S` 的列**正交但不标准正交**：

```
S^H S = diag(q_r) ≠ I_B
```

因此 `‖S^H v‖ ≤ ‖v‖` 一般不成立，`‖c_k‖ ≤ ‖y_k‖` **不成立**（`‖S^H v‖` 最大可达 `√(q_max)·‖v‖`）。错误变体在实测中被违反：**4 dB 下 2881 个窗口中有 97 个**的精确分数超过了该「上界」。

这个证伪被写进模块 docstring 并配了回归测试，因为它正是任务书 §5 警告的那类错误——把一个不成立的界当作上界使用，会让剪枝悄悄丢掉全局最优，而结果看起来仍然「很快很准」。

顺带地，`S` 的这个代数性质也解释了 Stage 1 的恒等式：对单位模 `b`，`b^H S^H X^H X S b = Σ_r q_r|b_r|² = M = E_x`。

### 4.4 三个策略

**策略 A —— 粗筛 + 精确重排序**（`strategy_a_coarse_rerank`）

低成本得分 `s_k` 排序全部窗口，保留 Top-K，**只对这 K 个**用精确的完整记录 profile likelihood 重排序，最终决策 `k̂ = argmax_{k∈K} J_k(b̂_k)`。`s_k` 从不参与最终决策。三种粗得分：

| 粗得分 | 表达式 | 成本 | 性质 |
|---|---|---|---|
| `matched_filter` | `\|x^H P_k^H y\|²` | `O(N log N)` (FFT) | **弱**：`⟨x, y_k⟩ = g Σ_r q_r b_r` 不补偿各块的独立 QPSK 相位，信号项承受约 `10 log₁₀(B)` dB ≈ **12 dB** 的随机游走损失 |
| `stci` | 生产短时相参积累统计量 | `O(L M)` | 中等；积分窗 `max(1, fix(M/50))` 与生产 `stci_coarse` 一致 |
| `block_energy` | `Σ_r \|c_{k,r}\|²` | `O(L M)` | **等于 (B2) 乘 `E_x/B`**，即与一个严格上界成正比 |

`block_energy` 的第三条性质是本阶段最重要的分析发现之一：由 (B2)，`U2_k = B·Σ_r|c_{k,r}|²/E_x`，所以**按块能量排序等价于按上界 (B2) 排序**。这解释了为什么它在 K=1 时就能召回全局最优——它不是一个碰巧有效的启发式，而是一个与已证明的上界成正比的量。相比之下 `matched_filter` 因为 12 dB 的未调制匹配滤波损失，即使 K=16 也不召回。

必须报告 **Candidate Recall@K**：全局最优窗口（由参考扫描找到）是否进入候选集。Recall 是对**全局最优**定义的，不是对真实延迟——因为 §5 问的是「廉价候选集能多接近精确算法」；对真实延迟的召回率一并报告，两者的差异恰好出现在精确算法本身就错的地方。

**策略 B —— 调制感知筛选 + 上界剪枝**（`strategy_b_bound_pruning`）

用 (B3) 的部分块相关做早期剪枝。`bound_subset_stages` 逐块增加 `R_t = {0,…,t−1}` 并测量每个阶段能剪掉多少窗口。这里的预期发现（由数学而非实验决定）是：余项 `√(M − m_R)·‖y_k‖` 在 `m_R` 小时由噪声主导，因此几乎剪不掉任何窗口，直到 `t` 接近 `B`——而那时相关计算量已经等于完整的 `O(L M)`，什么都没省下。基准报告每个阶段的实测松紧度，使这一点可见而非被假定。

**策略 B1 —— 分支定界式全剪枝**（`bound_driven_full_prune`）

用 (B1) 做完整的分支定界：按 `U1_k` 升序处理窗口，维护已求精确分数的 incumbent，一旦 `U1_k ≤ incumbent` 即可停止——因为 (B1) 保证后续窗口的 `J_k` 都不会超过 `U1_k`。这**不是启发式**：它返回的是与全窗口扫描**完全相同**的窗口，只是少解了一部分。

**策略 C —— 顺序多假设**（`strategy_c_sequential`）

同时维护 `K` 个假设，每个假设独立持有窗口位置、调制估计、增益估计与完整记录 profile likelihood。局部细化半径 `Δ = 4`、非极大值抑制最小间隔 `5`、轮数 `2`，全部在运行前固定。**窗口矩阵从不平均**，每个保留的假设都对应一个合法的整数连续窗口。

### 4.5 窗口计数的三分

任务书 §7 要求报告「实际评估的窗口数量」。这个数字必须拆成三个，因为它们回答不同问题，混为一谈会严重误导：

| 量 | 含义 | 成本量级 |
|---|---|---|
| `n_windows_scored` | 用廉价得分打分的窗口数（通常 `= L`；`expp_1d` 的文档化预算是 `2L`） | `O(M)` 相关 |
| `n_windows_exact_solved` | 精确 QPSK 求解的窗口数 | `O(B²)` 或 `O(B log B)` 优化 |
| `n_windows_evaluated` | 结果携带的候选数组长度 | — |

一个方法可以打分全部 `L` 个窗口却仍然很便宜（如果打分是 `O(M)` 的相关而求解是昂贵的优化），所以只报其中一个数会误述其成本。B1 的 `n_windows_evaluated` 等于**已精确求解**的窗口数（因为它的候选就是它解过的那些），而 `n_windows_scored = L`。

相应地，`pruning_ratio` 与 `exact_solve_fraction` **两个都报**：单说「剪枝率」对「数的是哪一侧」是有歧义的，前者是被跳过的比例，后者是仍需精确求解的比例，两者之和为 1。


---

## 5. Candidate Recall 曲线

任务书 §5.1 要求 `K ∈ {1, 2, 4, 8, 16, 32, 64}` 全部评估，并以全窗口 Exact ML 为参考。「一个有价值的方法应当在远小于 `L` 个候选窗口的情况下，仍然保留较高的全局最优候选召回率。」

`L = 2881`（`production`），因此 `K = 64` 已经是 `L` 的 **2.2%**，`K = 1` 是 **0.035%**。

下面的 `table:recall_at_k` 范围是 **`production|range`**（多假设只在 3 个配置上评估，见 §10.1）。表后的结论段落另外给出**全 60 个多假设 cell 上的最小召回**，两个尺度不能混读：在 production 上读到 100% 的粗得分，在 `short_tail` 的 −4 dB 上可能只有 0.94。

<!-- TABLE:recall_at_k -->

**complex gain, -4 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 2.0% | 4.0% | 7.0% | 18.0% | 35.0% | 52.0% | 58.0% |
| A / stci | 12.0% | 24.0% | 46.0% | 74.0% | 97.0% | 100.0% | 100.0% |
| A / block_energy | 98.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 81.0% | 87.0% | 93.0% | 96.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 95.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**complex gain, 0 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 1.0% | 5.0% | 10.0% | 22.0% | 36.0% | 53.0% | 78.0% |
| A / stci | 34.0% | 52.0% | 79.0% | 98.0% | 100.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 98.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**complex gain, 4 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 3.0% | 6.0% | 20.0% | 34.0% | 48.0% | 67.0% | 92.0% |
| A / stci | 47.0% | 69.0% | 98.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**complex gain, 8 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 3.0% | 3.0% | 6.0% | 14.0% | 34.0% | 56.0% | 81.0% |
| A / stci | 72.0% | 91.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**complex gain, 12 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 3.0% | 4.0% | 10.0% | 20.0% | 35.0% | 58.0% | 83.0% |
| A / stci | 85.0% | 99.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**complex gain, 20 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 3.0% | 5.0% | 13.0% | 24.0% | 37.0% | 54.0% | 81.0% |
| A / stci | 99.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**positive-real gain, -4 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 1.0% | 3.0% | 6.0% | 15.0% | 35.0% | 59.0% | 65.0% |
| A / stci | 14.0% | 24.0% | 48.0% | 81.0% | 97.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 84.0% | 91.0% | 95.0% | 97.0% | 99.0% | 100.0% | 100.0% |
| C / sequential | 97.0% | 99.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**positive-real gain, 0 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 0.0% | 1.0% | 10.0% | 16.0% | 36.0% | 62.0% | 77.0% |
| A / stci | 34.0% | 54.0% | 73.0% | 93.0% | 100.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 97.0% | 99.0% | 99.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**positive-real gain, 4 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 6.0% | 10.0% | 13.0% | 28.0% | 40.0% | 59.0% | 82.0% |
| A / stci | 49.0% | 71.0% | 97.0% | 99.0% | 100.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**positive-real gain, 8 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 3.0% | 4.0% | 11.0% | 18.0% | 36.0% | 55.0% | 85.0% |
| A / stci | 76.0% | 88.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**positive-real gain, 12 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 4.0% | 8.0% | 14.0% | 20.0% | 34.0% | 57.0% | 88.0% |
| A / stci | 91.0% | 99.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**positive-real gain, 20 dB**

| strategy | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / matched_filter | 2.0% | 7.0% | 14.0% | 25.0% | 39.0% | 55.0% | 78.0% |
| A / stci | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| A / block_energy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B / subset bound | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| C / sequential | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| **B1 branch-and-bound** (no K; bound decides) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

<!-- /TABLE:recall_at_k -->

![Recall@K 曲线](figures/recall_at_k.png)

**图 7**：Candidate Recall@K vs `K`（对数横轴），按增益模型 × SNR 分面。Recall 定义为**对精确扫描的全局最优**的召回。绿色点线是 B1 分支定界——它没有 `K`（界决定它解多少窗口），因此是其余曲线需要达到的水平线；黑色细线是 `recall = 1`。

![剪枝与召回](figures/pruning_and_recall.png)

**图 8**：B1 的两面必须一起读——左：它仍需精确求解的窗口比例（对数纵轴）；右：剪枝之后答案是否还在。极小的求解比例只有在召回保持为 1 时才有意义；丢掉最优的剪枝只是「又便宜又错」。任务书 §7 要求区分「全局最优 / 候选集内最优 / 启发式召回率 / 实际实验性能」，本图正是把前两者的关系画出来。

<!-- TABLE:multihypothesis_cost -->

| SNR (dB) | L | windows solved exactly | solve fraction | recall of the global optimum | joint success | B1 runtime | exact ML runtime | bound looseness at the optimum | bound rank |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -4 | 2881 | 1.5 | 0.000531066 | 100.0% | 88.0% | 2.6 ms | 74.4 ms | -- | -- |
| 0 | 2881 | 1.0 | 0.000347102 | 100.0% | 100.0% | 2.6 ms | 80.8 ms | -- | -- |
| 4 | 2881 | 1.0 | 0.000347102 | 100.0% | 100.0% | 2.6 ms | 82.1 ms | -- | -- |
| 8 | 2881 | 1.0 | 0.000347102 | 100.0% | 100.0% | 2.6 ms | 77.7 ms | -- | -- |
| 12 | 2881 | 1.0 | 0.000347102 | 100.0% | 100.0% | 2.6 ms | 78.4 ms | -- | -- |
| 20 | 2881 | 1.0 | 0.000347102 | 100.0% | 100.0% | 2.6 ms | 79.5 ms | -- | -- |

<!-- /TABLE:multihypothesis_cost -->

![上界松紧度](figures/bound_tightness.png)

**图 9**：上界在**全局最优窗口处**的松紧度（左，`U/J`，对数纵轴）与它给最优窗口的排名（右）。一个上界只有在最优窗口处足够紧才对剪枝有用：一个有效但大 50 倍的界什么也剪不掉。左图同时画出 (B3) 的子集界与 `block_energy`（∝ (B2)），使 (B1) 支配 (B2)、(B3) 远松于两者的理论结论可被实测检验。

**哪种粗得分在最小 K 下达到最高 recall**：`block_energy`（策略 A）与 `sequential`（策略 C）在 **K=1 即接近 1.0**（图 7 中几乎与 B1 的水平虚线重合）。但「接近」必须量化，且两个尺度给出的答案不同：在 `production|range`（上表）上 `block_energy` K=1 只有 −4 dB complex 是 98.0%、其余全为 100%；而在**全 36 个多假设 cell 上取最小值**，`block_energy` K=1 在 SNR ≥ 0 dB 恒为 **1.000**、−4 dB 最低 **0.940**（`short_tail`），K ≥ 4 则全 cell 全 SNR 都是 1.000。`sequential` K=1 同样：≥ 0 dB 最低 0.990、−4 dB 最低 0.890，K ≥ 4 恒为 1.000。`subset_bound`（策略 B）K=1 在 production 上是 81–100%，但全 cell 最小值只有 **0.580**（−4 dB）/ 0.800（≥ 0 dB），K=16 才接近 1.0（最小 0.990）、K=32 才恒为 1.000；`stci` 需 K=32（最小 0.990）到 K=64（恒 1.000）；而 `matched_filter` **即使 K=64，全 cell 最小召回仍只有 0.470（−4 dB）/ 0.510（≥ 0 dB）**，在 production 上是 58–92%。`block_energy` 的成功不是巧合：`Σ_r |c_{k,r}|²` 正比于上界 (B2)，而全局最优窗口的块能量最大，故 K=1 在绝大多数 cell 上即召回（低 SNR 下偶尔失手，如上）；`matched_filter` 的失败 likewise 是 §9.1 的 12 dB 损失在候选生成上的体现。

**B1 的求解比例**：`table:multihypothesis_cost` 给出 production|range|complex 上 exact solve fraction = 1/2881 ≈ 0.000347（−4 dB 为 1.5/2881），recall 恒为 100%，joint 与 Exact ML 相同（−4 dB 88%、其余 100%）。这是**精确保证**而非启发式：(B1) 是证明过的上界，被剪掉的窗口不可能含全局最优。

**(B3) 是否如理论预期几乎不能剪枝**：是。`subset_bound` 用部分块相关性加余项项界 (B3)，图 9 左显示它在最优窗口处比 (B1)/(B2) 松得多；实测在 production 上需 K=16 才到 1.0，而全 cell 最小召回在 K=16 仍为 0.990、K=32 才恒为 1.000——即单靠 (B3) 的界无法把候选压到 1。这与 §4.2 的证明一致：(B3) 的余项 `√(M−m_R)·‖y_k‖` 在只看了少数块时主导，界因此过松。

**负面结果**：recall 是对**精确扫描的全局最优**度量的（§5 的定义），不是对真延迟；在 Exact ML 自身 joint 不足的 cell（如 −4 dB）上，recall=1 只意味着「与参考选了同一个窗口」，不意味着答对。必须补充一个实测事实：本阶段结果同时记录了 `recalled_true_delay`，而它与 `recalled_global_optimum` 在**每一个 (cell, 方法) 上都相等**——因为参考的延迟命中除一个 cell 外全是 100%，全局最优窗口就是真窗口。所以这个定义上的区别在本次实验里**没有造成实际差异**；但它仍是区别，一旦参考在某个 cell 上选错窗口，两者就会分离，因此两个量都存下来而不是只存一个。低 SNR 下 `matched_filter` 与 `stci` 的 recall 退化更甚（图 7 左列），说明粗得分的排序能力随 SNR 下降，小 K 在低 SNR 更不够用。

---

## 6. 准确率与运行时间对比

任务书 §7 要求每个方法报告渐近复杂度、实际运行时间、实际评估窗口数、内存复杂度、对 `N/M/B/K` 的依赖。

复杂度表（`ASYMPTOTIC_COMPLEXITY`）对每个方法族记录五项：`time`、`memory`、`depends_on{L,M,B,K}`、`windows_scored`、`windows_exact_solved`。方法名到复杂度族的映射由 `complexity_family()` 完成，其中策略 A（多种粗得分）与策略 C（多种细化预算）共享同一成本表达式，故用 `mh_A_*` / `mh_C_*` 通配；`mh_B_subset_bound` 与 `mh_B1_branch_and_bound` 成本不同，各自成族。`method_catalogue()` 对任何映射不到复杂度族的方法**抛 KeyError**——§7 要求每个被报告的方法都有渐近成本，这个约束由代码强制而非靠人记得。

下表把渐近成本与实测成本并列（`table:cost` 的范围是 **`production|range|complex|4 dB`**，与其他成本表一致）：

<!-- TABLE:cost -->

| method | asymptotic time | asymptotic memory | windows scored (theory) | solved exactly (theory) | scored (measured) | solved (measured) | runtime mean | P50 | P95 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| exact\_ml\_full\_window | O(L M) block correlations + O(L B) (positive real) or O(L B^2) (complex) | O(chunk * B^2) with chunked evaluation; O(L B) for the correlations | L | L | 2881 | 2881 | 82.1 ms | 76.7 ms | 108.0 ms |
| topk\_candidate\_search | O(L M) STCI + am_iter * ( O(L M) EXPP + O(top_k * (M B_per_sample + inner * M)) LS-EXPP-I ) | O(L M) sliding-window matrix | L + am_iter * (2 * search_half + 1) | 0 | 2932 | 0 | 164.4 ms | 157.7 ms | 196.9 ms |
| expp\_1d | O(L M) STCI + O(L M) gated EXPP correlations + T projected-gradient steps with simplex projection O(L log L) | O(L M) sliding-window matrix + O(L) distribution | 2 L | 0 | 5762 | 0 | 57.4 ms | 54.7 ms | 76.1 ms |
| stci\_ls\_expp | O(L M) STCI + O(outer * inner * M) LS-EXPP-I | O(L M) sliding-window matrix | L | 0 | 2881 | 0 | 47.1 ms | 44.5 ms | 61.4 ms |
| stci\_direct | O(L M) STCI + O(M) demodulation | O(L M) sliding-window matrix | L | 0 | 2881 | 0 | 44.3 ms | 41.7 ms | 56.5 ms |
| direct\_search | O(L M) matched filter + O(M) demodulation | O(L M) sliding-window matrix | L | 0 | 2881 | 0 | 11.1 ms | 10.6 ms | 15.0 ms |
| mh\_B1\_branch\_and\_bound | O(L M + L B) for all block correlations and bound (B1) + O(n_solved * B^2) exact solves, n_solved << L in practice | O(L B) correlations + O(L) bounds | L | adaptive, measured | 2881 | 1 | 2.6 ms | 2.5 ms | 3.3 ms |
| mh\_A\_matched\_filter\_K1 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 1 | 1.8 ms | 1.7 ms | 2.5 ms |
| mh\_A\_matched\_filter\_K2 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 2 | 1.7 ms | 1.6 ms | 2.3 ms |
| mh\_A\_matched\_filter\_K4 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 4 | 1.8 ms | 1.7 ms | 2.4 ms |
| mh\_A\_matched\_filter\_K8 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 8 | 2.1 ms | 1.9 ms | 3.0 ms |
| mh\_A\_matched\_filter\_K16 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 16 | 2.5 ms | 2.3 ms | 3.2 ms |
| mh\_A\_matched\_filter\_K32 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 32 | 3.2 ms | 3.1 ms | 4.5 ms |
| mh\_A\_matched\_filter\_K64 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 64 | 5.0 ms | 4.7 ms | 6.8 ms |
| mh\_A\_stci\_K1 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 1 | 43.1 ms | 40.2 ms | 60.0 ms |
| mh\_A\_stci\_K2 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 2 | 43.6 ms | 40.3 ms | 60.9 ms |
| mh\_A\_stci\_K4 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 4 | 43.9 ms | 40.9 ms | 58.0 ms |
| mh\_A\_stci\_K8 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 8 | 45.6 ms | 43.8 ms | 58.5 ms |
| mh\_A\_stci\_K16 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 16 | 47.7 ms | 45.2 ms | 63.7 ms |
| mh\_A\_stci\_K32 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 32 | 49.1 ms | 46.3 ms | 63.0 ms |
| mh\_A\_stci\_K64 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 64 | 52.1 ms | 49.3 ms | 66.1 ms |
| mh\_A\_block\_energy\_K1 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 1 | 3.2 ms | 3.0 ms | 4.0 ms |
| mh\_A\_block\_energy\_K2 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 2 | 2.9 ms | 2.9 ms | 3.8 ms |
| mh\_A\_block\_energy\_K4 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 4 | 3.0 ms | 2.9 ms | 4.0 ms |
| mh\_A\_block\_energy\_K8 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 8 | 3.3 ms | 3.2 ms | 4.1 ms |
| mh\_A\_block\_energy\_K16 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 16 | 3.7 ms | 3.7 ms | 4.4 ms |
| mh\_A\_block\_energy\_K32 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 32 | 4.5 ms | 4.3 ms | 5.8 ms |
| mh\_A\_block\_energy\_K64 | coarse score (matched filter O(N log N), STCI O(L M), block energy O(L M)) + O(K M + K B^2) exact re-ranking | O(L) scores + O(K B^2) chunked re-ranking | L | K | 2881 | 64 | 6.2 ms | 5.9 ms | 7.8 ms |
| mh\_B\_subset\_bound\_K1 | O(L q_R) partial correlations with q_R = sum of the subset block lengths + O(L) bound + O(K M + K B^2) exact re-ranking | O(L) bound + O(K B^2) | L | K | 2881 | 1 | 2.2 ms | 2.1 ms | 2.8 ms |
| mh\_B\_subset\_bound\_K2 | O(L q_R) partial correlations with q_R = sum of the subset block lengths + O(L) bound + O(K M + K B^2) exact re-ranking | O(L) bound + O(K B^2) | L | K | 2881 | 2 | 2.3 ms | 2.2 ms | 2.8 ms |
| mh\_B\_subset\_bound\_K4 | O(L q_R) partial correlations with q_R = sum of the subset block lengths + O(L) bound + O(K M + K B^2) exact re-ranking | O(L) bound + O(K B^2) | L | K | 2881 | 4 | 2.4 ms | 2.3 ms | 3.0 ms |
| mh\_B\_subset\_bound\_K8 | O(L q_R) partial correlations with q_R = sum of the subset block lengths + O(L) bound + O(K M + K B^2) exact re-ranking | O(L) bound + O(K B^2) | L | K | 2881 | 8 | 2.5 ms | 2.4 ms | 3.2 ms |
| mh\_B\_subset\_bound\_K16 | O(L q_R) partial correlations with q_R = sum of the subset block lengths + O(L) bound + O(K M + K B^2) exact re-ranking | O(L) bound + O(K B^2) | L | K | 2881 | 16 | 3.0 ms | 2.8 ms | 3.8 ms |
| mh\_B\_subset\_bound\_K32 | O(L q_R) partial correlations with q_R = sum of the subset block lengths + O(L) bound + O(K M + K B^2) exact re-ranking | O(L) bound + O(K B^2) | L | K | 2881 | 32 | 3.8 ms | 3.6 ms | 4.8 ms |
| mh\_B\_subset\_bound\_K64 | O(L q_R) partial correlations with q_R = sum of the subset block lengths + O(L) bound + O(K M + K B^2) exact re-ranking | O(L) bound + O(K B^2) | L | K | 2881 | 64 | 5.3 ms | 5.1 ms | 6.7 ms |
| mh\_C\_sequential\_K1 | coarse score + O(rounds * K * (2 Delta + 1) * (M + B^2)) exact refinement | O(L) scores + O(L) hypothesis map | L | K + rounds * K * (2 Delta + 1) | 2881 | 19 | 46.5 ms | 42.8 ms | 57.7 ms |
| mh\_C\_sequential\_K2 | coarse score + O(rounds * K * (2 Delta + 1) * (M + B^2)) exact refinement | O(L) scores + O(L) hypothesis map | L | K + rounds * K * (2 Delta + 1) | 2881 | 30 | 49.2 ms | 45.1 ms | 65.9 ms |
| mh\_C\_sequential\_K4 | coarse score + O(rounds * K * (2 Delta + 1) * (M + B^2)) exact refinement | O(L) scores + O(L) hypothesis map | L | K + rounds * K * (2 Delta + 1) | 2881 | 55 | 52.0 ms | 48.0 ms | 70.9 ms |
| mh\_C\_sequential\_K8 | coarse score + O(rounds * K * (2 Delta + 1) * (M + B^2)) exact refinement | O(L) scores + O(L) hypothesis map | L | K + rounds * K * (2 Delta + 1) | 2881 | 100 | 55.5 ms | 52.7 ms | 69.9 ms |
| mh\_C\_sequential\_K16 | coarse score + O(rounds * K * (2 Delta + 1) * (M + B^2)) exact refinement | O(L) scores + O(L) hypothesis map | L | K + rounds * K * (2 Delta + 1) | 2881 | 189 | 60.8 ms | 56.0 ms | 79.6 ms |
| mh\_C\_sequential\_K32 | coarse score + O(rounds * K * (2 Delta + 1) * (M + B^2)) exact refinement | O(L) scores + O(L) hypothesis map | L | K + rounds * K * (2 Delta + 1) | 2881 | 365 | 69.3 ms | 65.0 ms | 86.0 ms |
| mh\_C\_sequential\_K64 | coarse score + O(rounds * K * (2 Delta + 1) * (M + B^2)) exact refinement | O(L) scores + O(L) hypothesis map | L | K + rounds * K * (2 Delta + 1) | 2881 | 717 | 91.9 ms | 87.4 ms | 109.7 ms |

<!-- /TABLE:cost -->

![成本-精度权衡](figures/cost_vs_accuracy.png)

**图 10**：任务书 §2 目标 B 的核心问题一图作答。横轴是实测的单记录墙钟时间（对数），纵轴是联合成功率，**标记面积编码精确求解的窗口数**（每个都是一次昂贵的 QPSK 优化）。因此一个位于左下且标记很小的点，是真正更便宜的答案，而不是把工作移进了共享预计算。黑色十字线是 Exact ML 参考——§2 禁止把它当作待超越的竞争者，本图关心的是哪些方法用更少的代价坐在它附近。

![窗口预算](figures/window_budget.png)

**图 11**：打分的窗口数 vs 精确求解的窗口数（symlog 横轴）。黑色虚线是 `L`，任何方法都不应越过。打分一个窗口是 `O(M)` 相关，精确求解一个窗口是一次 QPSK 优化——只报其中一个数会误述成本（§4.5）。

![运行时百分位](figures/runtime_percentiles.png)

**图 12**：运行时的均值、P50 与 P95（§4.2 明确点名 P50/P95）。只看均值会掩盖「固定预算的方法」与「成本依赖数据的方法」之间的区别——策略 C 围绕它找到的窗口做细化，其尾部正是这一点显形的地方。

**Pareto 前沿**（图 10–12，横轴实测墙钟、marker 面积=精确求解窗口数）：`mh_B1_branch_and_bound`（2.6 ms、解 1 窗、recall 1.0、joint 与参考同）与 `mh_A_block_energy_K1`（3.2 ms、解 1 窗、recall 1.0）在前沿上；`mh_A_matched_filter_K1` 更便宜（1.8 ms）但 recall 仅 0.01–0.03，精度不够故不在前沿；`topk_candidate_search`（164.4 ms、joint 1.0）被 Exact ML（82.1 ms、joint 1.0）**支配**——同精度更贵。

**B1 相对 Exact ML 的加速比**：82.12 / 2.65 ≈ **31.0×**（mean），P50 76.70/2.52 ≈ 30.4×、P95 108.01/3.32 ≈ 32.5×。加速的来源是把精确 QPSK 求解从 2881 个窗口降到 1 个；廉价的 O(L·M) 块相关打分仍然全做（scored = 2881），故加速上限受打分成本约束。

**这个 31.0× 只对 complex 增益成立**，而这一点必须说清楚，否则它会被读成一个通用加速比。把同一批 cell 按增益模型分开统计，B1 的加速比在 complex 下为 `production` 27.7–31.2×、`short_tail` 22.6–23.0×、`long_pulse` 57.8–64.8×（`M=640, B=32` 使逐窗口精确求解最贵，故省得最多），而在 positive-real 下只有 **1.3–1.7×**。原因不是 B1 变差了，而是正实增益的逐窗口求解本来就是闭式投影（全窗口 Exact ML 仅 2.6 ms），把它从 2881 次降到 1 次省不出多少；此时总成本几乎全是被两者共用的 O(L·M) 块相关。换句话说：**B1 消除的是「昂贵的逐窗口离散求解」这一项，而 positive-real 下这一项本来就不昂贵**。这也解释了为什么两个增益模型的 joint 与延迟命中在 B1 下都与参考逐记录相同（差值恰为 0.0）但成本收益差一个数量级。

**策略 A 的性价比**（本段成本数字均取 `production|range|complex`，与上方成本表同为 4 dB；召回另外标注全 60 个多假设 cell 上的最小值）：`block_energy` 在 **K=1** 即最优性价比（3.2 ms、解 1 窗、recall 1.000）；在 ≥0 dB 增大 K 只增加精确求解数而不改善 recall（K=64 要 5.9–6.2 ms、解 64 窗，recall 仍 1.000）。**唯一例外是 −4 dB**：那里 K=1 的召回降到 0.980（全 60 个 cell 上最低 0.940），K=64 才回到 1.000——即低 SNR 下多买候选确实买到了召回，但代价是 64 倍的精确求解。`matched_filter` 全 K 范围 recall 都不足（K=64 在全 60 个 cell 上的最低召回也只有 0.51 / −4 dB 0.47）；`stci` 粗得分本身要 40–52 ms，约为一次全窗口扫描（74–82 ms）的一半到三分之二，尚未开始精确求解就已花掉大半预算；两者都不如 `block_energy`。策略 C 的 `sequential` K=1 召回在 production 上 ≥0 dB 为 1.000（−4 dB 0.950；全 60 个 cell 的最小值是 0.990 / 0.890），但其细化预算固定要解 19 个窗口，成本 42–46 ms，比 B1 高一个数量级。

**诚实的限制**：所有多假设变体的 `windows_scored` 都是 L=2881——它们省的是**精确求解**，不是**打分**。若连 O(L·M) 打分也要省（例如真正的亚线性窗口搜索），本阶段没有做到，列为 §10.1 的局限。

---

## 7. SNR 性能曲线

<!-- TABLE:baselines_hit_vs_snr -->

_Delay exact hit rate (%)_

**complex gain**

| method | -4 dB | 0 dB | 4 dB | 8 dB | 12 dB | 20 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exact\_ml\_full\_window | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| topk\_candidate\_search | 16.0% | 88.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| expp\_1d | 12.0% | 34.0% | 47.0% | 72.0% | 85.0% | 99.0% |
| stci\_ls\_expp | 12.0% | 34.0% | 47.0% | 72.0% | 85.0% | 99.0% |
| stci\_direct | 12.0% | 34.0% | 47.0% | 72.0% | 85.0% | 99.0% |
| direct\_search | 2.0% | 1.0% | 3.0% | 3.0% | 3.0% | 3.0% |

**positive-real gain**

| method | -4 dB | 0 dB | 4 dB | 8 dB | 12 dB | 20 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exact\_ml\_full\_window | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| topk\_candidate\_search | 15.0% | 90.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| expp\_1d | 14.0% | 34.0% | 49.0% | 76.0% | 91.0% | 100.0% |
| stci\_ls\_expp | 14.0% | 34.0% | 49.0% | 76.0% | 91.0% | 100.0% |
| stci\_direct | 14.0% | 34.0% | 49.0% | 76.0% | 91.0% | 100.0% |
| direct\_search | 1.0% | 0.0% | 6.0% | 3.0% | 4.0% | 2.0% |

<!-- /TABLE:baselines_hit_vs_snr -->

<!-- TABLE:baselines_joint_vs_snr -->

_Joint success rate (%)_

**complex gain**

| method | -4 dB | 0 dB | 4 dB | 8 dB | 12 dB | 20 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exact\_ml\_full\_window | 88.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| topk\_candidate\_search | 9.0% | 88.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| expp\_1d | 8.0% | 33.0% | 47.0% | 72.0% | 85.0% | 99.0% |
| stci\_ls\_expp | 8.0% | 33.0% | 47.0% | 72.0% | 85.0% | 99.0% |
| stci\_direct | 5.0% | 31.0% | 47.0% | 72.0% | 85.0% | 99.0% |
| direct\_search | 0.0% | 1.0% | 3.0% | 3.0% | 3.0% | 3.0% |

**positive-real gain**

| method | -4 dB | 0 dB | 4 dB | 8 dB | 12 dB | 20 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exact\_ml\_full\_window | 91.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| topk\_candidate\_search | 10.0% | 89.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| expp\_1d | 8.0% | 33.0% | 49.0% | 76.0% | 91.0% | 100.0% |
| stci\_ls\_expp | 8.0% | 33.0% | 49.0% | 76.0% | 91.0% | 100.0% |
| stci\_direct | 7.0% | 33.0% | 49.0% | 76.0% | 91.0% | 100.0% |
| direct\_search | 0.0% | 0.0% | 6.0% | 3.0% | 4.0% | 2.0% |

<!-- /TABLE:baselines_joint_vs_snr -->

图 1（延迟命中率）、图 2（联合成功率）、图 3（增益 NMSE）与图 7（Recall@K 的 SNR 分面）共同构成 SNR 性能的完整画面。三种指标读法不同，且**必须一起读**：

- 命中率与联合成功率的差距 = 解调代价。延迟对了但符号错，说明窗口选对而增益/相位估计失败；
- 增益 NMSE 相对 `σ²/(E_x|g|²)` 斜率参考线的偏离 = 偏差而非噪声。跟住斜率的方法是噪声受限的，压平的方法有系统性偏差；
- Recall@K 的 SNR 分面 = 候选生成的难度如何随 SNR 变化。粗得分在低 SNR 下的排序能力决定了小 `K` 是否够用。

一个方法论要点：`gain_nmse` 的**理论地板**是 `σ²/(E_x|g|²)`，而一个常见的实现错误会让它恒等于约 `E|1−q|² = 2`（`q` 是全局 QPSK gauge 旋转）。这类错误的特征是「数值看起来像个合理的 NMSE，但与 SNR 无关」。本阶段发现并修复了一个同源错误（见 §10.2），并有专门的回归测试同时覆盖「答案正确时 NMSE 在地板附近」与「窗口错误时 NMSE 必须变大」两侧——只测前者无法区分一个恒返回小值的坏指标。

**SNR 门槛**（joint 达 100% 所需 SNR）。`table:baselines_joint_vs_snr` 的范围是 **`production|range`**，据此：Exact ML **0 dB**（complex 与 positive-real 同）；Top-K **4 dB**；1D-EXPP / stci_ls_expp / stci_direct 在 20 dB 才到 99–100%（complex 99%、positive-real 100%），即门槛≈ **20 dB**；Direct Search **永不达到**（此配置最高 6% @4 dB positive-real）。但把 18 个 (配置, 延迟, 增益) 组合全部数一遍，门槛并不是单一数字：**Exact ML** 为 −4 dB（1 个组合）/ 0 dB（13 个）/ 4 dB（4 个，即 `fast_modulation` 与 `nyquist_fs` 的两种增益）；**Top-K** 为 4 dB（8 个）/ 8 dB（9 个）/ **20 dB（1 个，`long_pulse|range|complex`）**；**1D-EXPP 与两个 STCI 变体**三者完全同步——10 个组合门槛 20 dB，另外 **8 个组合在整个 SNR 网格上从未达到 100%**（`fast_modulation`×2、`long_pulse`×4、`production|range|complex`、`short_tail|range|complex`，即 `B` 或 `M` 较大的组合）；**Direct Search** 在 18/18 个组合上都未达到，全网格最高 joint 仅 8.0%（`slow_modulation|range|complex|4 dB`）。

**低 SNR 下的排序**（`production|range`, −4 dB, complex）：Exact ML 88% ≫ Top-K 9% > 1D-EXPP 8% ≈ stci_ls_expp 8% > stci_direct 5% > Direct Search 0%。Top-K 在 −4 dB 的崩塌（9% vs 参考 88%）说明它的候选生成在低 SNR 下漏掉真窗口，而参考的全窗口精确扫描不会——这是「候选集方法」与「全扫描」在低 SNR 的本质差距。这个排序在不同配置上会重排：`nyquist_fs`（M=160）上 Top-K 与参考的差距缩小到 −0.41，`fast_modulation`（B=32）上只有 −0.23，因为参考自身在那些 cell 上也不完美（§9），天花板被拉低了。

**正实与复增益的差异**：joint 上差异很小（−4 dB：91% vs 88%；其余 SNR 两者同），说明增益模型的选择不是精度的主要杠杆；但**运行时间差约 30×**（2.6 vs 82.1 ms），因为正实的闭式投影免去 QPSK 离散搜索。增益 NMSE 上正实略低（无全局 gauge 歧义，§9.2）。Direct Search 在 positive-real 下甚至更差（20 dB 2% vs 3%），进一步印证其失败来自匹配滤波而非增益模型。

---

## 8. 内存测量

任务书 §4.2 要求峰值内存。测量方式有三个要点，都影响数字的可解释性：

1. **每个相位一个独立子进程。** 进程高水位是单调的，在一个解释器里同时测基线与多假设会对两者都报 `max(peak_baselines, peak_multihypothesis)`，从而掩盖究竟哪个相位在分配内存。
2. **减去解释器 + 导入的地板。** 单独测一次「只导入 numpy 与本项目」的峰值，从各相位中减掉，剩下的才是**算法本身**分配的内存。
3. **来源被记录，而不是隐含。** Windows 上用 `psutil` 的 `peak_wset`（工作集峰值），POSIX 上用 `ru_maxrss`；如果都不可用则退化到当前 RSS 或 `tracemalloc`，且**字符串说明测量的是哪个量**。退化到当前 RSS 时会显式标注 `(CURRENT, not a peak)`——把一个非峰值当峰值报是内存测量最常见的失真。

主导项是滑窗矩阵 `L · M · itemsize(complex128)`。对 `production`：`2881 × 320 × 16 B ≈ 14.1 MiB`；对 `long_pulse`：`2561 × 640 × 16 B ≈ 25.0 MiB`。这个矩阵被所有扫描全部窗口的方法共享，因此它决定的是 `O(L M)` 的**内存**缩放，而不是某个方法的特性。

<!-- TABLE:memory -->

_Measured as: psutil memory_info().peak_wset (Windows working-set peak); interpreter + imports floor 33.1 MiB subtracted from the attributable column; isolation: one fresh subprocess per (config, gain model, phase)._

| config \\| gain | phase | process peak | attributable to the algorithm | $L \cdot M \cdot$ itemsize(complex128) | geometry |
| --- | --- | ---: | ---: | ---: | --- |
| `long_pulse\|complex` | baselines | 321.5 MiB | 288.5 MiB | 25.0 MiB | L=2561, M=640, B=32 |
| `long_pulse\|complex` | multihypothesis | 230.4 MiB | 197.3 MiB | 25.0 MiB | L=2561, M=640, B=32 |
| `long_pulse\|positive_real` | baselines | 320.8 MiB | 287.7 MiB | 25.0 MiB | L=2561, M=640, B=32 |
| `long_pulse\|positive_real` | multihypothesis | 225.8 MiB | 192.7 MiB | 25.0 MiB | L=2561, M=640, B=32 |
| `production\|complex` | baselines | 267.3 MiB | 234.2 MiB | 14.1 MiB | L=2881, M=320, B=16 |
| `production\|complex` | multihypothesis | 211.6 MiB | 178.5 MiB | 14.1 MiB | L=2881, M=320, B=16 |
| `production\|positive_real` | baselines | 265.8 MiB | 232.7 MiB | 14.1 MiB | L=2881, M=320, B=16 |
| `production\|positive_real` | multihypothesis | 211.0 MiB | 177.9 MiB | 14.1 MiB | L=2881, M=320, B=16 |

<!-- /TABLE:memory -->

![峰值内存](figures/peak_memory.png)

**图 13**：各相位的峰值内存（每根柱来自一个独立子进程），红色横线是 `L·M·itemsize(complex128)` 的滑窗矩阵理论值。注意两者**并不接近**——实测 attributable 峰值是矩阵理论值的约 11–16×，见下段讨论；图把它们并排正是为了让这个差距可见，而不是为了印证某个预设的主导项。

实测 attributable 峰值（减去 33.1 MiB 解释器+导入地板）：production baselines **234.2 MiB** / multihypothesis **178.5 MiB**；long_pulse baselines **288.5 MiB** / multihypothesis **197.3 MiB**。而 `L·M·itemsize(complex128)` 只有 production 14.1 MiB、long_pulse 25.0 MiB——**实测是理论单矩阵项的约 16× / 11.5×，两者不接近**。

这个差距必须如实解释而非掩盖。§7 的 `O(L·M)` 内存复杂度描述的是**一份**滑窗矩阵；而 `peak_wset` 是**整个进程**的 working-set 高水位，包含：六个基线各自分配的 O(L·M) 矩阵副本（baselines 相位 234 MiB > multihypothesis 相位 178 MiB 正说明多份副本在累积）、FFT/相关运算的临时数组、numpy 与分配器的碎片页。因此「内存由单份窗口矩阵主导」的说法**不成立**；成立的说法是：内存随 L·M 线性增长（long_pulse 的 L·M 更大、实测也更大），但比例常数远大于 1 份矩阵，因为进程同时持有多份副本与库开销。任何声称「只需 14 MiB」的表述都会低估真实占用约一个数量级。

---

## 9. 失败案例

任务书 §12 第 12 项要求报告失败案例与局限性。下表由 `stage3a_report.py` **自动找出**三类失败，而不是靠人回忆——一份只列出作者记得的失败的报告不是证据：

1. **参考算法自身未达联合成功的 cell**：这给任何更便宜的方法设定了上限，也标出模型或 SNR 的真实困难区；
2. **延迟误差众数非零的方法**：这是**系统性偏差**而非偶发失误，通常意味着算法有一个固定的错误倾向（例如 STCI 积分窗与真实块边界不对齐）；
3. **最高 SNR 下增益 NMSE 仍高于 0.2 的方法**：在 20 dB 且窗口正确时，增益估计是噪声受限的，应远低于此值；仍高说明窗口错了或增益模型不匹配。

<!-- TABLE:failures -->

| failure mode | cell | method | observation | detail |
| --- | --- | --- | --- | --- |
| reference not perfect | production\|range\|complex\|-4 | exact\_ml\_full\_window | joint success 88.0% | 0.880 [0.820, 0.940] |
| reference not perfect | production\|range\|positive_real\|-4 | exact\_ml\_full\_window | joint success 91.0% | 0.910 [0.850, 0.960] |
| reference not perfect | production\|uniform\|complex\|-4 | exact\_ml\_full\_window | joint success 89.0% | 0.890 [0.820, 0.950] |
| reference not perfect | production\|uniform\|positive_real\|-4 | exact\_ml\_full\_window | joint success 92.0% | 0.920 [0.860, 0.970] |
| reference not perfect | fast_modulation\|range\|complex\|-4 | exact\_ml\_full\_window | joint success 24.0% | 0.240 [0.160, 0.330] |
| reference not perfect | fast_modulation\|range\|complex\|0 | exact\_ml\_full\_window | joint success 94.0% | 0.940 [0.890, 0.980] |
| reference not perfect | fast_modulation\|range\|positive_real\|-4 | exact\_ml\_full\_window | joint success 25.0% | 0.250 [0.170, 0.340] |
| reference not perfect | fast_modulation\|range\|positive_real\|0 | exact\_ml\_full\_window | joint success 96.0% | 0.960 [0.920, 0.990] |
| reference not perfect | slow_modulation\|range\|complex\|-4 | exact\_ml\_full\_window | joint success 99.0% | 0.990 [0.970, 1.000] |
| reference not perfect | nyquist_fs\|range\|complex\|-4 | exact\_ml\_full\_window | joint success 41.0% | 0.410 [0.310, 0.500] |
| reference not perfect | nyquist_fs\|range\|complex\|0 | exact\_ml\_full\_window | joint success 99.0% | 0.990 [0.970, 1.000] |
| reference not perfect | nyquist_fs\|range\|positive_real\|-4 | exact\_ml\_full\_window | joint success 46.0% | 0.460 [0.360, 0.560] |
| reference not perfect | nyquist_fs\|range\|positive_real\|0 | exact\_ml\_full\_window | joint success 98.0% | 0.980 [0.950, 1.000] |
| reference not perfect | short_tail\|range\|complex\|-4 | exact\_ml\_full\_window | joint success 92.0% | 0.920 [0.860, 0.970] |
| reference not perfect | short_tail\|range\|positive_real\|-4 | exact\_ml\_full\_window | joint success 91.0% | 0.910 [0.850, 0.960] |
| reference not perfect | long_pulse\|range\|complex\|-4 | exact\_ml\_full\_window | joint success 83.0% | 0.830 [0.750, 0.900] |
| reference not perfect | long_pulse\|range\|positive_real\|-4 | exact\_ml\_full\_window | joint success 89.0% | 0.890 [0.820, 0.950] |
| reference not perfect | long_pulse\|uniform\|complex\|-4 | exact\_ml\_full\_window | joint success 76.0% | 0.760 [0.680, 0.840] |
| reference not perfect | long_pulse\|uniform\|positive_real\|-4 | exact\_ml\_full\_window | joint success 83.0% | 0.830 [0.750, 0.900] |
| reference not perfect | mixed_lengths\|range\|complex\|-4 | exact\_ml\_full\_window | joint success 90.0% | 0.900 [0.840, 0.960] |
| reference not perfect | mixed_lengths\|range\|positive_real\|-4 | exact\_ml\_full\_window | joint success 84.0% | 0.840 [0.760, 0.910] |
| systematic delay bias | production\|range\|complex\|20 | direct\_search | modal delay error -2 samples | within +-1: 6.0% |
| gain not recovered | production\|range\|complex\|20 | direct\_search | gain NMSE 0.585 at 20 dB | delay hit 3.0% |
| systematic delay bias | production\|range\|complex\|20 | mh\_A\_matched\_filter\_K1 | modal delay error -2 samples | within +-1: 6.0% |
| gain not recovered | production\|range\|complex\|20 | mh\_A\_matched\_filter\_K1 | gain NMSE 0.463 at 20 dB | delay hit 3.0% |
| systematic delay bias | production\|range\|complex\|20 | mh\_A\_matched\_filter\_K2 | modal delay error -6 samples | within +-1: 12.0% |
| gain not recovered | production\|range\|complex\|20 | mh\_A\_matched\_filter\_K2 | gain NMSE 0.467 at 20 dB | delay hit 5.0% |
| gain not recovered | production\|range\|complex\|20 | mh\_A\_matched\_filter\_K4 | gain NMSE 0.411 at 20 dB | delay hit 13.0% |
| gain not recovered | production\|range\|complex\|20 | mh\_A\_matched\_filter\_K8 | gain NMSE 0.438 at 20 dB | delay hit 24.0% |
| gain not recovered | production\|range\|complex\|20 | mh\_A\_matched\_filter\_K16 | gain NMSE 0.249 at 20 dB | delay hit 37.0% |
| systematic delay bias | production\|uniform\|complex\|20 | direct\_search | modal delay error 11 samples | within +-1: 8.0% |
| gain not recovered | production\|uniform\|complex\|20 | direct\_search | gain NMSE 0.888 at 20 dB | delay hit 2.0% |
| systematic delay bias | production\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K1 | modal delay error 11 samples | within +-1: 8.0% |
| gain not recovered | production\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K1 | gain NMSE 0.774 at 20 dB | delay hit 2.0% |
| gain not recovered | production\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K2 | gain NMSE 0.688 at 20 dB | delay hit 6.0% |
| gain not recovered | production\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K4 | gain NMSE 0.593 at 20 dB | delay hit 9.0% |
| gain not recovered | production\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K8 | gain NMSE 0.477 at 20 dB | delay hit 15.0% |
| gain not recovered | production\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K16 | gain NMSE 0.227 at 20 dB | delay hit 33.0% |
| systematic delay bias | fast_modulation\|range\|complex\|20 | direct\_search | modal delay error -10 samples | within +-1: 6.0% |
| gain not recovered | fast_modulation\|range\|complex\|20 | direct\_search | gain NMSE 1.017 at 20 dB | delay hit 1.0% |
| systematic delay bias | slow_modulation\|range\|complex\|20 | direct\_search | modal delay error 2 samples | within +-1: 10.0% |
| gain not recovered | slow_modulation\|range\|complex\|20 | direct\_search | gain NMSE 0.466 at 20 dB | delay hit 5.0% |
| systematic delay bias | nyquist_fs\|range\|complex\|20 | direct\_search | modal delay error 3 samples | within +-1: 12.0% |
| gain not recovered | nyquist_fs\|range\|complex\|20 | direct\_search | gain NMSE 0.705 at 20 dB | delay hit 3.0% |
| systematic delay bias | short_tail\|range\|complex\|20 | direct\_search | modal delay error -4 samples | within +-1: 7.0% |
| gain not recovered | short_tail\|range\|complex\|20 | direct\_search | gain NMSE 0.545 at 20 dB | delay hit 5.0% |
| systematic delay bias | short_tail\|range\|complex\|20 | mh\_A\_matched\_filter\_K1 | modal delay error -4 samples | within +-1: 7.0% |
| gain not recovered | short_tail\|range\|complex\|20 | mh\_A\_matched\_filter\_K1 | gain NMSE 0.489 at 20 dB | delay hit 5.0% |
| gain not recovered | short_tail\|range\|complex\|20 | mh\_A\_matched\_filter\_K2 | gain NMSE 0.480 at 20 dB | delay hit 9.0% |
| gain not recovered | short_tail\|range\|complex\|20 | mh\_A\_matched\_filter\_K4 | gain NMSE 0.388 at 20 dB | delay hit 12.0% |
| gain not recovered | short_tail\|range\|complex\|20 | mh\_A\_matched\_filter\_K8 | gain NMSE 0.286 at 20 dB | delay hit 19.0% |
| systematic delay bias | long_pulse\|range\|complex\|20 | direct\_search | modal delay error -41 samples | within +-1: 4.0% |
| gain not recovered | long_pulse\|range\|complex\|20 | direct\_search | gain NMSE 1.002 at 20 dB | delay hit 0.0% |
| systematic delay bias | long_pulse\|range\|complex\|20 | mh\_A\_matched\_filter\_K1 | modal delay error -41 samples | within +-1: 4.0% |
| gain not recovered | long_pulse\|range\|complex\|20 | mh\_A\_matched\_filter\_K1 | gain NMSE 0.883 at 20 dB | delay hit 0.0% |
| systematic delay bias | long_pulse\|range\|complex\|20 | mh\_A\_matched\_filter\_K2 | modal delay error -14 samples | within +-1: 5.0% |
| gain not recovered | long_pulse\|range\|complex\|20 | mh\_A\_matched\_filter\_K2 | gain NMSE 0.848 at 20 dB | delay hit 1.0% |
| systematic delay bias | long_pulse\|range\|complex\|20 | mh\_A\_matched\_filter\_K4 | modal delay error -3 samples | within +-1: 12.0% |
| gain not recovered | long_pulse\|range\|complex\|20 | mh\_A\_matched\_filter\_K4 | gain NMSE 0.891 at 20 dB | delay hit 4.0% |
| gain not recovered | long_pulse\|range\|complex\|20 | mh\_A\_matched\_filter\_K8 | gain NMSE 0.887 at 20 dB | delay hit 12.0% |
| gain not recovered | long_pulse\|range\|complex\|20 | mh\_A\_matched\_filter\_K16 | gain NMSE 0.782 at 20 dB | delay hit 20.0% |
| gain not recovered | long_pulse\|range\|complex\|20 | mh\_A\_matched\_filter\_K32 | gain NMSE 0.801 at 20 dB | delay hit 35.0% |
| gain not recovered | long_pulse\|range\|complex\|20 | mh\_A\_matched\_filter\_K64 | gain NMSE 0.423 at 20 dB | delay hit 53.0% |
| systematic delay bias | long_pulse\|uniform\|complex\|20 | direct\_search | modal delay error -5 samples | within +-1: 4.0% |
| gain not recovered | long_pulse\|uniform\|complex\|20 | direct\_search | gain NMSE 0.864 at 20 dB | delay hit 1.0% |
| systematic delay bias | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K1 | modal delay error -5 samples | within +-1: 4.0% |
| gain not recovered | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K1 | gain NMSE 0.747 at 20 dB | delay hit 1.0% |
| systematic delay bias | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K2 | modal delay error -37 samples | within +-1: 5.0% |
| gain not recovered | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K2 | gain NMSE 0.713 at 20 dB | delay hit 3.0% |
| systematic delay bias | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K4 | modal delay error -3 samples | within +-1: 13.0% |
| gain not recovered | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K4 | gain NMSE 0.772 at 20 dB | delay hit 5.0% |
| systematic delay bias | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K8 | modal delay error 20 samples | within +-1: 18.0% |
| gain not recovered | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K8 | gain NMSE 0.725 at 20 dB | delay hit 8.0% |
| gain not recovered | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K16 | gain NMSE 0.584 at 20 dB | delay hit 16.0% |
| gain not recovered | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K32 | gain NMSE 0.564 at 20 dB | delay hit 32.0% |
| gain not recovered | long_pulse\|uniform\|complex\|20 | mh\_A\_matched\_filter\_K64 | gain NMSE 0.395 at 20 dB | delay hit 54.0% |
| systematic delay bias | mixed_lengths\|range\|complex\|20 | direct\_search | modal delay error 6 samples | within +-1: 15.0% |
| gain not recovered | mixed_lengths\|range\|complex\|20 | direct\_search | gain NMSE 0.475 at 20 dB | delay hit 5.0% |

<!-- /TABLE:failures -->

### 9.1 已知的结构性失败模式

以下失败模式由模型结构决定，与实现质量无关，必须在解读结果时记住：

- **未调制匹配滤波的 12 dB 损失。** `matched_filter` 粗得分不补偿块间独立 QPSK 相位，信号项承受约 `10 log₁₀(B)` dB 的随机游走损失。这不是 bug，是该得分的定义使然；它解释了为什么策略 A 用 `matched_filter` 时 Recall@K 在小 K 下很低。
- **(B3) 的余项由噪声主导。** `√(M − m_R)·‖y_k‖` 在 `m_R` 小时几乎全是噪声能量，因此部分块相关几乎不能剪枝。理论预期如此，`bound_subset_stages` 的逐阶段实测用来检验这个预期。
- **(B4) 在最坏情况下不剪枝。** `branch_and_bound_window` 的 `max_nodes` 会中止搜索并抛异常，异常信息本身说明「(B4) 界在此处剪枝不足」。这被当作发现记录，而不是被隐藏。
- **正实增益下逐采样基线的纯旋转错误。** 生产基线无法表达 `arg(g) = 0`，在正实模型下会产生一个纯粹的全局旋转错误。§3.2 的 `model_mismatch` 机制正是为了显式报告这一点，而不是在评价中悄悄修正它。

### 9.2 gauge 语义：一个必须正确处理的约定

复增益模型下存在全局 QPSK gauge：`(g, b)` 与 `(q·g, conj(q)·b)`（`q ∈ {1, i, −1, −i}`）给出完全相同的 `g·Sb`，因此同样好。`apply_gauge` 用 `q = conj(b[0])` 固定 `b_gauge[0] = 1`，并**同时旋转增益**，使得

```
g_gauge · b_gauge == g · b      （不变量）
```

由此产生两条纪律：

1. **复增益必须解析 gauge**，否则一个完全正确的估计会被判为 100% SER。指标因此同时保留 `ser_raw`、`ser_gauge_resolved` 与选定的 `ser`，并记录 `ser_uses_gauge` 与 `gauge_rotation`，使约定可见而非隐含。
2. **正实增益绝不得旋转。** 此时 gauge 不存在（`arg(g) = 0` 是约束），`symbols == symbols_raw`、`gain == gain_gauged`，任何全局旋转都是错误。

配套的 `WindowSolution` 约定同样容易搞错：`gain` 配 `symbols_raw`，`gain_gauged` 配 `symbols`。混用会让一个完全正确的估计的增益 NMSE 虚高到约 2。§10.2 记录了一个同源的实际 bug。

---

## 10. 局限性与结论

### 10.1 局限性

- **`uniform` 延迟模式只覆盖两个配置。** 为把总 cell 数控制在一次会话可报告的范围内（108 个 cell × 100 条记录），全盲最坏情况只在 `production` 与 `long_pulse` 上跑。其余五个配置的 `uniform` 结果缺失，取舍记录在 `protocol.delay_modes_by_config`。
- **多假设只在三个配置上评估。** 任务书 §5.1 允许按计算可行性选择配置；`production`（B=16 等长）、`short_tail`（B=14 非等长短尾）、`long_pulse`（M=640, B=32）覆盖了段数、分段均匀性与脉冲长度三个维度，但 `nyquist_fs` 与 `mixed_lengths` 没有多假设结果。
- **不含 Doppler、多径、杂波与硬件非理想。** 任务书 §9 明确暂缓；当前模型是单一静态增益 `g` 加复高斯白噪声。
- **段边界假定已知。** `S` 由配置给定，未知段边界估计属 §9 暂缓项。因此本报告的所有结果都以「分段结构正确已知」为前提。
- **运行时间测量依赖单机环境。** `runtime_s` 是在运行该基准的同一台机器上测得的墙钟时间；P50/P95 缓解了离群值，但不消除平台差异。运行期间未并行执行其他重计算，以免扭曲该测量。
- **峰值内存的平台依赖。** Windows 上测的是工作集峰值（`peak_wset`），与 POSIX 的 `ru_maxrss` 不是同一个量；来源字符串随结果一并保存。

### 10.2 本阶段发现并修复的实现缺陷

以下缺陷在写出测试后被测试暴露，均已修复并有回归测试覆盖。记录它们是因为其中几个属于「数值看起来合理但含义错误」的类别——正是最难在结果里被看出来的那种：

| # | 缺陷 | 后果 | 修复 |
|---|---|---|---|
| 1 | `complexity_family("mh_C_sequential_K1")` 返回 `"mh_C_*"`，但 `ASYMPTOTIC_COMPLEXITY` 的键是 `"mh_C_sequential"` | 策略 C 的方法无法取得渐近成本；§7 的完整性约束静默失效 | 键改为 `"mh_C_*"`，抽出 `_WILDCARD_FAMILIES`，并在 `method_catalogue` 加 KeyError 守卫 |
| 2 | `consistency_report()` 经 `self.L` 调用 `num_legal_windows`，在 `N < M` 时抛 `ValueError` | 违反自己的 docstring 契约「Nothing here is allowed to raise」；用于解释被拒配置的报告在它本该解释的几何上崩溃 | 直接计算 `L = N − M + 1`，合法性交由 `geometry_ok` 判定 |
| 3 | `gain_nmse_product` 把**已 gauge 的** `g_true_g` 与**原始** `record.m_true` 配对 | 真值被旋转 `conj(b_true[0])`，一个完美估计的该指标虚高到约 `E\|1−q\|² = 2`（实测 1.9488），与 `gain_nmse` 矛盾 | 真值由 gauged 符号重建：`m_true = expand_symbols(seg, b_true_g)`；正实增益下退化为 `record.m_true` |
| 4 | `model_mismatch` 无条件填入静态声明文本 | 复增益下 on-model 的生产求解器被误标为模型不匹配（假警报），违背 §4.1 的意图 | 按记录的增益模型条件化；静态声明移到独立的 `gain_model_capability` 键，两个信息都保留 |
| 5 | `pruning_ratio = solved / L` | 名称与语义相反（报的是求解比例，却叫剪枝率） | 改为 `1 − solved/L`，并**新增** `exact_solve_fraction`；沿 `MH_EXTRA_KEYS` → 聚合指标全链路传播 |
| 6 | `ROW_COMPRESSION_DROP` 中键名拼作 `"method_mismatch"`（实际行键是 `model_mismatch`） | 压缩白名单从未命中，**每条记录行都携带约 300 字符的能力声明文本**，约 20 万行 JSONL 严重膨胀 | 修正键名并加入 `gain_model_capability`；smoke 结果文件从 0.54 MB 降到 0.33 MB |

第 6 项值得单独说明：它无法通过阅读代码或普通搜索发现——文件读取、`grep` 与 `Get-Content` **都显示为正确的 `model_mismatch`**，只有对目标行做逐字符 `ord()` 诊断才揭示真值是 `method`。它的唯一外部症状是结果文件异常偏大。这说明「产物体积」本身是一个值得监控的信号。

### 10.3 结论

本节回答任务书 §2 的两个目标。两个答案都不是无条件的，因此每条结论都标明它成立的范围。

#### 目标 A——真实雷达配置下的全窗口 Exact ML：可用，且延迟搜索不是瓶颈

在 `M=320, N=3200, L=2881`（production）与 `M=640, L=2561`（long_pulse）等真实几何下，全窗口 Exact Profile ML 是**可运行的**：单记录墙钟从 `mixed_lengths` 的 18.9 ms 到 `long_pulse` complex 的 334 ms，正实增益下始终在 0.76–4.9 ms；峰值内存最坏 321.5 MiB（long_pulse）。它不需要调参，也没有出现组合爆炸——`B=32` 的 phase-sweep 是 `O(B log B)` 的精确非迭代算法，`L` 只以线性方式进入成本。

**精度分两层读。** 延迟估计几乎完全稳健：108 个 cell 中 **107 个** delay exact hit rate 为 100.0%，唯一例外是临界采样的 `nyquist_fs|range|complex|−4 dB`（98.0%），且这包括完全盲的 `uniform` 延迟模式。联合成功则在低 SNR 下受符号恢复限制：达到 joint = 100% 所需的 SNR 门槛在 18 个 (配置, 延迟模式, 增益) 组合上分别是 **−4 dB × 1、0 dB × 13、4 dB × 4，没有任何组合到 20 dB 仍达不到 100%**；按 SNR 看，−4 dB 只有 1/18 个 cell 完美，0 dB 有 14/18，4 dB 及以上 18/18。−4 dB 的 joint 跨度很大（24.0%–100%），最差的是 `fast_modulation`（B=32, q=10，24–25%）与 `nyquist_fs`（41–46%），最好的是 `slow_modulation|range|positive-real`（100%）——即**每段越短、段内符号越多，低 SNR 下越难**，而这与延迟无关。

**与 Stage 2 一致。** Stage 2 在 oracle 窗口、`B ≤ 8, M ≤ 27` 下已接近完美；Stage 3A 把 `k` 变成未知量并把几何放大约两个数量级后，**新暴露的困难不在窗口搜索（命中 ~100%），而在低 SNR 的离散符号恢复**——与 Stage 2 在小几何低 SNR 下观察到的困难同源。换言之，Stage 2 的结论在真实几何下仍成立，且「窗口未知」这一项几乎没有额外代价。

#### 目标 B——多假设窗口搜索：能用远小于 `L` 的候选达到 Exact ML，但只在复增益下省钱

核心研究原则问的是「能否用更少候选窗口以显著更低成本接近 Exact ML」。答案是**能，且比「接近」更强——但有严格的前提**：

- **B1 分支定界不是「接近」参考，而是与参考同一个答案。** 在全部 60 个多假设 cell（3 个配置、10 个组合 × 6 个 SNR）上，B1 的 `recalled_global_optimum` 恒为 1.000（最小值 = 最大值 = 1.000），joint 与 delay hit 与全窗口 Exact ML **逐记录完全相同**（差值恰为 0.0，而不是仅仅「区间含 0」）。它平均只精确求解 1.0–1.6 个窗口（`exact_solve_fraction` = 0.000347–0.000605，即 `L` 的 0.035%–0.061%），其余窗口被 (B1) 三角上界**证明性地**剪掉。这是精确保证，不是启发式召回。
- **性价比最高的是 B1，其次是 `block_energy` K=1。** 在 `production|range|complex` 上，B1 每记录 2.57–2.65 ms vs 参考 74.4–82.1 ms；`block_energy` K=1 为 3.2 ms（4 dB）、≥0 dB 全 60 cell 最小召回 1.000，是**不依赖上界证明**的最便宜选择；但 −4 dB 时其最小召回降到 0.940（production 上 0.980），要 **K=4** 才在全 cell 恒为 1.000。因此：只要启发式召回，最小可用 K 是 4；要求精确性，则用 B1（无 K 可调）。
- **加速比强依赖增益模型，这一点必须与结论同时给出。** complex 下 B1 相对参考的加速为 `production` 27.7–31.2×、`short_tail` 22.6–23.0×、`long_pulse` 57.8–64.8×（`M=640, B=32` 使逐窗口精确求解最贵，故省得最多）；**positive-real 下只有 1.33–1.72×**。原因不是 B1 失效，而是正实增益的逐窗口求解本来就是闭式投影（全窗口 Exact ML 仅 2.5–2.7 ms），把它从 2881 次降到 1 次省不出多少。
- **加速上限由打分成本封顶。** 所有多假设变体的 `n_windows_scored` 都等于 `L`（2881 或 2561）——它们省的是**精确求解**，不是**打分**。因此渐近成本仍是 `O(L·M)` 而非 `O(M)`，这解释了为什么加速比停在几十倍而不是 2881 倍。本阶段没有实现亚线性窗口搜索（§10.1）。

**(B3) 部分块剪枝如理论预期几乎无效。** `subset_bound` 需要 **K ≥ 32** 才能在全 60 个 cell 上召回恒为 1.000（K=1 最小 0.800 / −4 dB 0.580，K=8 为 1.000 / 0.920，K=16 为 1.000 / 0.990），而 `block_energy`（∝ (B2)）K=4 即可、B1 无需 K。这与 §4.2 的证明一致：余项 `√(M − m_R)·‖y_k‖` 在只看少数块时由噪声能量主导，界过松故剪不动。(B1) 逐点支配 (B2)（`U1 ≤ U2`）也在实测中得到印证：B1 解 1 个窗口，(B3) 要解 32 个。

#### 负面结果（如实报告）

1. **`matched_filter` 粗得分在所有 K、所有 SNR 上都失败。** 它的 7 个 K 变体在**全部 60 个 cell 上都显著低于参考**（共 420 个显著亏损，是本次实验中最大的失败族），K=64 的最小召回仍只有 0.51（−4 dB 0.47），且 `delay_error_mode` 在每个 SNR 上都非零（production 上依次为 4, 11, −2, −15, 4, −2）——**偏差不随 SNR 消失**，因为 §9.1 的 `10 log₁₀(B) ≈ 12 dB` 未调制匹配滤波损失是结构性的。
2. **没有任何方法在任何 cell 上显著优于参考。** 全部 2700 个 (方法, cell) 的 joint 配对块中，1634 个区间含 0、1066 个显著低于参考、**0 个显著高于参考**。这符合「参考是全局最优」的定位，也验证了协议没有把参考调弱；同时它给「接近」设了上限——多假设能争取的最好结果就是与参考打平。
3. **`stci` 粗得分自己就花掉大半预算。** 它单独需要 36–97 ms（production 上 40–52 ms），约为一次全窗口扫描（74–82 ms）的一半到三分之二，K=1 召回却只有 0.210（−4 dB 0.120）；要到 K=64 才恒为 1.000，此时总成本 49–52 ms 已接近参考的一半而毫无优势。
4. **策略 C 在 −4 dB 失效。** `sequential` K=1 在 7 个 cell 上显著低于参考（全部在 −4 dB，最大 −0.11），K=2 仍有 1 个；它固定解 19 个窗口、成本 42–46 ms，比 B1 高一个数量级却没换来低 SNR 的稳健性。
5. **召回 100% 不等于答对。** 在 −4 dB，参考自身 joint 只有 24–100%，因此 B1 的「与参考逐记录相同」意味着**同样地错**。（§5 已记录 `recalled_true_delay` 与 `recalled_global_optimum` 在本次实验中处处相等，因为参考延迟命中除一个 cell 外全为 100%；但两个量在定义上不同，一旦参考选错窗口就会分离。）
6. **positive-real 增益下多假设几乎没有成本收益**（1.33–1.72×），因此「用更少候选换更低成本」这个命题只对复增益成立。

**一句话总结。** 真实几何下全窗口 Exact ML 是可负担的全局参考（18.9–334 ms/记录、≤321.5 MiB），其延迟搜索在 107/108 个 cell 上完美，低 SNR 的联合失败来自符号恢复而非窗口选择；(B1) 分支定界能在**复增益**下把精确求解从 `L` 次压到约 1 次、墙钟降低 22.6–64.8×，并**可证明地**返回与全窗口扫描同一个答案，因此本阶段对核心研究原则的回答是肯定的——但肯定得有限：它省不掉 `O(L·M)` 的打分，在正实增益下几乎不省钱，而在 −4 dB 上它与参考一样不准确。

### 10.4 暂缓的工作（任务书 §9）

以下方向在本阶段**未实现**，须待 Stage 3A 结果经用户审阅后再决定：联合 W–m MM、大规模 EXPP 改造、未知调制段边界估计、Doppler 估计、多径模型、杂波模型、硬件非理想模型、生产求解器修改、TAES 论文修改。

本阶段结束后停止，等待审阅，**不自动进入 Stage 3B**。

---

## 附录 A. 复现指南

```powershell
# 1. 全量实验（108 cell × 100 条配对记录；本次耗时见 §0 溯源表）
python -m research.joint_w_m_optimization.stage3a_benchmark

# 2. 快速冒烟（8 cell × 2 条记录，写入 *.smoke.* 文件，不覆盖正式产物）
python -m research.joint_w_m_optimization.stage3a_benchmark --smoke

# 3. 生成全部实验图（只读 stage3a_results.json，不重算任何实验数据）
python -m research.joint_w_m_optimization.stage3a_figures

# 4. 把数字表格注入本报告（幂等；标记之外的散文不被触碰）
python -m research.joint_w_m_optimization.stage3a_report

# 5. 全部测试
python -m pytest tests/joint_w_m_optimization -q
```

**为什么图与表都从同一个 JSON 生成**：报告里有一百多个 cell × 四十多个方法的数字，每一个都必须与 `stage3a_results.json` 和图一致。手工把结果抄进 Markdown 正是报告与自身数据矛盾的成因——没人检查那份抄本，而两个数字看起来都合理，矛盾就能活过评审。因此表格由 `stage3a_report.py` 生成并注入成对的 HTML 注释标记之间，图由 `stage3a_figures.py` 从同一文件绘制；两者不可能互相矛盾。标记保留在文件中，使注入操作幂等。

**溯源**：结果 JSON 记录了 git HEAD、分支、运行时工作区是否干净，以及九个源文件的 sha256。本次运行的源文件在启动前已冻结（最晚修改时间早于进程创建时间），因此 `source_files_sha256` 与提交的源码一致。

<!-- TABLE:source_hashes -->

| source file | sha256 (first 16 hex) |
| --- | --- |
| `exact_ml.py` | `5b0ca2ea9e207894` |
| `fast_scan.py` | `d431f7eb6b155e34` |
| `model.py` | `7e0a54c70d297cf8` |
| `multihypothesis.py` | `3e1d24ea81deef5a` |
| `phase_sweep.py` | `4ac97a10191ecc51` |
| `segmentation.py` | `ea321fa2ca2b5f7c` |
| `stage3a_baselines.py` | `82d8a6ea5b1924eb` |
| `stage3a_benchmark.py` | `1730ddf40ff9519c` |
| `stage3a_configs.py` | `0ebd211f13fb7068` |

<!-- /TABLE:source_hashes -->

---

## 附录 B. 验收对照（任务书 §11 十项）

| # | 验收标准 | 状态 | 证据位置 |
|---|---|---|---|
| 1 | 已在真实雷达配置下评估全窗口 Exact ML | ✅ | §1.2–1.3、§2、图 1、`table:exact_ml` |
| 2 | 已公平比较 Direct Search、1D-EXPP 和 Top-K | ✅ | §3.1–3.4、图 2、`table:baselines`、`table:paired` |
| 3 | 至少分析三种多假设策略 | ✅ | §4.4（A/B/B1/C 四种）、图 7 |
| 4 | 至少实现并测试一种候选生成与精确重排序算法 | ✅ | 策略 A `strategy_a_coarse_rerank`；`tests/…/test_multihypothesis.py` |
| 5 | 报告 Candidate Recall@K 和准确率—运行时间权衡 | ✅ | §5、§6、图 7–12 |
| 6 | 所有算法一致使用完整记录 likelihood | ✅ | §2.1（两条纪律）、§4.1；`evaluate_method` 单一评价路径 |
| 7 | 配置和随机种子可以复现 | ✅ | §1.5、附录 A、`table:run_summary`、`table:source_hashes` |
| 8 | 实验图已嵌入 Markdown 报告 | ✅ | 13 张真实实验图（图 1–13），非示意图 |
| 9 | 所有新增测试通过 | ✅ | 附录 C |
| 10 | 没有修改任何生产代码、TAES 文件或其他分支 | ✅ | 附录 D |

---

## 附录 C. 测试

全量测试结果：**6215 passed in 58.75s**（`python -m pytest tests/joint_w_m_optimization -q`，Python 3.12.9 / numpy 2.4.3 / matplotlib 3.10.8，无 scipy）。其中 **Stage 3A 新增 452 个**（下表六行），**Stage 1/2 既有的 5763 个全部仍通过**（`test_phase_sweep` 1783、`test_profile_likelihood` 1496、`test_gain_models` 1311、`test_exact_ml` 859、`test_baseline_ls_expp` 242、`test_segmentation` 72）——即本阶段没有破坏任何历史测试，452 + 5763 = 6215。

| 测试文件 | 用例数 | 覆盖内容 |
|---|---|---|
| `test_stage3a_configs.py` | 121 | 七个配置的派生几何、10 项一致性检查、`consistency_report()` 在不可能几何上不抛异常、延迟由物理时序导出 |
| `test_fast_scan.py` | 79 | 四条加速路径与精确计算的数值等价（机器精度而非逐位）、子集相关的行选择、滑窗能量 |
| `test_multihypothesis.py` | 95 | 三个策略、四个上界 (B1)–(B4) 的有效性、(B1) 支配 (B2)、被证伪的 (B3) 变体、Recall@K、窗口计数三分、`pruning_ratio + exact_solve_fraction = 1` |
| `test_stage3a_benchmark.py` | 34 | 配对协议与种子确定性、§4.2 全部指标、gauge 语义（复增益解析 / 正实不旋转）、增益 NMSE 的地板与判别力两侧、聚合指标的三类划分、复杂度表覆盖每个方法族 |
| `test_stage3a_figures.py` | 55 | 13 张图在合成 payload 上全部渲染为真 PNG；数据缺失时**拒绝绘制而非画成零**；`render_all` 隔离抛异常的图；注入幂等 |
| `test_stage3a_report.py` | 68 | 14 张表的列数与作用域、注入幂等、FILL 占位符已全部消失、单元格内的 `\|` 与方法名下划线被正确转义（§10.2 同类缺陷的回归护栏） |

测试设计的一条原则值得说明：**断言不可证明的性质是负资产**。本阶段有两处主动弱化了主张——(B3) 子集界的「单调收紧」被削弱为「每个前缀界都有效且末前缀等于 (B1)」（因为 `Δf ≈ |c_t| − ‖y_k‖·q_t/(2√(M−m_t))` 符号不定，单调性无法证明），以及数值等价从「逐位」削弱为「机器精度」（因为两条路径求和顺序不同）。同样地，一个断言亚毫秒级墙钟排序的测试被删除并改写为断言共享成本被**测量**而非隐藏——在缓存冷热与分配器状态的影响下，那种排序断言是 flaky 而非 informative 的。

---

## 附录 D. 隔离确认

本节全部内容由**实际 git 输出**填写，核实命令为任务书 §10 要求的三条，在 Stage 3A 全部工作完成、提交之前运行：

```
$ git status --short --branch
## research/joint-w-m-optimization...origin/research/joint-w-m-optimization
?? research/joint_w_m_optimization/STAGE3A_REPORT.md
?? research/joint_w_m_optimization/fast_scan.py
?? research/joint_w_m_optimization/figures/
?? research/joint_w_m_optimization/multihypothesis.py
?? research/joint_w_m_optimization/stage3a_baselines.py
?? research/joint_w_m_optimization/stage3a_benchmark.py
?? research/joint_w_m_optimization/stage3a_configs.py
?? research/joint_w_m_optimization/stage3a_figures.py
?? research/joint_w_m_optimization/stage3a_records.jsonl.gz
?? research/joint_w_m_optimization/stage3a_report.py
?? research/joint_w_m_optimization/stage3a_results.json
?? tests/joint_w_m_optimization/test_fast_scan.py
?? tests/joint_w_m_optimization/test_multihypothesis.py
?? tests/joint_w_m_optimization/test_stage3a_benchmark.py
?? tests/joint_w_m_optimization/test_stage3a_configs.py
?? tests/joint_w_m_optimization/test_stage3a_figures.py
?? tests/joint_w_m_optimization/test_stage3a_report.py

$ git branch --show-current
research/joint-w-m-optimization

$ git log -1 --oneline
9757e5d research: document the Stage 2 oracle-window pilot results

$ git diff --stat HEAD
（空输出）
```

两条证据值得单独指出。第一，`git status --short` 的 17 行**全部以 `??` 开头**（未跟踪的新增文件），没有任何 ` M`、`M `、`A `、`D ` 或 `R ` 条目；第二，`git diff --stat HEAD` 输出为空。两者合起来从 git 自身的记账上证明：本阶段**没有修改、重命名或删除任何一个已被跟踪的文件**，因此 §0.1 与 §8 的隔离要求不是靠自觉而是可核查的。分支名与起始 HEAD 也与任务书 §0.1 给定的值逐字符相符。

据此：

- 分支：`research/joint-w-m-optimization`（§0.1 要求的唯一工作分支）
- 起始 HEAD：`9757e5d`（与任务书给出的远程 HEAD 一致，已 fetch 核实）
- 推送方式：仅 fast-forward 到 `origin/research/joint-w-m-optimization`；无 force push、无 PR、无分支合并
- **未修改**：`src/ris_blind_sync/` 下全部生产代码、TAES 稿件、`results/`、Stage 1 与 Stage 2 的全部历史产出、`requirements.txt`、`pyproject.toml`、MATLAB 代码、既有的 6 个测试文件
- 全部新增物位于 `research/joint_w_m_optimization/` 与 `tests/joint_w_m_optimization/`
