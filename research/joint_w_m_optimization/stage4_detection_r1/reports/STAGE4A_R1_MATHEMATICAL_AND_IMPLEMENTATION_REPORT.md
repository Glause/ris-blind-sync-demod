# Stage 4A-R1 数学与实现报告

**分支** `research/joint-w-m-optimization`
**基线 HEAD** `7ddf21660e990ba77b0484150d1e62ca88091e87`（开始时重新 fetch 核实，本地/远程 0 ahead 0 behind）
**目录** `research/joint_w_m_optimization/stage4_detection_r1/`、`stage3b_r1_4_1/`
**测试** `test_stage4_detection_r1.py`（58 项）、`test_stage3b_r1_4_1.py`（24 项）
**配套** `STAGE4A_R1_DETECTION_SMOKE_REPORT.md`（实验结果）、`../stage3b_r1_4_1/reports/STAGE3B_R1_4_1_ENVIRONMENT_REPORT.md`（环境门禁）

> **本轮不重新设计算法。** ChatGPT 已独立审查确认核心 GLRT 推导成立、Exact QPSK Phase Sweep 与 B1 基本实现可保留。本轮修复的是**数据生成、检测基线、虚警率标定与数值边界**，目的是让 Stage 4B 能公平回答：
>
> **在相同虚警率下，非合作 GLRT 是否比传统 LFM 匹配滤波和非相干能量检测更容易发现 RIS 调制目标？**

---

## 0. 历史保护

| 对象 | 状态 |
|---|---|
| Stage 1–3A、R1、R1.1、R1.2、R1.3、R1.4 源码/报告/结果 | **零修改** |
| 原 `stage4_detection/` 源码、两份报告、`stage4a_smoke.json`、`seed_manifest.json` | **零修改** |
| main、TAES 分支、PR #1、`research/expp-i-ii-window-search` | 未触碰 |
| TAES 数据/图表/checkpoint | 未使用 |

新代码全部在 `stage3b_r1_4_1/` 与 `stage4_detection_r1/` 两个独立版本目录。旧版随机流复用路径**不再用于任何新实验**；新 smoke 的 H1 数据全部重新生成。

---

## 1. 数学框架（沿用，未改动）

推导全文见 `../stage4_detection/reports/STAGE4A_MATHEMATICAL_DERIVATION.md`，此处只列本轮实验所依赖的结论。

模型：$H_0:\mathbf y=\mathbf w$；$H_1:\mathbf y=gP_kX\mathbf m+\mathbf w$，$\mathbf w\sim\mathcal{CN}(0,\sigma^2I_N)$，$\mathbf m\in\mathcal Q^M$（samplewise，$S=I_M$、$B=M$）。

$$
T(\mathbf y)=\max_{k\in\mathcal K}\max_{\mathbf m\in\mathcal Q^M}\frac{|\mathbf m^H\mathbf c_k|^2}{E_x},
\qquad \mathbf c_k=X^HP_k^H\mathbf y,\quad E_x=\|\mathbf x\|_2^2 .
$$

* 已知 $\sigma^2$：$\log\Lambda=T/\sigma^2$，判 $H_1$ 当 $T>\eta$。
* 共享未知 $\sigma^2$：$\hat\sigma_0^2=\|\mathbf y\|^2/N$、$\hat\sigma_1^2=(\|\mathbf y\|^2-T)/N$，$\Lambda=(1-\rho)^{-N}$，$\rho=T/\|\mathbf y\|^2$，单调等价于 $\rho>\eta_\rho$。
* $0\le T\le\|\mathbf y\|^2$（Cauchy–Schwarz，取等 iff $\mathbf y\parallel P_kX\mathbf m$）。
* 四重 gauge：$\mathbf m\mapsto q\mathbf m,\ g\mapsto g/q$，绝对相位不可辨识，恢复指标必须 gauge-aligned。

**本轮没有改动任何统计量定义、门限规则或求解器。** 任务书禁止根据 smoke 结果调整统计量，本轮严格遵守：所有修复都在数据生成、评价流程、标定工具与数值边界上。

---

## 2. H1 随机数流复用：缺陷、证据与修复

### 2.1 缺陷的精确机制

Stage 4A 的 `h1_record`：

```python
rng = np.random.default_rng(seed)
seg = random_segmentation(M, mode, rng)      # 消耗若干抽样
b   = ... rng.integers(0, 4, size=seg.B)     # 消耗若干抽样
k   = int(rng.integers(0, L))                # 消耗若干抽样
rec = simulate_record(..., seed=int(seed), k_true=k, b_true=b)
```

而 `model.simulate_record` 内部：

```python
rng = np.random.default_rng(int(seed))       # 同一 seed，全新生成器
k = ... if k_true is None else int(k_true)   # 已传入 -> 跳过
b = ... if b_true is None else ...           # 已传入 -> 跳过
theta = float(rng.uniform(0.0, 2.0*np.pi))   # 从位置 0 开始的第一个 uniform
noise = sigma*(rng.normal(size=N) + 1j*rng.normal(size=N))/sqrt(2)
```

因为 `k_true`/`b_true` 已传入，`simulate_record` 跳过了自己的时延与状态抽样，于是它消耗的**第一个**随机量就是增益相位。而外层 `rng` 也从**同一 seed 的位置 0** 开始消耗了分段与状态抽样。

**结论**：增益相位与噪声，和分段结构/状态/时延，读的是**同一条 PCG64 流的同一段起始位置**。它们不是独立流，而是同一批底层比特的确定性函数。这是随机流复用缺陷，不是外观问题。

### 2.2 实证（不是推理）

`test_cat3b_old_stream_reuse_defect_is_reproducible_and_gone` 直接钉住该恒等式：

```
旧版增益相位 arg(g_true) mod 2π  ==  default_rng(seed).uniform(0, 2π) 的第一个值
```

实测在 seed=20262001 上**逐位成立**（`pytest.approx(abs=1e-12)` 通过）。同一测试随后断言新版增益相位**不等于**该值，且**等于其自身 spawn 子流的第一个 uniform**。旧模块作为历史保留，未修改。

### 2.3 修复：SeedSequence 五独立子流

```python
root = np.random.SeedSequence(root_seed)
children = root.spawn(5)
# 顺序即契约：spawn_key = (0,), (1,), (2,), (3,), (4,)
gens = {name: np.random.default_rng(ss) for name, ss in zip(STREAM_NAMES, children)}
```

| 随机量 | 子流 | spawn_key |
|---|---|---|
| 分段结构 / 保持长度 | `segmentation` | `(0,)` |
| 各段 QPSK 状态 | `state` | `(1,)` |
| 目标时延 $k$ | `delay` | `(2,)` |
| 传播复增益相位 $\theta$ | `gain` | `(3,)` |
| AWGN 实部与虚部 | `noise` | `(4,)` |

**`simulate_record` 完全不再被调用**，$\mathbf y=gP_kX\mathbf m+\mathbf w$ 在新模块内直接构造：

$$
g=Ae^{j\theta},\quad A=\sqrt{\sigma^2}\cdot10^{\mathrm{SNR}_{dB}/20},\quad
w_i=\sqrt{\tfrac{\sigma^2}{2}}\,(n_{r,i}+j\,n_{i,i}),\quad n_{r,i},n_{i,i}\sim\mathcal N(0,1).
$$

故 $\mathbb E|w_i|^2=\sigma^2$，且 $|g|^2/\sigma^2=10^{\mathrm{SNR}_{dB}/10}$ 与冻结的 SNR 定义一致。

`test_cat3c` 用 **AST** 断言新模块既不 import 也不 call `simulate_record`，使该缺陷无法悄悄回归。

### 2.4 可复现性与 provenance（逐条对应任务书 §3.2）

| 要求 | 实现 | 验证 |
|---|---|---|
| 相同 root seed → 完全相同记录 | `spawn_streams` 确定性 | `test_cat1`：`y` 逐位相同，`k_true/g_true/phase/m/lengths` 全同 |
| 不同子流不同 spawn key | `root.spawn(5)` | `test_cat2`：keys = `[(0,),(1,),(2,),(3,),(4,)]`，互异 |
| 各量确由各自子流生成 | 五生成器分离 | `test_cat3`：**逐流回放**，五个量与整条 `y` 全部逐位重现 |
| 子流身份入 manifest | `StreamProvenance`（name/spawn_key/entropy/bit_generator/pool_size/n_children_spawned）+ root 信息 | 随每条记录落盘 |
| 记录间 seed 唯一 | `seed_for` = sha256 身份串 | manifest 断言 **1212** 个 root seed 全唯一 |
| H0 calib / test 完全分离 | 不同身份串 | 断言三族两两不相交 |
| H1 与 H0 独立 seed 身份 | `"h1"` vs `"h0calib"`/`"h0test"` | 同上 |
| `y`、`x` 的 SHA256 | 每条记录 `y_sha256`/`x_sha256` | 落盘 |
| spawn key 与生成器类型 | 全部 `PCG64`，keys `(0..4)` | 落盘 |

**关于独立性的表述边界**：`SeedSequence.spawn` 是 NumPy 标准的可复现独立子流派生方案。有限测试验证的是**可复现性、spawn key 互异、逐量 provenance**；**不能据此声称数学上证明了随机数独立**。manifest 的 `independence_claim` 字段逐字写明这一点。

### 2.5 回放验证为什么比"两条记录不同"更强

`test_cat3` 从同一 root 重新 spawn，然后**分别**用 `segmentation` 子流重放分段、`state` 子流重放状态、`delay` 子流重放时延、`gain` 子流重放相位、`noise` 子流重放噪声，最后合成 `y` 并要求与原记录**逐位相同**。

若任意两个量共享了流，分开重放就无法重现原记录。这直接证明了"五个量来自五个生成器"，而不只是"输出看起来随机"。

---

## 3. 分段模式：`nonuniform` 与 `random_blocks` 真正不同

### 3.1 缺陷

Stage 4A 中两者走**同一段**顺序算法（`while remaining>0: q=rng.integers(1,min(8,remaining)+1)`），所以"六种模式"实际只有五种。

`test_cat5` 用旧模块钉住该前提：同 seed 的两个生成器分别跑 `nonuniform` 与 `random_blocks`，50 次段长序列**完全相同**。

### 3.2 修复后的两种分布

* **`nonuniform`**：逐段 i.i.d. 均匀取 $\{1..8\}$ 个采样点，最后一段截断以覆盖 $M$。短段占优，$B$ 集中在 $M/4.5$ 附近；$M>8$ 时**不可能**出现 $B=1$。
* **`random_blocks`**：先取 $B\sim U\{1..M\}$，再从 $M-1$ 个内部位置中**无放回均匀**选 $B-1$ 个边界并排序。给定 $B$ 时这在"$M$ 分成 $B$ 个正整数段"的所有组合上均匀；$B=1$ 与 $B=M$ 各以概率 $1/M$ 出现。
* **`samplewise`**：保持 $B=M$。
* 相邻控制段**允许**随机选到相同 QPSK 状态（不可观测控制事件），`test_cat6` 验证 60 次抽样中确实出现。

### 3.3 实测分布差异（$M=32$，各 500 次抽样，同 seed）

| 模式 | mean $B$ | sd $B$ | $B=1$ 次数 | $B=32$ 次数 |
|---|---|---|---|---|
| `nonuniform` | **8.15** | 1.59 | **0** | **0** |
| `random_blocks` | **16.89** | 9.05 | **17** | **23** |

均值差 8.74，标准差差 5.7 倍，且两个极端只在 `random_blocks` 出现。smoke 的实际 H1 数据也体现该差异（$M=32$，每模式 6 条）：

```
nonuniform    B = [12, 8, 10, 8, 6, 10]
random_blocks B = [13, 17, 15, 20, 25, 13]
uniform_long  B = [4, 4, 4, 4, 4, 4]
samplewise    B = [32, 32, 32, 32, 32, 32]
```

真实分段只存在于生成器与评价模块；接收机侧 `glrt_detect` **无 segmentation 参数**（`test_cat7` 用 `inspect.signature` 钉住），一律 `Segmentation.from_lengths([1]*M)`。

---

## 4. 五个检测器：H0/H1 统计量定义与 genie side-information

### 4.1 统计量

| 检测器 | 统计量 | 部署性 |
|---|---|---|
| A `matched_filter` | $\max_k\lvert\mathbf x^HP_k^H\mathbf y\rvert^2/E_x$ | 可部署（假设回波无调制） |
| B `energy_detector` | $\max_k\sum_{i=k}^{k+M-1}\lvert y_i\rvert^2$ | 可部署（不用相位结构） |
| C `glrt_T` | $T=\max_{k,\mathbf m}\lvert\mathbf m^H\mathbf c_k\rvert^2/E_x$ | 可部署（已知 $\sigma^2$） |
| D `glrt_rho` | $\rho=T/\|\mathbf y\|^2$ | 可部署（未知 $\sigma^2$） |
| E `genie_phase_aware` | $\max_k\lvert(X\mathbf m_{\text{side}})^HP_k^H\mathbf y\rvert^2/E_x$ | **不可部署**，需 side information |

C 与 D 共用同一个 $T$，但**门限必须各自标定**：$\|\mathbf y\|^2$ 逐记录变化，$\rho$ 不是 $T$ 的固定缩放。

`full_window_exact_glrt` **不是第六个检测器**：它算的是同一个 $T$，只是不剪枝，作为 B1 的统计量一致性参考。把它当独立检测器跑会重复昂贵的求解而毫无新信息。

### 4.2 genie 的 H0 side-information 定义

$H_0$ 下不存在真实目标序列，因此**不能把 H1 真值传给 H0 检测器**。本轮采用明确的 genie side-information 模型：

* **H1**：$\mathbf m_{\text{side}}$ = 生成器的真实 QPSK 序列。
* **H0**：$\mathbf m_{\text{side}}$ = 从**与 H1 相同的先验**独立抽取的序列——先从 `SEGMENTATION_MODES` 均匀取一个模式（与 H1 网格的模式配比一致），再用该模式的分割生成器与 i.i.d. 均匀块状态，展开为 samplewise。抽取用 `state` 子流，与 `noise` 子流是同一 root 的不同 spawn 子节点。

**为什么不能用任意固定序列**：统计量对时延取最大，不同模板之间的相关结构不同，因此"任意固定 QPSK 序列在 $H_0$ 下的最大统计量分布完全相同"这一假设**未经证明**。采用与 H1 状态先验一致的生成方式是可辩护的选择。`test_cat12` 逐流回放验证 H0 的 genie 序列确由 `state` 子流生成、`y` 确由 `noise` 子流生成，并验证 240 次抽样覆盖全部六种模式。

**命名与声称边界**：报告中称其为 **Genie-aided phase-aware detector**。**不**声称它是所有检测器的严格数学性能上界——那需要证明。已证明的只有逐点关系（§4.3）。

### 4.3 逐点支配是定理，检测性能不是

**命题**：每条记录上 $T\ge T_{\text{genie}}$ 且 $T\ge T_{\text{MF}}$。

*证明*：GLRT 可行集含 $(k,\mathbf m_{\text{side}})$；取 $\mathbf m=\mathbf 1\in\mathcal Q^M$ 则 $\mathbf 1^H\mathbf c_k=\mathbf x^HP_k^H\mathbf y$，恰为 MF 分子。$\square$

smoke 对 216 条记录做 432 次比较，**0 违反**。

**但这不意味着相同 $P_{FA}$ 下 GLRT 的 $P_D$ 更高**：多搜 $4^{M-1}$ 个序列抬高 $H_0$ 尾部，匹配 $P_{FA}$ 需抬门限，从而损失 $P_D$。谁更强必须**实验比较**，见 smoke 报告。能量检测器**不被逐点支配**（不用相位结构）。

### 4.4 所有检测器用同一批 H1 记录，且 GLRT 只算一次

`measure_record(y, x, m_side, contract, glrt_cache)` 以 `(sha256(y), sha256(x))` 为键缓存 GLRT 结果：

* 每条记录的认证求解**至多一次**；
* `glrt_T` 与 `glrt_rho` 复用同一次求解（`glrt_rho` 的增量计时记为 0）；
* 五个统计量在同一 `(y, x)` 上计算，H1 侧 `m_side` 只传给 genie 函数，**绝不传给 GLRT**；
* 阈值评价接收的是**统计量数组**而非记录（`evaluate_from_statistics`），因此跨阈值、跨检测器复用不会触发重算。

---

## 5. 有限样本虚警率标定：单侧次序统计量容忍界

### 5.1 为什么经验分位数不够

Stage 4A 取"恰好 $k_{\text{allowed}}=\lfloor pn\rfloor$ 个超过"的值，样本内率为 $p$，但该次序统计量处**真实**超过概率的期望是 $(k_{\text{allowed}}+1)/(n+1)$：$n=80,p=0.05$ 时为 $5/81=0.0617$，相对上偏 23%。更根本的是它**不携带任何置信陈述**。

### 5.2 容忍界推导

设 $z_1..z_n$ 为 i.i.d. 连续 $H_0$ 统计量，CDF 为 $F$，升序 $z_{(1)}\le\cdots\le z_{(n)}$。取 $\eta=z_{(r)}$，判 $H_1$ 当 $z>\eta$。则 $P_{FA,\text{true}}=1-F(z_{(r)})$，而 $F(z_{(r)})=U_{(r)}\sim\mathrm{Beta}(r,n-r+1)$，故

$$
\Pr\nolimits_{\text{calib}}\big(P_{FA,\text{true}}\le p\big)
=\Pr\big(U_{(r)}\ge1-p\big)
=1-\Pr\big(\mathrm{Bin}(n,1-p)\ge r\big).
$$

取**最小**的 $r$ 使 $\Pr(\mathrm{Bin}(n,1-p)\ge r)\le\alpha$，即得分布无关保证

$$
\boxed{\;\Pr\nolimits_{\text{calib}}\big(P_{FA,\text{true}}\le p\big)\ge1-\alpha\;}
$$

且门限是满足保证的最小者（尾概率随 $r$ 递减，故有效秩集为 $\{r_{\min},..,n\}$）。有 ties 时用**严格大于**规则，保持保守。

### 5.3 无 SciPy 的稳定二项尾实现与验证

$\Pr(\mathrm{Bin}(n,q)\ge r)=I_q(r,n-r+1)$，用正则化不完全 Beta 的 modified-Lentz 连分式计算；端点（$r\le0$、$r>n$、$q\le0$、$q\ge1$、$r=n$）单独精确处理，其中 $r=n$ 直接用 $q^n$（连分式在该端点精度最差）。

**两路独立验证**：

1. **精确有理数**：`binom_sf_exact` 用 `Fraction` 直接求和 $\sum_{k=r}^{n}\binom nk q^k(1-q)^{n-k}$。对 $n\in\{1,2,5,10,20,40,80,120\}$ × $q\in\{1/20,1/2,1/1000,19/20\}$ × 全部 $r$ 共 **1176** 组对比，最大相对/绝对偏差 **1.59×10⁻¹³**。
2. **秩选择 vs 精确暴力搜索**：$n=1..60$ × 4 个 $p$，逐个用精确尾概率暴力找最小有效秩，与浮点二分结果对比，**0 失配**。测试内另做 $n=1..40$ × 3 个 $p$。
3. **Monte Carlo 覆盖验证**：$n=80,p=0.05,\alpha=0.05$，$r=80$。4000 次独立校准抽样（Exp(1) 统计量，真实 $P_{FA}=e^{-\eta}$ 可解析算出），真实 $P_{FA}\le p$ 的比例 **0.9855 ≥ 0.95** ✓。测试内另跑 600 次。

### 5.4 样本不足必须拒绝

若无有效秩，返回 **`INSUFFICIENT_CALIBRATION`**，`eta=None`、`rank=None`，并给出 `minimum_n_required` $=\lceil\ln\alpha/\ln(1-p)\rceil$。**不退回经验分位数**，也不宣称任何置信水平。`evaluate_from_statistics` 在 `eta=None` 时把 `p_fa/p_d/p_miss/p_fa_ci/p_d_ci` 全部置 `None` 并标 `formal_rates_withheld=True`（schema 与有效分支一致，避免调用方 KeyError）。

实测：

| $n$ | 目标 $p$ | 结果 | 说明 |
|---|---|---|---|
| 80 | 0.05 | **VALID**，$r=80$ | $\Pr(\mathrm{Bin}(80,0.95)\ge80)=0.95^{80}=0.01652\le0.05$；$\ge79$ 为 $0.08605>0.05$ |
| 80 | 0.01 | **INSUFFICIENT** | 需 $n\ge299$ |
| 80 | 0.001 | **INSUFFICIENT** | 需 $n\ge2995$；$r=n$ 时尾概率 $0.999^{80}=0.9231$，可达置信仅 **0.0769** |

**$n=80,p=0.05$ 的门限退化为校准样本最大值，这是保守标定的正常结果**，不得为了让门限更接近经验 95% 分位数而放松保证。`minimum_calibration_n(0.05,0.05)=59`，故 $n=80$ 刚好够用。

### 5.5 置信水平与多重比较

默认**单检测器、单几何、单目标 $P_{FA}$** 的 $1-\alpha=0.95$。每格独立标定。

本轮共 **30 格**（6 几何 × 5 检测器）per target。若要求全部格子**同时**具有 95% 置信，须用 Bonferroni $\alpha/m=0.05/30=0.001667$。实测：**该严格水平下 $n=80$ 的 30 格全部 INSUFFICIENT**（需 $n\ge125$）。smoke 同时报告 per-cell 与 family-wise 两套状态，**不把每格 95% 解释成全体同时 95%**。

### 5.6 Test $P_{FA}$ 置信区间

独立 $H_0$ test 上报告 $n$、虚警计数、经验 $P_{FA}$、**精确单侧二项上界**、Wilson（补充）。

$k=0$ 时单侧上界 $1-\alpha^{1/n}$，**此处 $\alpha$ 用对应单侧水平**（95% 单侧 → $\alpha=0.05$；双侧 95% → $\alpha/2=0.025$）。两者分别报告，不混淆：

| 观测 | 单侧 95% 上界 | 双侧 95% 上界 |
|---|---|---|
| 0/30 | 0.095034 | 0.115703 |
| 0/80 | **0.036754** | 0.045064 |
| 0/3000 | **0.000998** | 0.001229 |

**零虚警不等于零虚警概率。** 一般 $k$ 用 Clopper–Pearson（不完全 Beta 逆，二分求解），$k=0$/$k=n$ 用闭式。`test_cat17` 钉住全部边界与单/双侧区分。

---

## 6. 数值边界修复

### 6.1 `rho_interval` 溢出传播

**缺陷**：R1.3 的 `norm2_interval` 在 $\|\mathbf y\|^2$ 超出 binary64 时**刻意**返回 `(lo, +inf)`（范数只进入被报告量，为此拒绝整个最优性证明过严）。但 Stage 4A 的 `rho_interval` 做 `Fraction(y_hi)`，而 `Fraction(inf)` 抛异常。于是一条**最优性完全良定义、只是范数不可表示**的记录会让检测器崩溃。

`test_cat18c` 直接钉住该缺陷：旧函数在 `(Fraction(3), 1.0, inf)` 上抛异常，新函数返回合法区间。

**修复**：对有限/零/无穷的**全部组合**显式保守传播，保持 $0\le\rho_{\mathrm{lo}}\le\rho_{\mathrm{hi}}\le1$：

| 情形 | 处理 | 依据 |
|---|---|---|
| `y_hi == 0` | $\rho:=0$，flag `y_is_zero_rho_undefined_set_to_zero` | $\mathbf y=\mathbf0$，$0/0$ 无证据 |
| `T == 0` | $\rho_{\mathrm{lo}}=\rho_{\mathrm{hi}}=0$ | 任何正范数下 $\rho=0$ |
| `y_hi == +inf` | $\rho_{\mathrm{lo}}=0$ | 除以无界分母 |
| `y_lo == 0` 且 `T>0` | $\rho_{\mathrm{hi}}=1$ | **定理** $T\le\|\mathbf y\|^2$，非经验截断 |
| `y_lo == +inf` | $[0,1]$ + flag | 下界本身溢出，只有平凡界可辩护 |
| `T > y_hi`（有限） | `certifiable=False` + flag | 与定理矛盾，区间不自洽 |
| 巨大有理数 | `float_down_sat`/`float_up_sat` | 不抛 `OverflowError` |
| NaN 端点 / `lo>hi` / `T<0` / `y_lo<0` | `ValueError` | 明确拒绝 |

实测 12 个边界用例全部满足 $0\le\rho_{\mathrm{lo}}\le\rho_{\mathrm{hi}}\le1$ 且**无 NaN**，含 `1e300/1e308`、`10³⁰⁸`、`2⁻¹⁰⁷⁴`、`DBL_MAX` 范数、双无穷、零残差、不自洽。判决侧新增 `rho_certifiable` 前置：不自洽时返回 `UNRESOLVED`，**绝不**用区间中点悄悄判决。

端到端另测 `scale=1e±150` 的记录与全零记录，均不崩溃。

### 6.2 输入 dtype 门禁

**缺陷**：Stage 4A 在任何检查前就做 `np.ascontiguousarray(y, dtype=np.complex128)`，于是 object 数组、宽浮点、超范围整数会在认证层看到之前被**静默窄化或强转**。认证声称的是关于**原始 binary64 输入**的命题，认证前的未声明精度损失会使该声称失效。

**修复**：`validate_input_dtype` 先 `np.asarray(a)`（**不带 dtype 参数**）检查原始 dtype，再决定转换：

| 类别 | 处理 |
|---|---|
| `float16/float32/float64`、`complex64/complex128` | 接受，加宽到 binary64 **精确** |
| `bool` | 接受，0/1 精确 |
| 整数 dtype | **逐元素**验证 $\lvert v\rvert\le2^{53}$ 后接受；在**原始 dtype** 中比较，避免 uint64 先被 cast 回绕 |
| `object`、宽 `longdouble`/`clongdouble`、字符串、datetime | **拒绝** `UnsupportedInputDtype` |
| NaN / Inf | **拒绝** `ValueError` |

实际 dtype 与所执行的转换记录在 `GLRTResult.input_dtypes`。

平台注记：Windows 上 `np.longdouble` **就是** `float64`，故按 float64 接受是正确的；在 Linux 上它是 `float128`，会被拒绝。测试用 `np.dtype(np.longdouble) != np.dtype(np.float64)` 条件化，不做跨平台假断言。

**一个必须写清的区分**：门禁保证的是**加宽精确**，不是"窄化无损"。`complex128→complex64` 本身丢弃尾数位，其统计量与原记录**理应不同**。`test_cat18e` 的参考因此是"同一窄化值再加宽回来"，隔离出加宽这一步。初稿曾拿原 complex128 记录作参考，等于在测有损窄化，已修正。

---

## 7. R1.4.1 环境门禁变化（摘要）

详见 `../stage3b_r1_4_1/reports/STAGE3B_R1_4_1_ENVIRONMENT_REPORT.md`。

1. **架构成为拒绝条件**：支持集收窄为 `{AMD64, x86_64} × {Windows} × CPython 3.12/3.13 × numpy 2.x`。ARM64 等即使全部数值探针通过也拒绝——有限样本不是平台级证明。测试直接钉住"R1.4 会接受而 R1.4.1 拒绝"的差异。
2. **新增 25 个 `np.subtract`/`np.divide` 探针**：期望值由独立精确有理数 oracle 推导，含正负、精确中点、中点上下方。判别表 toward+∞/−∞/zero/ties-away 分别被 **11/11/8/6** 个探针抓住，正对照 **0**。符号零按位比较。
   * 推导出的结构事实：**正规区内两个 binary64 之商不可能恰好是中点**（需 54 位尾数），故精确除法中点只在 subnormal 区构造。
3. **新增 61 个 Fraction tie 方向用例**：偶/奇 significand 中点、正负、正规与 subnormal 边界。其中 **22** 个能区分 ties-to-away——最近性检查做不到，因为中点上两邻居等距。
4. **R1.4 数值逐字段保持**，源码未改，契约失败时不静默降级（哨兵测试证明 R1.4 从未被调用）。

---

## 8. B1 与 Full-window Exact GLRT 一致性

smoke 每几何取 6 条（每模式 1 条，SNR 0 dB）做不剪枝参考：

| 几何 | 精确相等 | B1 求解窗口数 | 全窗口求解数 | 全窗口耗时 |
|---|---|---|---|---|
| M=8 N=24 | **6/6** | 2,2,3,3,5,2 | 17 | 0.042–0.046 s |
| M=8 N=40 | **6/6** | 3,7,1,3,7,2 | 33 | 0.077–0.081 s |
| M=16 N=48 | **6/6** | 1,2,15,5,2,5 | 33 | 0.194–0.199 s |
| M=16 N=80 | **6/6** | 6,6,7,3,10,9 | 65 | 0.385–0.402 s |
| M=32 N=96 | **6/6** | 27,14,14,12,11,16 | 65 | 1.314–1.341 s |
| M=32 N=160 | **6/6** | 9,9,13,8,25,20 | 129 | 2.521–2.597 s |

**36/36 的 `T_exact` 以 `Fraction` 精确相等，`k_hat` 亦相同。** B1 只改变成本，不改变统计量。测试侧 `test_cat20d` 另在 3 种模式上验证，并核对窗口账务恒等式 `exact_solved + valid_pruned == scored == L`。

---

## 9. 测试覆盖（任务书 §7 的 20 类）

| # | 要求 | 测试 |
|---|---|---|
| 1 | 同 root seed → 完全相同 H1 | `test_cat1_same_root_seed_gives_identical_h1_record` |
| 2 | 子流 spawn key 不重复 | `test_cat2_spawn_keys_are_distinct_and_recorded` |
| 3 | 五个量分别由不同子流生成 | `test_cat3_each_quantity_comes_from_its_own_substream_by_replay` + `test_cat3b`（旧缺陷实证）+ `test_cat3c`（AST 禁 `simulate_record`） |
| 4 | H0 与 H1 seed 不重叠 | `test_cat4_h0_and_h1_seeds_do_not_overlap` |
| 5 | 两模式分布真正不同 | `test_cat5_random_blocks_and_nonuniform_have_different_distributions` |
| 6 | 相邻段可同状态 | `test_cat6_adjacent_control_segments_may_share_a_state` |
| 7 | 接收机只收 samplewise | `test_cat7_receiver_never_sees_the_true_segmentation` |
| 8 | MF 的 H0/H1 统计量与 P_FA/P_D | `test_cat8_to_11_every_detector_has_h0_and_h1_rates[matched_filter]` + `test_cat8b` |
| 9 | Energy 同上 | 同参数化 `[energy_detector]` |
| 10 | GLRT-T 同上 | 同参数化 `[glrt_T]` |
| 11 | GLRT-rho 同上 | 同参数化 `[glrt_rho]` |
| 12 | genie H0 side-info 独立生成 | `test_cat12_genie_h0_side_information_is_independent_and_prior_matched` |
| 13 | 阈值不使用 test 数据 | `test_cat13_thresholds_never_use_test_data` |
| 14 | 秩选择与精确二项尾一致 | `test_cat14_binom_sf_matches_exact_rational_and_rank_matches_brute_force` + `test_cat14b`（最小性 + MC 覆盖） |
| 15 | 样本不足返回 INSUFFICIENT | `test_cat15_insufficient_calibration_refuses_and_withholds_rates` |
| 16 | ties 用严格大于 | `test_cat16_ties_use_the_strict_greater_rule_and_stay_conservative` |
| 17 | P_FA 置信区间边界 | `test_cat17_confidence_interval_boundaries_are_exact` |
| 18 | rho 溢出与极端数值 | `test_cat18_*`（12 参数化边界 + 拒绝 + 旧缺陷 + 端到端 + dtype 接受/拒绝/先验证后转换） |
| 19 | R1.4.1 减/除/tie 门禁 | `test_cat19_r141_gates_are_live_inside_the_detection_path` + `test_stage3b_r1_4_1.py` 全部 24 项 |
| 20 | 原 GLRT 数学与 Full-window 回归 | `test_cat20_full_enumeration_matches_glrt`（M=1..4）、`test_cat20b`（两种 GLRT vs profile likelihood）、`test_cat20c`（gauge + 界）、`test_cat20d`（B1 vs 全窗口）、`test_cat20e`（UNRESOLVED） |

核心数学测试一律有**独立精确参考**：相关量从原始 binary64 用 `Fraction` 提升、QPSK 显式枚举、二项尾用精确有理数求和。**不存在两个共享同一 float64 相关量的实现互证。**

结果：**82 passed in 34.64s**（R1.4.1 24 + Stage 4A-R1 58）。

---

## 10. 本轮修正的自身错误

| # | 错误 | 性质 | 修正 |
|---|---|---|---|
| 1 | `_bracket` 对正下溢值返回 `−0.0` 作下邻 | 符号零处理错，会让 `+2⁻¹⁰⁷⁵` 的 tie 结果变号 | 按 `q` 符号归一化零；探针改按位比较 |
| 2 | 最小正规数边界中点期望写成最大 subnormal | 奇偶判断写反（最大 subnormal 尾数奇、最小正规数偶 → 应向上） | 改为 `smallest_normal_boundary_ties_up` |
| 3 | 断言 `pos_odd_sig_midpoint` 能区分 ties-away | 与数学事实相反：正数 odd 中点上两规则一致 | 改为 `is False`，补 even 侧与 subnormal 侧 |
| 4 | 跨内层路由比较 `symbols` | R1.4 默认穷举、R1.4.1 默认扫描，并列最优时返回不同等价序列 | 显式对齐 `allow_exact_enumeration=False`，另断言跨路由 `T_exact` 相同 |
| 5 | fixture 用 `n_cal=40` | 低于 `minimum_calibration_n(0.05,0.05)=59`，标定正确拒绝导致 5 个检测器测试全失败 | 改 80，并加 `assert n_cal >= minimum_n` 前提 |
| 6 | ties 测试用 rank=n 的样本 | rank=n 时 `n_exceed==n-r==0`，构造不出 ties | 改用 n=200、100+100 重复值，使 rank<n |
| 7 | 双侧 Clopper–Pearson 下界期望用 α=0.05 | 双侧应为 α/2=0.025 | 修正期望 |
| 8 | dtype 测试拿原 complex128 作参考 | 测的是有损窄化而非精确加宽 | 参考改为"同窄化值再加宽" |
| 9 | `evaluate_from_statistics` 拒绝分支缺 `p_fa_ci` 等键 | schema 不一致导致调用方 KeyError | 补齐为统一 None |
| 10 | 测试中 `assert ... or True` | 恒真断言 | 删除，改为纯 AST 结构检查 |
| 11 | smoke 报告的 $P_{FA}$ 区间表 | **把单侧上下界误当成双侧区间**，且多个数值未核算 | 逐个重算 Clopper–Pearson 单/双侧值并替换全表 |
| 12 | 成本比与低 SNR 倍数引用了旧轮数据 | 未用本轮实测 | 改为本轮逐几何比值（390–13600× / 850–33400×）与 4.4×/7.6× |

---

## 11. 尚未解决的问题

1. **family-wise 置信在 n=80 下全部不足**：Bonferroni α/30 需 n≥125，30 格全 INSUFFICIENT。Stage 4B 若要同时保证，必须加大校准样本或改用其他经证明的 family-wise 方法。
2. **每 SNR 格仅 12 条 H1**，$P_D$ 置信区间极宽（如 0.583 的双侧 95% 区间约 [0.29, 0.84]）。**不足以声称任何检测器优劣具有统计显著性**，见 smoke 报告的明确声明。
3. **`glrt_rho` 系统性弱于 `glrt_T`**：未知方差版本付出代价。是否进入主文需 4B 大样本判断，本轮只报告现象。
4. **能量检测器在大 M 下与 GLRT 竞争甚至更好**（M=32/N=96 overall 0.722 vs 0.694）。这是对"GLRT 必然更好"预期的反例，必须如实进入 4B 的对照设计，不能靠调统计量消除。
5. **genie 并非逐格最优**（M=32/N=160 与 GLRT-T、energy 同为 0.667），与"不声称严格上界"的立场一致，但其 side-information 先验匹配是否最优仍可议。
6. **认证成本**：GLRT 每记录 10.6 ms（M=8）→ 480.9 ms（M=32/N=160），而 MF 为 0.025–0.035 ms、genie 为 0.012–0.014 ms，实测比值 **390–13600×（对 MF）、850–33400×（对 genie）**。且成本随 SNR 变化：本轮 M=32 的 −6 dB 比 +8 dB 贵 **4.4×（N=96）/ 7.6×（N=160）**。M=320/N=3200 的预算须按低 SNR 最坏情形估。
7. **平台覆盖窄**：仅 Windows/AMD64/CPython 3.12/numpy 2.x。换平台需先补验证，否则一律拒绝认证。
8. **`UNRESOLVED` 与退化情形未被 smoke 触发**（216 条全 `CERTIFIED_UNIQUE`、0 退化标记）。这些路径由测试覆盖，但**未触发不等于已验证**。
9. **复数 ufunc 的舍入未单独构造探针**：其实部/虚部走标量路径是推断而非实测。
10. **$N=M$ 几何未进 smoke**（仅测试覆盖 $L=1$）。$\rho$ 在 $L=1$ 与 $L\gg1$ 下分布差别大，门限须逐几何标定。