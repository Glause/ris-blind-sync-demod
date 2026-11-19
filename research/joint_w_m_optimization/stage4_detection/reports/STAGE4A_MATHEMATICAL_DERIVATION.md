# Stage 4A 数学推导：非合作 RIS 调制 LFM 回波的 GLRT 检测

**分支** `research/joint-w-m-optimization`
**依据** `SPL_RESEARCH_PLAN.md`（2026-11-19 修订版，唯一有效计划）
**范围** 推导 + 参考实现的数学说明。文献检索与创新性结论属 R2，由 ChatGPT 独立完成，本文不做任何文献判断。
**前置** Stage 3B-R1.4 数值环境契约（`stage3b_r1_4/reports/STAGE3B_R1_4_ENVIRONMENT_AUDIT.md`）

---

## 0. 本轮的任务转变

Stage 1–3B-R1.4 解决的是**条件**精确 ML：*已知回波存在*，求其时延与调制，并给出可认证的全局最优性。
Stage 4A 解决的是它前面的那个问题：

$$
\boxed{\text{非合作目标存在性检测}\;\longrightarrow\;\text{精确时延估计}\;\longrightarrow\;\text{QPSK 超表面状态恢复}}
$$

这不是把旧统计量换个名字。旧任务里 $\mathbf m$ 的参数空间是给定的分段结构；新任务里**目标是否存在本身是待检验的假设**，且接收机对调制结构一无所知。

---

## 1. 冻结的物理场景与信息集

雷达与超表面**完全非合作**。

| 雷达知道 | 雷达不知道 |
|---|---|
| 自己发射的 LFM 波形 $\mathbf x$ | 目标是否存在 |
| QPSK 四态相位集合 $\mathcal Q=\{1,\mathrm j,-1,-\mathrm j\}$ | 回波时延 $k$ |
| 记录长度 $N$、脉冲长度 $M$ | 传播复增益 $g$ |
| 噪声方差 $\sigma^2$（或仅知其在两假设下共享） | QPSK 状态序列 $\mathbf m$ |
| | 状态切换时刻、切换次数 |
| | 分段数量、每段保持时间 |

**关键约束**：不允许假设接收端知道分段矩阵 $S$。

### 1.1 为什么主模型必须是 samplewise

设真实调制是分段保持的：$\mathbf m = S\mathbf b$，其中 $S\in\{0,1\}^{M\times B}$ 由段长决定，$\mathbf b\in\mathcal Q^B$。
对**任意**合法分段（任意 $B$、任意段长组合），都有

$$
S\mathbf b \in \mathcal Q^M .
$$

因此

$$
\bigcup_{\text{所有合法分段}} \{S\mathbf b:\mathbf b\in\mathcal Q^B\}\;\subseteq\;\mathcal Q^M,
$$

且反向包含也成立（取 $S=I_M$、$B=M$ 即得整个 $\mathcal Q^M$）。所以

$$
\boxed{\;\mathbf m\in\mathcal Q^M\quad\Longleftrightarrow\quad S=I_M,\;B=M\;}
$$

是**恰好覆盖所有分段保持序列、且不多不少**的模型。它不需要固定 $B$、$q$ 或切换周期，未知边界与未知段数被隐式覆盖。

推论（实现层面的硬约束）：

* 接收机侧一律 `Segmentation.from_lengths([1] * M)`；
* 真实分段只存在于数据生成器，**不得**传入 GLRT 或 B1；
* `glrt_detect(y, x, ...)` **没有 segmentation 参数**，真值无法通过实参泄漏（`test_category6` 用 `inspect.signature` 钉住这一点）。

代价是搜索空间从 $4^B$ 涨到 $4^M$。这个代价由 R1.2 的有理相位扫描承担：它对**任意** $B$ 都是 $O(B^2)$ 且精确，因此 $B=M$ 并不带来指数成本。详见 §12。

---

## 2. 符号与假设

### 2.1 符号

| 记号 | 定义 |
|---|---|
| $\mathbf y\in\mathbb C^N$ | 接收记录 |
| $\mathbf x\in\mathbb C^M$ | 雷达已知的单位幅度 LFM 参考，$\lvert x_i\rvert=1$ |
| $X=\operatorname{diag}(\mathbf x)$ | $M\times M$ 对角调制矩阵 |
| $P_k\in\{0,1\}^{N\times M}$ | 插入矩阵，$(P_k)_{i,j}=1\iff i=k+j$ |
| $\mathcal K=\{0,\dots,L-1\}$ | 合法时延集，$L=N-M+1$ |
| $\mathcal Q=\{1,\mathrm j,-1,-\mathrm j\}$ | QPSK 字母表（高斯整数单位） |
| $E_x=\lVert\mathbf x\rVert_2^2$ | 参考能量；数学上 $=M$ |
| $\mathbf c_k=X^H P_k^H\mathbf y$ | 第 $k$ 窗的相关向量，$\in\mathbb C^M$ |
| $\mathbf s_{k,\mathbf m}=P_k X\mathbf m$ | 候选回波波形 |

两个恒等式（后面反复使用）：

$$
P_k^H\mathbf y=\mathbf y[k:k+M],\qquad P_k^H P_k=I_M .
$$

### 2.2 假设清单

* **A1** $\mathbf w\sim\mathcal{CN}(0,\sigma^2 I_N)$，圆对称、样本间白。
* **A2** 单目标、单脉冲、无多径。
* **A3** 时延是**整数样本**索引 $k\in\mathcal K$；分数时延不在本阶段。
* **A4** $\lvert x_i\rvert=1$，故 $X$ 对角且 $X^HX=I_M$（数学上）。
* **A5** $\mathbf m\in\mathcal Q^M$，故 $\lvert m_i\rvert=1$。
* **A6** $g\in\mathbb C$ 是**未知确定量**，不是随机量 —— 因此用 ML 消去而非 Bayesian 积分。
* **A7** $\sigma^2$ 已知，或在 $H_0/H_1$ 下**共享**同一未知值。两假设下方差不同会改变推导（§7.4）。
* **A8** 运行环境满足 R1.4 数值契约（binary64 最近舍入/ties-to-even、渐进下溢、`np.sqrt` 正确舍入、`float(Fraction)` 正确舍入、CPython 3.12/3.13）。
* **A9** 无脉内多普勒（`simulate_record` 对 `doppler_hz != 0` 直接抛 `NotImplementedError`，是显式延期项而非隐含假设）。

### 2.3 复高斯噪声方差的定义（必须写明）

$$
\mathbf w\sim\mathcal{CN}(0,\sigma^2 I_N)
\;\Longrightarrow\;
\mathbb E\lvert w_i\rvert^2=\sigma^2,\quad
\operatorname{Re}w_i,\operatorname{Im}w_i\ \text{独立}\sim\mathcal N(0,\sigma^2/2).
$$

密度为

$$
p(\mathbf y;\boldsymbol\mu,\sigma^2)=(\pi\sigma^2)^{-N}\exp\!\big(-\lVert\mathbf y-\boldsymbol\mu\rVert^2/\sigma^2\big).
$$

注意是 $\pi\sigma^2$ 而非 $2\pi\sigma^2$。**约定错一倍会把所有门限移动 3 dB**，所以生成器 `h0_record` 用
`sqrt(sigma2/2) * (n_r + 1j*n_i)`，并在返回的 info 中写明 `noise_convention = "E|w_i|^2 = sigma^2"`；
`test_category4` 用 32768 个样本的经验功率钉住它。§13.2 给出一个独立的解析交叉验证。

---

## 3. 假设检验问题

$$
H_0:\ \mathbf y=\mathbf w,
\qquad
H_1:\ \mathbf y=g\,P_k X\mathbf m+\mathbf w,
\quad k\in\mathcal K,\ \mathbf m\in\mathcal Q^M,\ g\in\mathbb C .
$$

$H_1$ 是**复合**假设，讨厌参数为 $(k,\mathbf m,g)$，其中 $k,\mathbf m$ 离散、$g$ 连续。
$H_0$ 在 $\sigma^2$ 已知时是简单假设，在 $\sigma^2$ 未知时也是复合的。

候选波形能量：

$$
\lVert\mathbf s_{k,\mathbf m}\rVert^2
=\mathbf m^H X^H P_k^H P_k X\mathbf m
=\mathbf m^H X^H X\mathbf m
=\sum_{i=0}^{M-1}\lvert x_i\rvert^2\lvert m_i\rvert^2
=E_x .
\tag{3.1}
$$

由 A4/A5，这**与 $k$ 和 $\mathbf m$ 无关**。这一点是后面所有消去能成立的前提：能量不随讨厌参数变化，否则 ML 增益会带一个 $\mathbf m$ 相关的分母。

> **binary64 注记**：在浮点上 $\lvert x_i\rvert^2=1\pm\varepsilon$，所以精确有理数提升后的
> $E_x=\sum_i\lvert x_i\rvert^2$ 与整数 $M$ 相差 $O(M\varepsilon)$。认证路径全程使用
> `exact_e_x(x)` 这个**精确有理数**，不使用 $M$，因此 (3.1) 在提升后的值上仍是恒等式，
> 不引入任何近似。解析预测（§13.2）用数学值 $E_x=M$，与实测在浮点噪声内一致。

---

## 4. 复增益的 ML 消去

固定 $(k,\mathbf m)$，记 $z=\mathbf m^H\mathbf c_k$。注意

$$
\mathbf s_{k,\mathbf m}^H\mathbf y=\mathbf m^H X^H P_k^H\mathbf y=\mathbf m^H\mathbf c_k=z .
$$

残差展开：

$$
\begin{aligned}
\lVert\mathbf y-g\mathbf s\rVert^2
&=(\mathbf y-g\mathbf s)^H(\mathbf y-g\mathbf s)\\
&=\lVert\mathbf y\rVert^2-\bar g\,\mathbf s^H\mathbf y-g\,\mathbf y^H\mathbf s+\lvert g\rvert^2\lVert\mathbf s\rVert^2\\
&=\lVert\mathbf y\rVert^2-2\operatorname{Re}(\bar g z)+\lvert g\rvert^2 E_x .
\end{aligned}
$$

在 $\mathbb C$ 上配方：

$$
E_x\Big\lvert g-\frac{z}{E_x}\Big\rvert^2
=E_x\lvert g\rvert^2-2\operatorname{Re}(\bar g z)+\frac{\lvert z\rvert^2}{E_x},
$$

故

$$
\lVert\mathbf y-g\mathbf s\rVert^2
=\underbrace{\lVert\mathbf y\rVert^2-\frac{\lvert z\rvert^2}{E_x}}_{\text{与 }g\text{ 无关}}
+E_x\Big\lvert g-\frac{z}{E_x}\Big\rvert^2 .
\tag{4.1}
$$

第二项 $\ge 0$ 且仅在 $g=z/E_x$ 处为 0，于是

$$
\boxed{\;\hat g_{\mathrm{ML}}(k,\mathbf m)=\frac{\mathbf m^H\mathbf c_k}{E_x}\;}
\tag{4.2}
$$

$$
\min_{g\in\mathbb C}\lVert\mathbf y-g\mathbf s\rVert^2
=\lVert\mathbf y\rVert^2-J_k(\mathbf m),
\qquad
\boxed{\;J_k(\mathbf m)=\frac{\lvert\mathbf m^H\mathbf c_k\rvert^2}{E_x}\;}
\tag{4.3}
$$

(4.1) 是**恒等式**，不是近似；它在精确有理数上成立，因此认证路径可以直接使用。

---

## 5. 联合统计量

对离散讨厌参数取最大：

$$
\boxed{\;
T(\mathbf y)=\max_{k\in\mathcal K}\ \max_{\mathbf m\in\mathcal Q^M} J_k(\mathbf m)
=\max_{k,\mathbf m}\frac{\lvert\mathbf m^H\mathbf c_k\rvert^2}{E_x}\;}
\tag{5.1}
$$

等价地，$T$ 是**全记录残差的最小化**：

$$
\min_{k,\mathbf m,g}\lVert\mathbf y-g P_kX\mathbf m\rVert^2=\lVert\mathbf y\rVert^2-T(\mathbf y).
\tag{5.2}
$$

(5.2) 说明 $T$ 就是"能被一个合法 RIS 调制 LFM 回波解释掉的能量"。这个解释在 §7 的未知方差推导里直接变成似然。

---

## 6. 已知噪声方差的 GLRT

$H_0$ 下 $\boldsymbol\mu=0$。在 $(k,\mathbf m)$ 处 profile 掉 $g$ 后的似然比为

$$
\Lambda(k,\mathbf m)
=\frac{(\pi\sigma^2)^{-N}\exp\!\big(-(\lVert\mathbf y\rVert^2-J_k(\mathbf m))/\sigma^2\big)}
{(\pi\sigma^2)^{-N}\exp\!\big(-\lVert\mathbf y\rVert^2/\sigma^2\big)}
=\exp\!\Big(\frac{J_k(\mathbf m)}{\sigma^2}\Big).
$$

$(\pi\sigma^2)^{-N}$ 完全约掉。对 $(k,\mathbf m)$ 取最大，$\exp$ 单调递增，故

$$
\boxed{\;\log\Lambda=\frac{T(\mathbf y)}{\sigma^2}\;}
\tag{6.1}
$$

**检测规则**

$$
T(\mathbf y)>\eta\quad\Longrightarrow\quad\text{判 }H_1 .
\tag{6.2}
$$

$\eta$ 与 $\eta_{\log\Lambda}=\eta/\sigma^2$ 一一对应。实现上**直接比较 $T$ 与 $\eta$**，不先做除法：
`known_variance_decision` 把 $\eta$ 提升为 `Fraction(eta)`，与精确有理数 $T$ 比较，避免一次可能跨越门限的舍入。
规则是严格 `>`，故 $T=\eta$ 判 $H_0$，并记录 `exact_equality_with_threshold`。

### 6.1 单项的零分布与非中心分布

固定 $(k,\mathbf m)$，$\mathbf s^H\mathbf y$ 是高斯向量的线性泛函。

* $H_0$：$\mathbf s^H\mathbf y\sim\mathcal{CN}(0,\sigma^2 E_x)$，故
  $\dfrac{\lvert\mathbf s^H\mathbf y\rvert^2}{\sigma^2 E_x}\sim\mathrm{Exp}(1)=\tfrac12\chi^2_2$。
* $H_1$ 在真 $(k,\mathbf m)$：$\mathbf s^H\mathbf y=gE_x+\mathbf s^H\mathbf w$，故
  $\dfrac{\lvert\mathbf s^H\mathbf y\rvert^2}{\sigma^2E_x}\sim\tfrac12\chi'^2_2(\lambda)$，
  $\lambda=\dfrac{2\lvert g\rvert^2E_x}{\sigma^2}=2M\cdot\mathrm{SNR}_{\text{lin}}$，
  均值 $1+\lambda/2=1+M\cdot\mathrm{SNR}_{\text{lin}}$。

这就是脉压增益 $M$。**但 $T$ 是这些量的最大值，不是其中任何一个**，所以 $\tfrac12\chi^2_2$ 的分位数不能直接当门限。见 §11。

---

## 7. 未知噪声方差的 GLRT

设 $\sigma^2$ 未知且在 $H_0/H_1$ 下**共享**（A7）。两边都要 profile 掉 $\sigma^2$。

### 7.1 $H_0$ 侧

$$
\log p_0=-N\log(\pi\sigma^2)-\frac{\lVert\mathbf y\rVert^2}{\sigma^2},
\qquad
\frac{\partial}{\partial\sigma^2}=-\frac{N}{\sigma^2}+\frac{\lVert\mathbf y\rVert^2}{\sigma^4}=0
$$

$$
\boxed{\;\hat\sigma_0^2=\frac{\lVert\mathbf y\rVert^2}{N}\;}
\tag{7.1}
$$

二阶导 $N/\sigma^4-2\lVert\mathbf y\rVert^2/\sigma^6$ 在 $\hat\sigma_0^2$ 处为 $-N/\hat\sigma_0^4<0$，确为极大。代回：

$$
\max_{\sigma^2}p_0=(\pi\hat\sigma_0^2)^{-N}e^{-N}.
$$

### 7.2 $H_1$ 侧

在 $(k,\mathbf m)$ 处残差 $R(k,\mathbf m)=\lVert\mathbf y\rVert^2-J_k(\mathbf m)$，同法得

$$
\hat\sigma_1^2(k,\mathbf m)=\frac{R(k,\mathbf m)}{N},
\qquad
\max_{\sigma^2}p_1=\big(\pi R/N\big)^{-N}e^{-N}.
$$

$R$ 越小似然越大，故对 $(k,\mathbf m)$ 取最大等价于取 $R_{\min}=\lVert\mathbf y\rVert^2-T$：

$$
\boxed{\;\hat\sigma_1^2=\frac{\lVert\mathbf y\rVert^2-T(\mathbf y)}{N}\;}
\tag{7.2}
$$

### 7.3 比值与单调等价统计量

$e^{-N}$ 与 $\pi^{-N}$ 约掉：

$$
\boxed{\;
\Lambda=\left(\frac{\hat\sigma_0^2}{\hat\sigma_1^2}\right)^{\!N}
=\left(\frac{\lVert\mathbf y\rVert^2}{\lVert\mathbf y\rVert^2-T(\mathbf y)}\right)^{\!N}
=(1-\rho)^{-N},
\qquad
\rho=\frac{T(\mathbf y)}{\lVert\mathbf y\rVert^2}\;}
\tag{7.3}
$$

**单调性证明**：对 $\rho\in[0,1)$，

$$
\frac{\mathrm d}{\mathrm d\rho}(1-\rho)^{-N}=N(1-\rho)^{-N-1}>0 .
$$

故 $\Lambda>\eta_\Lambda\iff\rho>\eta_\rho$，其中

$$
\boxed{\;\eta_\rho=1-\eta_\Lambda^{-1/N}\;}
\tag{7.4}
$$

**检测规则**

$$
\rho(\mathbf y)>\eta_\rho\quad\Longrightarrow\quad\text{判 }H_1 .
\tag{7.5}
$$

实现选 $\rho$ 而非 $\Lambda$，理由有三：$\rho\in[0,1]$ 有界；尺度无关（$\mathbf y\to c\mathbf y$ 时 $\rho$ 不变，$\Lambda$ 也不变但数值范围极大）；$\Lambda$ 在 $\rho\to1$ 时溢出，而 $\rho$ 不会。
`test_category3` 用精确有理数直接构造 $\Lambda=(\lVert\mathbf y\rVert^2/(\lVert\mathbf y\rVert^2-T))^N$，验证 (7.4) 的映射在两侧给出相同判决。

### 7.4 如果两假设下方差不同会怎样

若 $H_0$ 用 $\sigma_0^2$、$H_1$ 用 $\sigma_1^2$ 且**互不共享**，则 (7.3) 的 $N$ 次幂结构仍在，但 $\hat\sigma_0^2,\hat\sigma_1^2$ 的估计不再由同一个 $\lVert\mathbf y\rVert^2$ 锚定，$\rho$ 的单调等价性需要重新推导，且 $H_1$ 侧多出一个自由尺度参数会削弱检测力。本阶段**不采用**该设定，A7 明确共享。

---

## 8. $0\le T\le\lVert\mathbf y\rVert^2$ 的证明

这是 $\rho\in[0,1]$ 的依据，也是 §10 区间裁剪的合法性来源。

**非负性**：$J_k(\mathbf m)=\lvert\mathbf m^H\mathbf c_k\rvert^2/E_x\ge0$，$E_x>0$，故 $T\ge0$。

**上界**：由 Cauchy–Schwarz 与 (3.1)，

$$
\lvert\mathbf s_{k,\mathbf m}^H\mathbf y\rvert^2
\le\lVert\mathbf s_{k,\mathbf m}\rVert^2\lVert\mathbf y\rVert^2
=E_x\lVert\mathbf y\rVert^2
\;\Longrightarrow\;
J_k(\mathbf m)\le\lVert\mathbf y\rVert^2 .
$$

对 $(k,\mathbf m)$ 取最大即得 $T\le\lVert\mathbf y\rVert^2$。$\square$

**取等条件**：Cauchy–Schwarz 取等当且仅当 $\mathbf y\parallel\mathbf s_{k,\mathbf m}$，即
$\mathbf y=g P_kX\mathbf m$ 对某个 $g\in\mathbb C$ —— **无噪且完全匹配**。
此时 $\hat\sigma_1^2=0$，$\Lambda=+\infty$，$\rho=1$。

在 $H_0$ 下（连续噪声）该事件概率为 0：$\{\mathbf y: \mathbf y\parallel\mathbf s_{k,\mathbf m}\text{ 对某个 }(k,\mathbf m)\}$ 是 $L\cdot4^{M-1}$ 条复一维子空间的并，在 $\mathbb C^N$ 中测度为零（$N\ge1$）。
但它**会在无噪生成记录上出现**，所以必须显式处理而不是当作不可能。

`test_category9` 对全部 6 种分段模式 × 3 个 SNR 用**精确有理数**验证该不等式；smoke 对每条记录验证并计数违反。

---

## 9. 退化情形（逐条显式处理）

| 情形 | 数学状态 | 实现行为 |
|---|---|---|
| $\mathbf y=\mathbf 0$ | $T=0$、$\lVert\mathbf y\rVert^2=0$、$\rho=0/0$ 未定义；$\hat\sigma_0^2=0$ 使密度退化 | $\rho:=0$，打标记 `y_is_zero_rho_undefined_set_to_zero`，判 $H_0$。已知方差检验不受影响（$T=0$） |
| 零残差 $T=\lVert\mathbf y\rVert^2$ | $\hat\sigma_1^2=0$，$\Lambda=+\infty$，$\rho=1$ | 判 $H_1$，打标记 `zero_residual_possible_lambda_may_be_infinite` |
| $\rho$ 区间跨越 $\eta_\rho$ | 认证信息不足以判决 | `UNRESOLVED`，**绝不**用区间中点悄悄比较 |
| 搜索本身 `UNRESOLVED` | 统计量未被认证 | 两种检验都返回 `UNRESOLVED`，理由点名搜索状态 |
| $N=M$（最短合法记录） | $L=1$，只有一个窗口 | 正常处理；`test_category11` 钉住 `n_windows_scored == 1` |
| $N<M$ | 无合法窗口 | `ValueError`，不返回退化统计量 |
| $\mathbf x$ 为空 | $E_x=0$，(4.2) 分母为零 | `ValueError` |
| 极弱信号（$-20$ dB） | $T$ 仍精确、仍认证 | 正常返回；`test_category11` 验证 |

### 9.1 为什么零残差只能报"可能"

$T$ 是精确有理数，但 $\lVert\mathbf y\rVert^2$ 只有认证区间 $[y_{\mathrm{lo}},y_{\mathrm{hi}}]$。
残差区间为 $[y_{\mathrm{lo}}-T,\;y_{\mathrm{hi}}-T]$，它**包含 0** 当且仅当 $T\ge y_{\mathrm{lo}}$（因 $T\le\lVert\mathbf y\rVert^2\le y_{\mathrm{hi}}$ 恒成立）。

* 当范数可精确表示时区间塌缩，$T\ge y_{\mathrm{lo}}$ 退化为等式判定，此时"零残差"是确定的；
* 当区间被外扩过时，只能断定"可能"。

实现用 `zero_residual_possible = (T >= y_lo)` 并如实命名为 *possible*。
**早期草稿写成 `y_lo <= T and T >= y_hi`，在外扩区间下永假**，等于把该情形静默丢弃；已修正并由 `test_category10` 钉住。

---

## 10. $\rho$ 的认证区间

$T$ 精确，$\lVert\mathbf y\rVert^2\in[y_{\mathrm{lo}},y_{\mathrm{hi}}]$（R1.3 的向外树形归约）。
$\rho=T/\lVert\mathbf y\rVert^2$ 对 $T$ 递增、对范数递减，故角点组合给出

$$
\rho_{\mathrm{lo}}=\frac{T}{y_{\mathrm{hi}}},\qquad
\rho_{\mathrm{hi}}=\frac{T}{y_{\mathrm{lo}}} .
\tag{10.1}
$$

两端各再做一次向外 `nextafter`，保证区间包含真值。边界处理：

* $y_{\mathrm{hi}}=0$：$\mathbf y$ 全零，走 §9 第一行；
* $y_{\mathrm{lo}}=0$ 且 $T>0$：$\rho_{\mathrm{hi}}=+\infty$，由 §8 的定理裁剪到 1；
* 裁剪到 $[0,1]$ **依据的是已证明的 $T\le\lVert\mathbf y\rVert^2$**，不是经验截断；
* 若外扩后 $\rho_{\mathrm{hi}}<\rho_{\mathrm{lo}}$（只在极端退化下可能），令二者相等，不返回空区间。

判决（`unknown_variance_decision`）：

$$
\begin{cases}
\rho_{\mathrm{lo}}>\eta_\rho &\Rightarrow H_1\\
\rho_{\mathrm{hi}}\le\eta_\rho &\Rightarrow H_0\\
\text{否则} &\Rightarrow \texttt{UNRESOLVED}
\end{cases}
$$

前置条件：`certification_status` $\in$ {`CERTIFIED_UNIQUE`, `CERTIFIED_TIED_MIN_K`}。否则直接 `UNRESOLVED`。
**未认证的统计量不能支撑已认证的检测判决** —— 这是 `test_category14` 的内容。

---

## 11. 全局相位歧义（gauge）

对任意 $q\in\mathcal Q$，映射

$$
\mathbf m\mapsto q\mathbf m,\qquad g\mapsto g/q
\tag{11.1}
$$

保持回波不变：

$$
(g/q)\,P_kX(q\mathbf m)=g\,P_kX\mathbf m
$$

（$X$ 对角、$q$ 是标量，故可交换）。且 $\lvert q\rvert=1$ 给出

$$
J_k(q\mathbf m)=\frac{\lvert\overline q\,\mathbf m^H\mathbf c_k\rvert^2}{E_x}=J_k(\mathbf m).
\tag{11.2}
$$

**结论**：

1. $T$ 是 gauge 不变量；
2. 最优解集是若干条**大小恰为 4** 的 gauge 轨道之并（$\mathbf m\ne\mathbf 0$，故 $q\mathbf m=\mathbf m\iff q=1$）；
3. 增益估计反向旋转：$\hat g(q\mathbf m)=\overline q\,\hat g(\mathbf m)$，与 $g\mapsto g/q=\overline q g$ 一致，乘积 $g\mathbf m$ 不变；
4. **绝对状态相位不可辨识**。没有外部相位参考时，只能恢复到 gauge 等价类。

因此所有恢复指标必须 **gauge-aligned**：`gauge_align(s)` 返回 $(\overline{s_0}\cdot s,\;s_0)$，把首符号旋到 1。
未对齐的 SER 会把四重歧义算成 75% 的错误率，是无意义的数字。

`test_category7` 的写法值得说明：它**不**断言旋转前后 $\mathbf y$ 逐位相同。
在 binary64 中 $(g\overline q)\mathbf x$ 与 $\overline q(g\mathbf x)$ 的结合顺序不同，舍入点不同，实测差 1 ulp（$2.22\times10^{-16}$）。
断言逐位相同等于在测浮点结合律，不是在测 gauge 不变性。改为断言三件真正重要的事：

* 旋转后脉冲与原脉冲在 $\le4$ ulp 内一致（物理等价在浮点精度内成立）；
* 对**同一个** $\mathbf y$，$T$ 完全不变（统计量只是 $\mathbf y$ 的函数）；
* **gauge-aligned SER 对真值的四种旋转完全相同** —— 这正是论文 SER/准确率数字所依赖的性质。

`test_category8` 另钉住 `gauge_align` 的代数性质与非法输入拒绝。

---

## 12. 门限：为什么不能用单匹配滤波器的卡方门限

### 12.1 相关性来源

$T$ 是 $L\cdot4^M$ 个候选的最大值，这些候选**高度相关**：

* **窗口间**：相邻窗口共享 $M-1$ 个样本，$\mathbf c_k$ 与 $\mathbf c_{k+1}$ 强相关；
* **序列间**：$\mathbf m$ 与 $-\mathbf m$、$\mathrm j\mathbf m$ 给出**完全相同**的 $J$（§11），故 $4^M$ 个序列只有 $4^{M-1}$ 个不同取值；其余序列之间也只差若干符号翻转，相关系数接近 1；
* **跨维度**：$(k,\mathbf m)$ 与 $(k',\mathbf m')$ 在 $k\approx k'$ 且 $\mathbf m\approx\mathbf m'$ 时几乎同一个泛函。

所以 $T/\sigma^2$ **不是** $\tfrac12\chi^2_2$，也不是 $L\cdot4^M$ 个独立指数变量的最大值。任何把单匹配滤波门限直接搬过来的做法都是错的。

### 12.2 联合界：随 $M$ 迅速失效，但在门限尺度上只温和膨胀

Bonferroni/union bound 给出

$$
\Pr\nolimits_{H_0}\!\big(T/\sigma^2>t\big)\;\le\;L\cdot4^{M-1}\,e^{-t}.
$$

（$4^{M-1}$ 而非 $4^M$：§11 的四重 gauge 使 $4^M$ 个序列只有 $4^{M-1}$ 个不同取值。）

**实测**（smoke，$\sigma^2=1$，$t$ 取 $n=80$ 校准样本的最大值）：

| $M$ | $N$ | $L$ | $L\cdot4^{M-1}$ | 经验 $t_{\max}$ | 联合界在该 $t$ 的值 | 界是否有效（$<1$） |
|---|---|---|---|---|---|---|
| 8 | 24 | 17 | $2.785\times10^{5}$ | 18.0932 | **0.003864** | 是 |
| 8 | 40 | 33 | $5.407\times10^{5}$ | 16.1779 | **0.05093** | 是 |
| 16 | 48 | 33 | $3.543\times10^{10}$ | 22.4989 | 6.002 | **否（空泛）** |
| 16 | 80 | 65 | $6.979\times10^{10}$ | 24.8741 | 1.099 | **否（临界空泛）** |
| 32 | 96 | 65 | $2.998\times10^{20}$ | 36.3462 | $4.919\times10^{4}$ | **否** |
| 32 | 160 | 129 | $5.949\times10^{20}$ | 39.2302 | $5.457\times10^{3}$ | **否** |

准确的结论分两层，**不可夸大任何一层**：

1. **作为概率界，它在 $M\ge16$ 时已经空泛**（值 $\ge1$，即"概率不超过几千"），因此**不能用来认证任何目标 $P_{FA}$**。$M=8$ 时它尚有信息量（0.0039 / 0.051）。失效随 $M$ 迅速加剧，因为 $4^{M-1}$ 指数增长而经验门限只近似对数增长。
2. **作为门限初值，它的膨胀是温和的**：要令界 $\le10^{-3}$ 需 $t\ge\ln(L\cdot4^{M-1}/10^{-3})$，实测为 19.45 / 20.11 / 31.20 / 31.88 / 54.06 / 54.74，与经验 $t_{\max}$ 之比仅 **1.08×–1.49×**。指数尾取对数把巨大的概率松弛压缩成了温和的门限松弛。

所以正确说法是：**联合界不能替代 Monte Carlo 标定（它在本问题规模上无法认证目标虚警率），但也不是"松到毫无参考价值"**。

> 本节初稿曾断言"联合界松到没有工程价值"并只给出 $M=32$ 的 54.7。那是不准确的：
> 它忽略了 $M=8$ 时界仍 $<1$，也忽略了概率松弛与门限松弛之间的对数压缩。已用实测表替换。

### 12.3 本阶段采用的做法

* 经验上分位数标定，**不拟合任何参数化尾部**（卡方/Gumbel 外推是建模假设，计划要求单独验证，不能替代 Monte Carlo）；
* **calibration 与 test 用不相交的 $H_0$ 样本**，种子由不同身份串派生，`run_smoke` 显式断言不相交；
* 分辨率 $1/n$：$n=80$ 时分辨率 $0.0125$，**无法**验证 $10^{-3}$；工具在 $n<10/P_{FA}$ 时返回 `resolution_warning`（smoke 中 6 个几何 × 4 个统计量 × 目标 $10^{-3}$ **全部**触发警告）；
* 二项置信区间：Wilson score + $k=0$ 时的精确单侧上界 $1-(\alpha/2)^{1/n}$。

**一个必须写明的标定细节**：`calibrate_threshold(vals, 1e-3)` 在 $n=80$ 时
$k_{\text{allowed}}=\lfloor0.001\times80\rfloor=0$，故返回的是**样本最大值**。
样本最大值估计的大致是 $1-1/81\approx0.988$ 分位（对应 $P_{FA}\approx0.0123$），**不是 $10^{-3}$ 分位**。
输出中该值必须被读作"80 条样本的最大值"，而不是"已标定的 $10^{-3}$ 门限"。§12.2 表中的"经验 $t_{\max}$"正是这个量。

$$
\begin{array}{c|c|c}
\text{观测} & \text{精确 95\% 单侧上界} & \text{能否声称 }P_{FA}<10^{-3}\\\hline
0/30 & 0.1157 & \textbf{不能}\\
0/80 & 0.04506 & \textbf{不能}\\
0/3000 & 0.001229 & \textbf{仍不能}\\
0/30000 & 0.000123 & \text{可以}
\end{array}
$$

**"30 条记录零虚警"不是 $10^{-3}$ 虚警率。** 工具存在的意义就是让这句话无法被写出来。

### 12.4 本阶段不做的事

不启动 100k 级正式 Pd–Pfa campaign；不根据 test 结果调整统计量；不使用 R1.3 的 66 条认证 smoke 记录当检测实验；不使用 TAES 的测试记录。$M=320/N=3200$ 的完整 samplewise benchmark 属 Stage 4B，须在 4A 代码审查之后。

---

## 13. 基线之间的两种排序（不可混淆）

### 13.1 逐点支配是定理

四个统计量：

$$
\begin{aligned}
T_{\mathrm{MF}}&=\max_k\frac{\lvert\mathbf x^H P_k^H\mathbf y\rvert^2}{E_x}
&&\text{( conventional LFM 脉压，假设回波无调制)}\\
T_{\mathrm{en}}&=\max_k\sum_{i=k}^{k+M-1}\lvert y_i\rvert^2
&&\text{(滑窗非相干能量)}\\
T_{\mathrm{orc}}&=\max_k\frac{\lvert(X\mathbf m_{\mathrm{true}})^H P_k^H\mathbf y\rvert^2}{E_x}
&&\text{(已知真序列，仍未知时延)}\\
T&=\max_{k,\mathbf m}\frac{\lvert\mathbf m^H\mathbf c_k\rvert^2}{E_x}
&&\text{(本文 GLRT)}
\end{aligned}
$$

**命题**：对每条记录，$T\ge T_{\mathrm{orc}}$ 且 $T\ge T_{\mathrm{MF}}$。

*证明*：GLRT 的可行集包含 $(k,\mathbf m_{\mathrm{true}})$，故 $T\ge T_{\mathrm{orc}}$。
取 $\mathbf m=\mathbf 1\in\mathcal Q^M$，则
$\mathbf 1^H\mathbf c_k=\sum_i\overline{x_i}\,y_{k+i}=\mathbf x^H P_k^H\mathbf y$，
故 $J_k(\mathbf 1)$ 恰为 MF 的分子，$T\ge T_{\mathrm{MF}}$。$\square$

能量检测器**不**被逐点支配：它不用任何相位结构，一个落在所有合法窗口之外的强回波可以让它更大。

> **本轮修正的一个错误**：早期测试断言 $T\le T_{\mathrm{orc}}$，方向写反了。
> 它之所以通过，只是因为高 SNR 下真序列获胜、两者取等。低 SNR 下 GLRT 在 $4^M$ 个序列上过拟合噪声，
> 会**严格超过** oracle（smoke 实测 $M=8,N=24,-6$ dB：$T=10.64$ vs $T_{\mathrm{orc}}=5.11$）。
> 已改为断言正确方向，并额外要求低 SNR 下**严格**超过，使测试能区分两种排序。

### 13.2 检测性能排序是另一回事

oracle 是**匹配 $P_{FA}$ 下 $P_D$ 的上参考**，不是统计量值的上界。
原因：GLRT 多搜了 $4^{M-1}$ 个序列，$H_0$ 尾部被抬高，同一门限下虚警更多；要匹配 $P_{FA}$ 就得抬高门限，从而损失 $P_D$。这个"搜索代价"正是 §13.1 中低 SNR 下 $T>T_{\mathrm{orc}}$ 的来源。

**oracle 的 $P_{FA}$ 不予报告**：$H_0$ 下没有真序列，"已知真序列的检测器"在 $H_0$ 下无定义，除非人为指定一个参考调制。报告对它的 ROC 会把这个人为选择偷偷带进结论。smoke 只在 $H_1$ 上报告 oracle，作为上参考。

### 13.3 噪声约定的独立解析交叉验证

由 §6.1，高 SNR 下真 $(k,\mathbf m)$ 处的统计量均值为

$$
\mathbb E\big[T_{\mathrm{orc}}\big]\approx 1+M\cdot10^{\mathrm{SNR}_{dB}/10}.
$$

这给出一个**不依赖任何实现内部量**的检验：若 $\sigma^2$ 约定错一倍，预测值会差一倍。
实测（smoke，$\mathrm{SNR}=8$ dB，$10^{0.8}=6.3096$）：

| $M$ | 解析预测 $1+M\cdot6.3096$ | 实测 mean $T_{\mathrm{orc}}$ |
|---|---|---|
| 8 | 51.48 | 49.15 / 52.68 |
| 16 | 101.95 | 102.18 / 104.62 |
| 32 | 202.91 | 205.83 / 200.02 |

（每格 12 条记录；单项标准差 $\approx\sqrt{1+\lambda}=\sqrt{1+2M\cdot6.31}$，$M=32$ 时约 20，12 条均值标准差约 5.8，故偏差在 $0.5\sigma$ 内。）
**噪声约定与 $E_x=M$ 恒等式由此得到独立验证。**

---

## 14. 数值认证链：$T$ 是怎么被算出来的

```
glrt_detect(y, x)                         # 无 segmentation 参数
  └─ receiver_segmentation(M)             # S = I_M, B = M，唯一合法选择
  └─ assert_certifiable(contract)         # R1.4：四项环境假设全部运行时门禁
  └─ certified_bnb_r1_4(...)              # R1.4：包装 + explained_abs_err 向上修正
       └─ certified_bnb_r1_3(...)         # R1.3：两段式搜索 + 逐项向外相关量界
            ├─ 精确有理数提升             # Fraction(binary64) 逐位精确；QPSK ⊂ Z[i]
            ├─ 可控相关量路径             # 源码内写定累加顺序，非 np.correlate
            ├─ 向外树形归约 ‖y‖²          # 每节点向外，O(log n) passes
            ├─ phase 1：全部无效窗口先精确求解
            ├─ phase 2：有效窗口降序 + 严格 < 终止
            └─ solve_inner                # R1.2 有理相位扫描，任意 B 精确
  └─ rho_interval(T_exact, y_lo, y_hi)    # §10
  └─ gauge_align(symbols)                 # §11
```

**为什么 $T$ 可以是精确有理数**：binary64 是二进有理数，`Fraction(float)` 逐位精确；QPSK 是高斯整数；故 $\mathbf c_k$、$E_x$、$J_k(\mathbf m)$ 全是精确有理数，`Fraction ==` 是数学并列的**证明**而非容差比较。

**内层最优为何对任意 $B$ 可精确**（R1.2 的结果，本阶段直接复用）：令 $t=\tan\varphi$，事件方程
$(a+bt)^2=(b-at)^2$ 分解为 $[(a-b)+t(a+b)]\cdot[(a+b)+t(b-a)]=0$，
两根之积为 $-1$ 故恰一根非负；区间内 $\psi=(A+\tilde Bt)/\sqrt{1+t^2}$，驻点 $t^*=\tilde B/A$（$A>0$ 才是极大），$g(t^*)^2=A^2+\tilde B^2$。**所有候选值的平方都是有理数**，故无需浮点求根即可精确比较。

**本阶段不复制求解器**。任务书禁止另写一套 Phase Sweep 或 B1；复制还会产生第二份可能漂移的认证。
`full_window_exact_glrt` 是**不剪枝**的参考（逐窗口调用同一个扫描），用于证明 B1 只改变成本、不改变统计量。

### 14.1 内层路由的成本决策（实测）

R1.3 的 `solve_inner` 在 $B\le$ `max_enum_B`（默认 8）时**优先**走 $4^B$ 穷举，因为穷举是结构独立的 oracle。
对每条记录都要求解的检测接收机，这是灾难性的。单窗口实测：

| $B$ | $4^B$ 穷举 | 有理扫描 | 倍数 | 精确 $J^*$ |
|---|---|---|---|---|
| 4 | 12.83 ms | 1.03 ms | 12.5× | 相同 |
| 6 | 302.42 ms | 1.77 ms | 171× | 相同 |
| 8 | **5298.52 ms** | **1.75 ms** | **3028×** | 相同 |
| 10 | 4.51 ms（已走扫描） | 5.52 ms | — | 相同 |
| 16 | 9.38 ms（已走扫描） | 7.19 ms | — | 相同 |
| 32 | 24.95 ms（已走扫描） | 26.96 ms | — | 相同 |

这解释了为什么最初 $M=8$ 的记录看起来比 $M=32$ **慢 100–1000 倍**。

处置：`glrt_detect` 暴露 `allow_exact_enumeration`，检测路径**默认 `False`**，并把选择记录在
`GLRTResult.inner_route_policy` 里，使该决策可从结果本身审计。

这**不是**绕过认证：

* 扫描本身对任意 $B$ 都是已证精确的认证路由；
* 关掉扫描（`allow_exact_sweep=False`）仍然返回 `UNRESOLVED` / `not_certified`（`test_category13c`）；
* 两条路由的统计量等价性由 `test_category13b` 在 $M=4,6$ 上验证，并与独立全枚举 oracle 对照。

---

## 15. 实现所依赖的定理、假设与经典算法（清单，不含文献结论）

> 按任务书 §8：本节只列出实现依赖什么，**不**做外部文献检索，**不**下创新性结论。R2 由 ChatGPT 独立完成。

### 15.1 统计与检测

1. Neyman–Pearson 框架下的**广义似然比检验（GLRT）**，用于含离散讨厌参数的复合假设。
2. **Profile likelihood**：连续讨厌参数用 ML 消去（复高斯线性模型）。
3. 复高斯密度 $(\pi\sigma^2)^{-N}\exp(-\lVert\cdot\rVert^2/\sigma^2)$ 与圆对称性。
4. **检验统计量的单调变换保持检验**（(7.4) 的依据）。
5. $\tfrac12\chi^2_2$ 与 $\tfrac12\chi'^2_2(\lambda)$ 作为**单个**匹配滤波输出的零/非中心分布。
6. **Bonferroni / union bound**（本文用来说明它在此处无效，而非用来定门限）。
7. **经验分位数门限标定**；calibration/test 分离。
8. **Wilson score 区间**；$k=0$ 时的**精确单侧二项上界** $1-\alpha^{1/n}$（Clopper–Pearson 型）。
9. 经典雷达**LFM 脉冲压缩 / 匹配滤波**。
10. 经典**非相干能量检测**。
11. **群作用下的不变性与可辨识性**：gauge 轨道导致绝对相位不可辨识。

### 15.2 代数与不等式

12. **Cauchy–Schwarz**（$0\le T\le\lVert\mathbf y\rVert^2$，及取等条件）。
13. **复数配方法**（(4.1) 恒等式）。
14. 选择矩阵恒等式 $P_k^HP_k=I_M$；对角矩阵 $X^HX=I_M$（A4）。
15. $\mathcal Q\subset\mathbb Z[\mathrm i]$（高斯整数单位），$\overline q=1/q$。
16. binary64 $\subset\mathbb Q$，故 `Fraction(float)` 逐位精确。

### 15.3 数值与认证

17. **IEEE-754 binary64**：round-to-nearest/ties-to-even、渐进下溢、`nextafter` 精确。
18. **IEEE-754 clause 5.4.1**：`sqrt` 是五种基本运算之一，**要求**正确舍入（与 `exp`/`sin` 不同）；x86-64 SSE2 `sqrtsd` 实现之。
19. **Higham 的 $\gamma_n=n\varepsilon/(1-n\varepsilon)$ 求和误差模型**，本文用精确有理数 + `float_up` 而非浮点表达式。
20. **有向舍入 / 区间算术**：`float_down`、`float_up`、向外树形归约。
21. **绝对下溢 floor**：$\lvert\mathrm{fl}(op)-op\rvert\le\varepsilon\lvert op\rvert+\mathrm{ETA}$，$\mathrm{ETA}=2^{-1074}$，使 subnormal 区间可证。
22. **$t=\tan\varphi$ 有理参数化相位扫描**（R1.2 自有结果，任意 $B$ 精确）。
23. **带认证上界的分支定界（B1）**，两段式：无效窗口先全部精确求解，有效窗口再降序剪枝。
24. **CPython `float(Fraction)` 的正确舍入**：这是**实现性质**而非 IEEE-754 条款，故必须运行时门禁并声明支持的解释器版本。

### 15.4 实验方法

25. **sha256 派生种子**（不用 `hash(str)`，后者每进程随机化）。
26. Monte Carlo $P_{FA}/P_D$ 估计与二项区间。
27. **gauge-aligned SER** 作为状态恢复指标。

---

## 16. 本阶段明确不声称的内容

* **不**声称 GLRT 最优。对含未知离散讨厌参数的复合假设，GLRT 一般不是 NP 最优；它只是一个有明确推导的参考接收机。
* **不**声称 $T$ 有闭式零分布。§12 说明它既非卡方也非独立最大值。
* **不**声称已验证 $10^{-3}$ 级虚警率。$n=80$ 的分辨率是 $0.0125$，$0/80$ 的精确上界是 $0.0450$。
* **不**声称绝对状态相位可辨识。§11 的四重 gauge 歧义是结构性的。
* **不**声称对多普勒、分数时延、多径、非白噪声稳健。A2/A3/A9 明确排除。
* **不**声称 $M=320/N=3200$ 的生产几何性能。那是 Stage 4B。
* **不**做任何文献创新性判断。R2 由 ChatGPT 独立完成。
* **不**把 R1.3 的 66 条认证 smoke 记录当作检测实验，**不**使用 TAES 的数据、图表或 checkpoint。

---

## 17. 遗留问题（交给 Review）

1. **未知方差 GLRT 的 $H_0$ 分布**：$\rho$ 在 $H_0$ 下的分布依赖 $L$、$M$ 与窗口重叠结构，本文只给经验标定。是否存在可用的解析近似（如极值理论修正）需要 R2 判断，本阶段不做外推。
2. **gauge 之外的并列**：当 $\mathbf c_k$ 含零块时，最优序列数会超过 4（零块可任取）。R1.3 的 `n_optimal_sequences` 与 `n_tied_at_selected_parameter` 已区分两种语义，但检测判决只用 $T$，不受影响；状态恢复的并列计数语义需在 4B 明确。
3. **$N=M$ 的极端几何**：$L=1$ 时 $\rho$ 的分布与 $L\gg1$ 时差别很大，门限必须逐几何标定。smoke 未覆盖 $N=M$（仅测试覆盖）。
4. **内层路由默认值**：`allow_exact_enumeration=False` 是基于实测成本的决策，等价性已测但仅在 $M\le6$。是否需要在 4B 的生产几何上再做一次等价性抽检，请 Review 决定。
5. **分数时延与多普勒**：A3/A9 是显式延期项。若后续放开，(3.1) 的能量恒等式与 §4 的配方仍成立，但 $\mathcal K$ 变成连续集，$T$ 的精确有理数性质不再直接可用。