# 优化任务复述：RIS-AmBC 盲同步与 2-bit 盲解调（供 review）

## 1. 背景

- 场景：RIS 赋能的 AmBC（环境反向散射），接收端在**不知道时延/相位**的情况下做**盲同步 + 盲解调**。
- 难点：极低 SNR（0 dB 及以下，当前关注 -4 ~ +6 dB），LFM 参考信号有“剃刀边缘”相干性——窗偏 1~2 个采样点，解调直接崩。
- 项目演进：v1 PC-DRLU（FISTA 展开 + DQN 硬截断 + EVAU，已归档）→ v2 `v2_expp_unfolding/`（Matlab 的模块化 + 8 层展开骨架）→ v3 `solve_window_v3_*`（当前主线：纯数学、无网络）。

## 2. 信号模型

以 `signal_model_v2.py:generate_synthetic_case` 为准，参数 `tp=8us, B=10MHz, fs=4B=40MHz, M≈320, N≈3200`。

参考 LFM 信号，调频率为带宽与脉宽之比：

$$
\mu = \frac{B}{t_p}, \quad x[i] = \exp\left(j\pi\mu t_i^2\right), \quad i = 0,\dots,M-1
$$

2-bit 调制：把长度为 $$M$$ 的脉冲按 $$n_{\text{meta}}$$ 分段，每段相位独立均匀取自四相集合：

$$
\phi \in \left\{0, \frac{\pi}{2}, \pi, \frac{3\pi}{2}\right\}, \quad m[i] = \exp\left(j\phi_{[i]}\right) \in \{1, j, -1, -j\}
$$

接收信号（当前径向速度 $$v_r = 0$$，故多普勒 $$f_d = 0$$）：

$$
y_{\text{clean}}[n_{\text{delay}} + i] = x[i]\, m[i]\, \exp\left(j2\pi f_d t_i\right), \quad i = 0,\dots,M-1
$$

$$
y_{\text{clean}}[n] = 0 \quad \text{其它位置}, \qquad y = g \cdot y_{\text{clean}} + w
$$

其中噪声为复高斯噪声，增益由 SNR 决定：

$$
w[n] \sim \mathcal{CN}(0, 1), \qquad g = 10^{\mathrm{SNR}/20}
$$

真值：$$m_{\text{true}} \in \{1,j,-1,-j\}^M$$，$$n_{\text{delay}}^{\text{1-based}} = n_{\text{delay}} + 1$$。

## 3. 问题建模（联合优化）

未知量：整数窗位置、2-bit 序列、复标量信道：

$$
k \in \{0, 1, \dots, N-M\}, \quad m \in \{1,j,-1,-j\}^M, \quad k_s \in \mathbb{C}
$$

记窗信号为：

$$
y_{\text{win}}(k) = y[k:k+M] \in \mathbb{C}^M
$$

给定窗 $$k$$ 的解调子问题（$$m$$ 松弛到菱形凸包 $$\mathcal{D}$$ 再硬判决）：

$$
\min_{m \in \mathcal{D},\, k_s \in \mathbb{C}} \quad \left\|y_{\text{win}}(k) - k_s \cdot (x \odot m)\right\|_2^2 + \alpha_{\text{TV}} \cdot m^H D^T D m
$$

其中 $$D$$ 为一阶差分矩阵，$$\odot$$ 为逐元素乘。

联合问题：在候选窗集合 $$\mathcal{K}$$ 上比较打分选最优对：

$$
(k^*, m^*) = \arg\max_{k \in \mathcal{K}} \quad S\left(y_{\text{win}}(k), x, \hat{m}(k)\right)
$$

评价指标：

$$
\mathrm{MAE} = \mathbb{E}\left|k_{\text{est}} - k_{\text{true}}\right|, \quad \mathrm{Hit} = P\left(k_{\text{est}} = k_{\text{true}}\right)
$$

$$
\mathrm{Acc} = \max_{\varphi \in \{1,j,-1,-j\}} \frac{1}{M}\sum_{i=1}^{M} \mathbf{1}\left\{\varphi \cdot \hat{m}[i] = m_{\text{true}}[i]\right\} \times 100\%
$$

$$\mathrm{Acc@k_{ok}}$$ 为窗正确条件下 $$\mathrm{Acc}$$ 的条件均值，用于诊断解调器上限。

## 4. 求解方法（v3 当前主线）

链路为：

$$
\mathrm{STCI} \longrightarrow \mathrm{EXPP\text{-}1D} \longrightarrow \text{候选窗遍历} \longrightarrow \mathrm{LS\text{-}EXPP\text{-}I}
$$

1. 滑窗矩阵：$$y$$ 展成 $$Y \in \mathbb{C}^{M \times L}$$，$$L = N - M + 1$$，stride tricks 零拷贝。

2. STCI 粗定位：去调频后滑窗能量取极大：

$$
Z = Y \odot \bar{x}, \quad J[k] = \sum \left|Z_{\text{mov}}[k]\right|^2, \quad k_{\text{init}} = \arg\max_k J[k]
$$

3. EXPP-1D：在门限 $$|k - k_{\text{cur}}| \le g$$（$$g = 0.5M$$）内，以相关向量 $$v = Y^H(x \odot m)$$ 求窗分布：

$$
w^* = \arg\max_{w \in \Delta,\, \mathrm{supp}(w) \subseteq [k_{\text{cur}} \pm g]} |v^T w|^2, \quad k_{\text{raw}} = \arg\max_k w^*[k]
$$

其中 $$\Delta = \{w \ge 0, \sum w = 1\}$$ 为单纯形，用 FISTA + 单纯形投影求解，$$n_{\text{iter}} = 30 \sim 60$$，$$\lambda$$ 增长已收紧为 $$1.2\times$$、上限 $$2\|v\|^2$$。

4. 候选窗遍历：在 $$[k_{\text{raw}} \pm 8]$$ 共 17 窗上，先快打分预筛 top-5：

$$
S_{\text{fast}}(k) = \left|\left\langle y_{\text{win}}(k),\, x \odot m \right\rangle\right|^2 + w_{\text{coh}} \cdot \mathrm{coh}(k)
$$

$$
\mathrm{coh}(k) = \frac{\left|\sum_i z_i\right|^2}{\sum_i |z_i|^2}, \quad z = y_{\text{win}}(k) \odot \bar{x}, \quad w_{\text{coh}} = 0.2
$$

再对 top-5 跑 LS-EXPP-I 精打分选最优。

5. LS-EXPP-I：$$O(M)$$/轮，无矩阵无特征值，交替更新：

$$
k_s = \frac{\langle m, \bar{x} \odot y_{\text{win}} \rangle}{\langle m, |x|^2 \odot m \rangle}, \quad m \leftarrow \Pi_{\mathcal{D}}\left(m - \beta \nabla_m f(m, k_s)\right)
$$

TV 项 $$(D^T D)m$$ 用三对角 $$O(M)$$ 直乘，菱形凸包投影经 $$\pi/4$$ 旋转加 clip 实现，$$\mathrm{outer} \times \mathrm{inner}$$ 默认 $$1 \times 20$$，高精度档 $$3 \times 40$$。

6. AM 外循环 $$2 \sim 3$$ 轮“EXPP-1D → sweep”；已证伪残差打分：

$$
S_{\text{res}}(k) = -\left\|y_{\text{win}}(k) - k_s \cdot (x \odot m)\right\|^2 + 0.2 \cdot \mathrm{coh}(k)
$$

实测比相干打分差（0 dB 掉 1.2 pt），已回滚。

## 5. 当前结果与瓶颈

v3 基线 → 调优后（100 样本/SNR）：0 dB $$76.3\% \to 82.4\%$$，2 dB $$86.8\% \to 93.5\%$$，4 dB $$92.0\% \to 97.8\%$$；-4 dB $$53.7\% \to 50.6\%$$（变差，低 SNR 待治）。

瓶颈：窗。窗对时 $$96\% \sim 99\%$$（解调器已到顶），窗错则全崩；v2 展开网络约等于没学到，故 v1/v2 归档。

## 6. 待你确认的理解

- 目标函数与指标如上是否对？$$module\_type$$、$$f_{mod}$$ 是否还要动？
- 是否接受“中高 SNR 已可用，主攻 -4 dB”路线？下一步我按 $$w_{\text{coh}}$$ 扫描 → 低 SNR 放宽 gate → $$\Delta k \in [-8,+8]$$ 的 17 分类窗修正头推进。
