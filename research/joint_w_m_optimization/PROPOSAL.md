# Joint W–m Optimization：数学研究方案

状态：数学方案阶段；尚未开始新算法的大规模实现或实验  
独立性：独立于 TAES 稿件、PR #1 和默认 V3 接收机  
研究分支：research/joint-w-m-optimization  
分支基点：0612f65cf9d427eb2423a5380885fd014702b46e

---

## 0. 执行摘要与建议

本项目的核心问题不是“能否把窗口变量写成矩阵 W”，而是：

> 在未知整数时延、未知复传播增益和未知 QPSK RIS 调制序列同时存在时，能否利用完整接收记录建立统计正确的联合估计模型，并获得比现有 Direct Search、1D-EXPP 和 Top-K Candidate Search 更好的低 SNR 性能或计算效率？

初步结论如下。

1. 不应直接采用 \(\|\mathbf W^H\mathbf y-g\mathbf X\mathbf m\|^2\) 作为一般软窗口矩阵的统计目标。对软 W，噪声协方差为 \(\sigma^2\mathbf W^H\mathbf W\)，且一般不再是白噪声；更重要的是，软 W 代表多个移位脉冲的混合，不是实际的单一物理窗口。
2. 对真实连续窗口，\(W=\sum_k u_kP_k,\ u\in\Delta_L\) 已是精确凸包参数化。继续增加 W 的自由度没有物理意义。主变量应是低维 u，而不是显式优化 \(N\times M\) 矩阵。
3. 物理模型采用一般的分段常数 QPSK 调制：段数 B 和各段采样点数 q_b 均不固定，满足 \(\sum_b q_b=M\)。用一般分段矩阵 S 表示 \(m=Sb,\ b\in\mathcal Q^B\)。B 和分段边界由物理调制时序及采样配置决定；主算法不硬编码 16 或 20。
4. 在独立均匀 QPSK 块、未知复标量增益且无额外序列先验时，可以消去复增益，并将固定窗口的离散调制全局最优解化为一个一维相位搜索。该相位搜索可通过有限个分段边界精确求解。因此，最强候选并不一定是 W–m 交替优化，而可能是完整窗口扫描 + 精确非相干 QPSK 解调。
5. EXPP-I 与 EXPP-II 可以在结构化凸包上构造联合精确惩罚，但这只保证惩罚问题的全局最优解与原离散问题一致；它不保证有限步 PG/MM 找到该全局解。该联合惩罚应作为算法候选和理论分析，而不是预设为最终主算法。
6. alpha 是相位差分正则化权重，不是 QPSK 的物理参数。只有在相邻调制段确实存在相关/平滑先验时才应令其为正；独立均匀 QPSK 的主 ML 模型应取 alpha=0。现有 alpha=6 仅作为旧算法对照。

建议的研究顺序：

- 首先推导并验证精确 profile-likelihood / phase-sweep 解调器；
- 然后研究结构化 W–m 联合 EXPP-MM 是否能改善低 SNR、初始化敏感性或计算预算；
- 最后研究多假设窗口搜索是否能在较低候选预算下逼近全窗口 ML。
- 若 W–m-MM 不优于上述精确基准，则不强行保留 W 优化作为论文贡献。

---

## 1. 仓库与既有研究审计

### 1.1 分支与代码边界

远程分支 research/expp-i-ii-window-search 的 HEAD 已核实为：

0612f65cf9d427eb2423a5380885fd014702b46e

新分支 research/joint-w-m-optimization 从该 commit 创建。新研究只在 research/joint_w_m_optimization/ 下增加理论材料和后续独立实验，不修改：

- manuscript/ 下的 TAES 英文或中文稿件；
- 默认 V3 solver 和默认配置；
- PR #1；
- 已有 results/、checkpoint 和冻结实验。

### 1.2 已有 W 研究已经排除的方向

仓库中的 research/w_expp_v2/THEORY.md 和 results/w_expp_v2/REPORT.md 已经建立：

\[
\mathbf W(\mathbf u)=\sum_{k=0}^{L-1}u_k\mathbf P_k,\qquad
\mathbf u\in\Delta_L
\]

是合法连续窗口凸包的精确参数化，其中 \(L=N-M+1\)。

定义

\[
G_{k\ell}=(M-|k-\ell|)_+,
\]

则 EXPP-II PPM 惩罚在该结构化凸包上的拉回为

\[
h_W(\mathbf u)
=M+\mathbf u^\top\mathbf G\mathbf u
-2M\|\mathbf u\|_2^2.
\]

仓库已经证明该惩罚的零点恰好是合法窗口顶点，并给出了针对连续窗口集合的独立误差界。它不是原始 PPM 误差界的简单套用。

已有实验还发现：

- PPM-only 会产生碰撞、非连续和乱序支撑；
- TV/order 能改善硬支撑形态，但不能证明软矩阵就是物理窗口；
- 结构化 W-EXPP-II 没有优于一维参数化；
- 固定调制时，窗口相关目标有直接全局最优解；
- W 变量没有增加合法窗口的表达能力。

因此，新研究不再重复 PPM-only、PPM+TV+ORDER 或仅比较 W 与 1D 参数化的实验。除非新模型改变了统计目标或调制变量的处理方式，否则这些实验没有新的研究价值。

### 1.3 通用分段模型与当前仿真器的关系

研究模型不固定段数或每段采样点数。令脉冲采样索引由一组已知边界划分：

\[
0=n_0<n_1<\cdots<n_B=M,
\qquad q_b=n_b-n_{b-1}\ge 2.
\]

定义一般分段重复矩阵 \(S\in\{0,1\}^{M\times B}\)，当采样索引 i 属于第 b 段时令 \(S_{i,b}=1\)，其余元素为 0。于是

\[
\mathbf m=\mathbf S\mathbf b,
\qquad \mathbf b\in\mathcal Q^B,
\qquad \sum_{b=1}^Bq_b=M.
\]

这里 B 和 \(q_b\) 都是一般变量。第一阶段算法假设当前实验的分段边界已知，但不对 B 或 \(q_b\) 设固定值；不同配置可使用不同 B、不同采样频率和不同段长。**不在第一阶段把 B 和全部边界同时作为未知量优化**，否则会额外引入分段识别问题。

如果每段的物理持续时间为 \(T_s\)，采样频率为 \(F_s\)，则各段采样点数由边界采样化决定，近似为 \(q_b\simeq T_sF_s\)；脉冲时长 \(T_p\) 决定总段数约为 \(B\simeq T_p/T_s\)。当 \(F_s\) 改变时，每段采样点数可以改变，而物理段数不必改变。若最后一段不足一个完整段长，应保留为较短末段，而不是丢弃采样点。

当前仿真器的默认配置只是上述一般模型的一个特例：

- \(T_p=8\,\mu s\)
- \(f_{\mathrm{modulation}}=1\,MHz\)
- \(B_{\mathrm{bandwidth}}=10\,MHz\)
- \(f_s=4B_{\mathrm{bandwidth}}=40\,MHz\)
- \(M=320\)
- \(N=3200\)
- module_type=1

现有 simulation.py 使用代码约定 \(n_{\rm split}=\lfloor2T_pf_{\rm modulation}\rfloor\)，再用 \(n_{\rm meta}=\lfloor M/n_{\rm split}\rfloor\) 作为每段采样点数。默认参数下恰好得到 16 段、每段 20 点。但当 M 不能被 n_split 整除时，实际段数为 \(\lceil M/n_{\rm meta}\rceil\)，最后一段可能更短。因此 16 不是固定物理常数，20 也不是固定采样点数；当前实现只是通过 f_modulation 间接决定名义段数。后续仿真配置应考虑显式暴露 segment_duration_s 或分段边界，避免依赖隐式取整约定。

还需注意：当前生成器中的增益为
---

## 2. 物理模型与统计正确的似然

### 2.1 完整接收记录模型

设 \(N\) 为完整接收记录长度，\(M\) 为脉冲长度，\(L=N-M+1\) 为合法整数起始位置数。

\[
\mathbf y
=g\mathbf P_k\mathbf X\mathbf S\mathbf b+\mathbf w,
\]

其中：

- \(\mathbf y\in\mathbb C^N\)；
- \(k\in\{0,\ldots,L-1\}\)；
- \(\mathbf P_k\in\{0,1\}^{N\times M}\) 是第 k 个合法连续窗口的插入矩阵；
- \(\mathbf X=\operatorname{diag}(\mathbf x)\)，\(\mathbf x\) 是已知 LFM 参考；
- \(\mathbf S\in\{0,1\}^{M\times B}\) 是已知区块重复矩阵；若不采用块结构，则令 \(B=M,\mathbf S=\mathbf I\)；
- \(\mathbf b\in\mathcal Q^B\)，\(\mathcal Q=\{1,j,-1,-j\}\)；
- \(g\in\mathbb C\) 是未知复增益；
- \(\mathbf w\sim\mathcal{CN}(0,\sigma^2\mathbf I_N)\)。

记

\[
\mathbf A_k=\mathbf P_k\mathbf X\mathbf S.
\]

则

\[
\mathbf y=g\mathbf A_k\mathbf b+\mathbf w.
\]

这是原始物理模型的直接参数化，不改变接收端噪声统计。

### 2.2 为什么不能直接把软窗口提取模型当作白噪声模型

对一般实矩阵 \(\mathbf W\)，有

\[
\mathbf W^H\mathbf w
\sim\mathcal{CN}
\left(0,\sigma^2\mathbf W^H\mathbf W\right).
\]

因此，若直接使用

\[
\|\mathbf W^H\mathbf y-g\mathbf X\mathbf m\|_2^2,
\]

就隐含假设了 \(\mathbf W^H\mathbf W=\mathbf I\)。该假设对一般软 W 不成立。

若坚持在提取后的观测域建模，在 \(\mathbf W^H\mathbf W\succ0\) 时，正确的高斯负对数似然至少需要包含

\[
\mathbf r^H(\sigma^2\mathbf W^H\mathbf W)^{-1}\mathbf r
+\log\det(\sigma^2\mathbf W^H\mathbf W),
\]

其中 \(\mathbf r=\mathbf W^H\mathbf y-g\mathbf X\mathbf m\)。若协方差奇异，还必须处理退化高斯分布，不能直接使用普通逆矩阵。

此外，均值模型本身也需要修正。由原始物理模型直接左乘 \(\mathbf W^H\)，应得到\n\n\\[\n\\mathbf W^H\\mathbf y=g\\mathbf W^H\\mathbf P_k\\mathbf X\\mathbf S\\mathbf b+\\mathbf W^H\\mathbf w,\n\\]\n\n而不是一般地得到 \(g\\mathbf X\\mathbf S\\mathbf b+\\mathbf W^H\\mathbf w\)。只有在硬窗口正确匹配，即 \(\\mathbf W=\\mathbf P_k\) 时，才有 \(\\mathbf W^H\\mathbf P_k=\\mathbf I\)。因此，初始广义提取模型同时存在均值映射和噪声协方差两方面的问题。\n\n此外，\(\mathbf W^H\mathbf y\) 的软混合不等价于实际接收机截取一个连续窗口。更稳妥的做法是保留完整记录 \(\mathbf y\)，把软 W 仅作为原始前向模型的连续松弛。

### 2.3 完整记录似然

忽略与未知参数无关的常数：

\[
\mathcal L(k,\mathbf b,g)
=\frac{1}{\sigma^2}
\|\mathbf y-g\mathbf A_k\mathbf b\|_2^2.
\]

这里必须使用完整记录。因为

\[
\begin{aligned}
\|\mathbf y-g\mathbf P_k\mathbf X\mathbf S\mathbf b\|^2
={}&
\|\mathbf P_k^H\mathbf y-g\mathbf X\mathbf S\mathbf b\|^2\\
&+\|(\mathbf I-\mathbf P_k\mathbf P_k^H)\mathbf y\|^2.
\end{aligned}
\]

第二项是窗口外的噪声能量，对 k 的观测实现一般不同。若在比较不同 k 时只使用提取窗口内残差，就会漏掉这一项，不能等同于完整记录 ML。

---

## 3. 复增益消元、全局相位和可辨识性

### 3.1 复增益闭式消元

令

\[
\mathbf q_k(\mathbf b)=\mathbf A_k\mathbf b,
\qquad
c_k(\mathbf b)=\mathbf q_k(\mathbf b)^H\mathbf y.
\]

对固定 k、b，复增益的全局最优解为

\[
g^\star(k,\mathbf b)
=
\frac{\mathbf q_k(\mathbf b)^H\mathbf y}
{\|\mathbf q_k(\mathbf b)\|_2^2}.
\]

代回得到 profile likelihood：

\[
\boxed{
\ell(k,\mathbf b)
=
\|\mathbf y\|_2^2
-
\frac{
|\mathbf b^H\mathbf A_k^H\mathbf y|^2
}{
\mathbf b^H\mathbf A_k^H\mathbf A_k\mathbf b
}
}
\]

这里的分母不能在连续松弛中随意删除。

对物理离散集合 \(\mathbf b\in\mathcal Q^B\)，当前区块重复矩阵的列支撑互不重叠，因此

\[
\mathbf Q=\mathbf S^H\mathbf X^H\mathbf X\mathbf S
\]

为对角矩阵。由于每个 \(|b_i|=1\)，

\[
\mathbf b^H\mathbf Q\mathbf b
=\operatorname{tr}(\mathbf Q)
=\|\mathbf x\|_2^2
\triangleq E_x,
\]

与离散调制序列无关。于是离散 ML 问题化为

\[
\boxed{
(k^\star,\mathbf b^\star)
=
\arg\max_{k,\mathbf b\in\mathcal Q^B}
\frac{|\mathbf b^H\mathbf c_k|^2}{E_x},
\quad
\mathbf c_k=\mathbf A_k^H\mathbf y.
}
\]

### 3.2 全局 QPSK 相位歧义

原始模型存在四重等价变换：

\[
\mathbf b\mapsto q\mathbf b,\qquad
g\mapsto g/q,\qquad q\in\mathcal Q.
\]

因此，\((g,\mathbf b)\) 只能在模全局 QPSK 旋转意义下唯一确定。

可固定规范：

\[
b_1=1.
\]

对任何离散 QPSK 序列，都可以乘以 \(b_1^*\) 使第一项为 1，再把相反旋转吸收到 g 中。因此，该约束不会损失任何物理等价类。

### 3.3 连续松弛中的尺度歧义

若把 QPSK 放松到其凸包，则允许 \(\mathbf b\mapsto\epsilon\mathbf b\)，并令 \(g\mapsto g/\epsilon\)，数据拟合项不变。这是连续松弛中的尺度退化，不是原始离散物理模型的歧义。

固定 \(b_1=1\) 同时：

- 选定全局 QPSK 相位代表；
- 阻止整个调制向量一起缩小；
- 避免 \(\mathbf b=0\)；
- 为 profile likelihood 的分母提供非零性。

不建议用 \(\|\mathbf b\|^2=B\) 作为连续松弛约束，因为它会把每个坐标直接推回单位圆，实质上消除了所需的凸松弛。

### 3.4 可辨识性

在 \(g\ne0\)、\(\mathbf x\) 每个元素非零、完整接收记录可用且窗口不采用循环移位的条件下：

1. 固定窗口下调制可辨识：\(\mathbf A_k\) 对当前 \(\mathbf S\) 满列秩。若 \(g\mathbf A_k\mathbf b=g'\mathbf A_k\mathbf b'\)，则 \(\mathbf b'=c\mathbf b\)。由于两者均为 QPSK，\(c\in\mathcal Q\)。固定 \(b_1=1\) 后，调制序列唯一。
2. 窗口可辨识：不同 k 的非零脉冲具有不同的连续支撑区间。若完整记录中首尾脉冲采样非零，两个不同起始位置的移位向量不能仅通过复标量变成同一个向量。因此无噪声下 k 可辨识。
3. 联合可辨识：上述两点结合，\((k,\mathbf b,g)\) 在全局 QPSK 相位规范固定后可辨识。

这些结论不覆盖多径、脉冲重叠、未知 Doppler、载频偏差、未知采样率或硬件相位误差。加入这些因素后必须重新检查可辨识性。

---

## 4. W 的可行集：PPM/SAM 与真实连续窗口

### 4.1 四种集合的区别

| 集合 | 约束 | 能否表达当前物理窗口 |
|---|---|---|
| PPM | \(W\in\{0,1\}^{N\times M}, W^T1=1, W1\le1\) | 不保证连续或按时间排序 |
| SAM | \(W\in\{0,1\}^{N\times M}, W^T1=\kappa, W1\le1\) | \(\kappa>1\) 表示每列多选，不是当前单样本映射 |
| 列 simplex 松弛 | \(W\ge0,W^T1=1\) | 允许碰撞，结构不足 |
| 连续窗口凸包 | \(W=\sum_ku_kP_k,\ u\in\Delta_L\) | 精确表示所有合法窗口的凸包 |

真实单窗口的离散集合是

\[
\mathcal P_{\mathrm{contig}}
=\{\mathbf P_0,\ldots,\mathbf P_{L-1}\}.
\]

它的凸包是

\[
\operatorname{conv}(\mathcal P_{\mathrm{contig}})
=
\left\{
\sum_ku_k\mathbf P_k:
u_k\ge0,\ \sum_ku_k=1
\right\}.
\]

这已经是最合适的结构化集合。没有必要再加 TV 或 order 约束去近似一个本来就能精确表达的凸包。

### 4.2 EXPP-II 惩罚在结构化凸包上的形式

原始 PPM 惩罚为

\[
h(W)=M+\|W\mathbf1\|_2^2-2\|W\|_F^2.
\]

在 \(W(u)=\sum_ku_kP_k\) 上：

\[
h_W(u)=M+u^TGu-2M\|u\|_2^2,
\]

其中 \(G_{k\ell}=(M-|k-\ell|)_+\)。

还可写为

\[
h_W(u)
=
2\sum_{k<\ell}
\left[M+(M-|k-\ell|)_+\right]u_ku_\ell.
\]

它为非负函数，且仅在单纯形顶点为零。令

\[
c_{\min}=2M-\min(M,L-1),
\]

则已有结构化理论给出

\[
\operatorname{dist}(u,\mathcal E_L)
\le
\frac{\sqrt2}{c_{\min}}h_W(u),
\]

\[
\operatorname{dist}_F(W(u),\mathcal P_{\mathrm{cont}})
\le
\frac{\sqrt{2M}}{c_{\min}}h_W(u).
\]

这是针对连续窗口目标集合的误差界；不能把原始 PPM 的 \(11\sqrt M\) 界不加证明地移植到连续窗口集合。

### 4.3 更简单的 simplex 顶点惩罚

也可以直接使用

\[
h_u(u)=1-\|u\|_2^2.
\]

其零点同样为单纯形顶点，并有

\[
\operatorname{dist}(u,\mathcal E_L)
\le\sqrt2(1-\|u\|_2^2).
\]

它比结构化 PPM 惩罚更简单，但不包含窗口重叠结构。两者都应保留为对照，不能预设 \(h_W\) 一定更好。

---

## 5. 推荐的联合 W–m 连续松弛

### 5.1 物理一致的完整记录软窗口模型

令

\[
W(u)=\sum_{k=0}^{L-1}u_kP_k,
\qquad
A(u)=W(u)XS=\sum_ku_kA_k.
\]

定义

\[
q(u,b)=A(u)b.
\]

推荐的连续松弛不是对 \(W^Hy\) 做白噪声 LS，而是

\[
\mathbf y=gA(u)b+\mathbf w.
\]

在 \(u=e_k,\ b\in\mathcal Q^B\) 时，它严格回到原始物理模型；在 u 为内点时，它是多个移位脉冲的数学混合，只作为优化松弛，不解释为实际接收机波形。

### 5.2 消去复增益后的联合目标

固定 \(u,b\)：

\[
g^\star(u,b)
=
\frac{q(u,b)^Hy}{\|q(u,b)\|^2}.
\]

profile data term 为

\[
f_{\mathrm{prof}}(u,b)
=
\frac{1}{\sigma^2}
\left(
\|y\|^2-
\frac{|q(u,b)^Hy|^2}{\|q(u,b)\|^2}
\right).
\]

QPSK 凸包为

\[
\mathcal D_Q
=
\{a+jb:\ |a|+|b|\le1\}.
\]

固定 \(b_1=1\)，令其余坐标属于 \(\mathcal D_Q\)。定义

\[
h_m(b)=(B-1)-\|b_{2:B}\|_2^2.
\]

这里 \(D_b\) 是对 B 个调制段符号做一阶差分的矩阵。若原始采样序列为 \(m=Sb\)，而 \(D_M\) 是未按采样间隔归一化的一阶差分矩阵，则对连续分段常数结构有

\[
\|D_Mm\|_2^2=\|D_bb\|_2^2
=\sum_{r=1}^{B-1}|b_{r+1}-b_r|^2.
\]

因此原始 alpha 正则项可以等价写成段间差分项；段长不相等也不改变这个恒等式，因为每个边界只贡献一次相邻差分。若采用近似连续时间导数、对差分除以采样间隔，则必须重新推导其随采样率的尺度，不能沿用同一个 alpha 数值。

若需要 Markov 相位先验，可加入

\[
R(b)=\frac12\|D_b b\|_2^2.
\]

联合目标建议为

\[
\boxed{
F(u,b)
=
f_{\mathrm{prof}}(u,b)
+\alpha R(b)
+\lambda_W h_W(u)
+\lambda_m h_m(b)
}
\]

约束：

\[
u\in\Delta_L,\qquad
b_1=1,\quad b_{2:B}\in\mathcal D_Q.
\]

若没有序列先验，主模型取 \(\alpha=0\)。现有代码的 alpha_tv=6 对应目标中的 \(\alpha=6\)，但它只是数值正则化超参数，不是信号发生器中的物理量。对离散 QPSK 段符号，

\[
\exp\left(-\frac{\alpha}{2}|b_{r+1}-b_r|^2\right)
\]

可解释为相邻段转移概率的未归一化权重：相同相位权重为 1，相差 90 度的权重为 \(e^{-\alpha}\)，相差 180 度的权重为 \(e^{-2\alpha}\)。因此正 alpha 会偏好相邻段相同；若生成器按段独立均匀抽取 QPSK，则这一先验失配，必须以 alpha=0 为 ML 主结果。alpha=6 仅作为旧算法对照和先验失配消融。

### 5.3 联合精确惩罚命题

QPSK 凸包满足 EXPP-I 的误差界：

\[
\operatorname{dist}(b,\mathcal Q^B)
\le\sqrt2(B-\|b\|_2^2).
\]

固定 \(b_1=1\) 后，对自由坐标有相同形式：

\[
\operatorname{dist}(b,\mathcal Q^B\mid b_1=1)
\le\sqrt2 h_m(b).
\]

结构化窗口已有：

\[
\operatorname{dist}(u,\mathcal E_L)
\le\frac{\sqrt2}{c_{\min}}h_W(u).
\]

假设：

1. \(\mathbf x_1\ne0\) 且 \(b_1=1\)；
2. \(u\in\Delta_L\)，其余 b 坐标位于紧集 \(\mathcal D_Q\)；
3. \(q(u,b)\ne0\) 对所有可行 \((u,b)\) 成立；
4. 因而 \(f_{\mathrm{prof}}+\alpha R\) 在该紧集上是 \(K_u,K_b\)-Lipschitz 的。

第 3 条可由有限序列卷积的非零性得到：\(q(u,b)\) 是非零延迟权重序列 u 与非零脉冲 \(x\odot Sb\) 的线性卷积。由于 \(b_1=1\)、\(x_1\ne0\)，脉冲非零；两个非零有限序列的卷积不可能恒为零。紧性和连续性进一步给出分母的正下界。

于是，一个充分条件是

\[
\boxed{
\lambda_W>K_u\frac{\sqrt2}{c_{\min}},
\qquad
\lambda_m>K_b\sqrt2.
}
\]

在这些条件下，联合惩罚问题的全局最优解位于

\[
u\in\mathcal E_L,\qquad b\in\mathcal Q^B,
\]

且与原离散联合问题的全局最优解集合相同。

注意：

- 这是全局最优解集合等价性；
- 它不保证 PG/MM 从任意初始化收敛到全局最优解；
- \(K_u,K_b\) 和 \(\min\|q(u,b)\|\) 可能导致保守且很大的充分惩罚权重；
- 有限权重的实验表现不能反过来当作 exactness theorem 的证明。

这提供了 EXPP-I（QPSK）和 EXPP-II（结构化窗口）的严格联合框架，但单纯把两个惩罚相加并不是足够的算法创新。

---

## 6. 一个更强的结构：固定窗口下的精确 QPSK 序列优化

这是本研究最值得优先验证的方向。

### 6.1 关键问题

在离散物理模型下：

\[
\max_{b\in\mathcal Q^B}|b^Hc_k|.
\]

直接穷举需要 \(4^B\) 种组合。但由于未知复增益只有一个公共相位，所有符号之间的耦合可以通过一个公共相位变量处理。

利用

\[
|z|=\max_{\phi\in[0,2\pi)}
\operatorname{Re}(e^{-j\phi}z),
\]

可得

\[
\begin{aligned}
\max_{b\in\mathcal Q^B}|b^Hc|
&=\max_{\phi}\max_{b\in\mathcal Q^B}
\sum_i\operatorname{Re}
(e^{-j\phi}\overline b_i c_i)\\
&=\boxed{
\max_{\phi}
\sum_i
\max\left(
|\operatorname{Re}(e^{-j\phi}c_i)|,\,
|\operatorname{Im}(e^{-j\phi}c_i)|
\right).
}
\end{aligned}
\]

因此，原本的 \(4^B\) 离散搜索被化为一个一维相位最大化问题。

### 6.2 精确有限事件搜索

定义

\[
\psi_c(\phi)
=
\sum_i
\max\left(
|\operatorname{Re}(e^{-j\phi}c_i)|,\,
|\operatorname{Im}(e^{-j\phi}c_i)|
\right).
\]

由于 QPSK 的四重旋转对称性，只需搜索一个长度为 \(\pi/2\) 的区间。

每个符号项的分支切换发生在

\[
|\operatorname{Re}(e^{-j\phi}c_i)|
=
|\operatorname{Im}(e^{-j\phi}c_i)|.
\]

这些切换点构成有限个分段边界。在任意相邻边界之间，每个符号项都固定为某个带符号的实部或虚部，因此

\[
\psi_c(\phi)=A\cos\phi+B\sin\phi
\]

在该区间内成立。

每个区间的最大值只需检查：

1. 区间两个端点；
2. 若位于区间内部，则检查 \(\phi=\operatorname{atan2}(B,A)\) 对应的驻点。

排序所有切换点需要 \(O(B\log B)\)，之后线性扫描各区间即可得到精确全局最大值。最终：

\[
b_i^\star
=
\arg\max_{q\in\mathcal Q}
\operatorname{Re}(e^{-j\phi^\star}\bar q c_i).
\]

再通过 \(b\leftarrow b\,b_1^*\) 固定 \(b_1=1\)。

### 6.3 联合窗口与调制的全局 ML

令

\[
c_k=S^HX^HP_k^Hy.
\]

对于每个 k，使用上述精确 phase-sweep 得到

\[
s_k^\star=\max_{b\in\mathcal Q^B}|b^Hc_k|.
\]

则

\[
\boxed{
k^\star=\arg\max_k\frac{(s_k^\star)^2}{E_x},
\qquad
b^\star=b_{k^\star}^\star.
}
\]

如果对所有合法 k 进行扫描，该方法在以下假设下是原始离散问题的全局 ML 解：

- 单脉冲模型正确；
- 噪声为白复高斯；
- g 是未知公共复标量；
- QPSK 符号独立且无额外序列先验；
- LFM 参考、区块边界和重复矩阵 S 已知。

复杂度：

\[
O(LM+LB\log B)
\]

（直接构造所有 \(c_k\) 的一种实现；可进一步利用滑动相关或 FFT 降低相关计算成本）。

对当前配置，\(L=2881,\ M=320,\ B=16\)。这很可能比每个候选窗口执行几十到上百步的连续调制优化更有吸引力，但必须实测，不能仅凭渐近复杂度下结论。

当前旧生成器使用正实增益 \(g\ge0\)，应单独作为受限模型处理。此时

\\[
g^\\star=\\frac{[\\operatorname{Re}(b^Hc_k)]_+}{E_x},\\qquad
\\max_{b\\in\\mathcal Q^B}\\operatorname{Re}(b^Hc_k)
=\\sum_i\\max(|\\operatorname{Re}c_{k,i}|,|\\operatorname{Im}c_{k,i}|).
\\]

该调制子问题逐坐标可分，不需要未知公共相位的 phase-sweep；由于增益相位被限制为零，也不能使用 \(b_1=1\) 的复增益 gauge。新复增益实验和旧正实增益实验必须分别报告。

### 6.4 对 alpha 相位先验的处理

alpha 是目标函数中的正则化权重，不是调制段数、调制频率或采样率。对采样序列的一阶差分矩阵 \(D_M\)，

\[
\frac{\alpha}{2}\|D_Mm\|_2^2
=\frac{\alpha}{2}\sum_{i=1}^{M-1}|m_{i+1}-m_i|^2.
\]

若 \(m=Sb\) 是连续分段常数信号，则段内差分为零，只在段边界有贡献：

\[
\|D_MSb\|_2^2
=\sum_{r=1}^{B-1}|b_{r+1}-b_r|^2.
\]

因此它等价于段间 QPSK 转移惩罚。对 QPSK，转移代价分别为：相同相位 0、相差 90 度 2、相差 180 度 4。alpha 越大，越倾向于相邻段保持相同相位。

若用 Gibbs/Markov 先验解释，可令

\[
p(b)\propto\exp\left(-\frac{\alpha}{2}
\sum_{r=1}^{B-1}|b_{r+1}-b_r|^2\right).
\]

对应相邻段相同、相差 90 度、相差 180 度的未归一化转移权重分别为 \(1,e^{-\alpha},e^{-2\alpha}\)。只有当真实 RIS 调制过程确实具有这种相位转移偏好时，正 alpha 才有明确的 MAP 解释。

当前默认生成器在每个调制段独立、均匀地抽取 QPSK 相位，因此其真实先验是 i.i.d. 均匀，MAP/ML 主模型应取 \(\alpha=0\)。现有求解器中的 alpha_tv=6 是历史正则化设置，不是物理参数；保留它只用于复现旧算法和展示先验失配影响。

对于 \(\alpha>0\)，固定复增益 g 时的段符号子问题可写成 4 状态链式动态规划：

\[
V_i(q)=
\max_{q'\in\mathcal Q}
\left[
V_{i-1}(q')
+2\operatorname{Re}(g^*\bar q c_i)
-\frac{\alpha}{2}|q-q'|^2
\right].
\]

其复杂度为 \\(O(|\\mathcal Q|^2B)=O(16B)\\) 每次 g 评估。这里的 16 是四状态转移数，不是调制段数。由于 g 已被 profile 消元，整体 MAP 问题还需要对复 g 做二维外层最大化；该外层不是一般意义上的凹问题。可以用有界二维 branch-and-bound 或有严格上界的搜索，而不能声称一次 Viterbi 就给出 profile-MAP 全局解。
---

## 7. 三类算法方向及其保证

### A. 交替窗口–调制优化（AO）

原始离散 profile 目标：

\[
J(k,b)
=
-\frac{|b^Hc_k|^2}{E_x}
+\alpha R(b).
\]

更新：

1. 固定 b，窗口全局更新：
   \[
   k^{t+1}=\arg\max_k |b^Hc_k|^2.
   \]
2. 固定 k，更新 b：
   - \(\alpha=0\)：精确 phase-sweep；
   - \(\alpha>0\)：使用离散 DP/外层 g 搜索，或 EXPP-I 松弛。
3. 更新增益：
   \[
   g^{t+1}=(b^{t+1})^Hc_{k^{t+1}}/E_x.
   \]

性质：

- k 子问题有闭式全局解；
- \(\alpha=0\) 时 b 子问题有上述精确全局解；
- 两个子问题都精确求解时，目标单调不增；
- 状态集合有限，采用确定性 tie-break 后有限步终止于坐标最优点；
- 交替算法本身不保证联合全局最优；
- 若对所有 k 分别精确求 b，再比较所有 profile likelihood，则得到全局 ML，而不是普通 AO。

若用 EXPP-I 松弛固定 k 的 b 子问题：

\[
\min_{b\in\mathcal D_Q^{B-1}}
\frac12\|y-gA_kb\|^2
+\frac{\alpha}{2}\|D_bb\|^2
+\lambda_m((B-1)-\|b_{2:B}\|^2).
\]

投影是逐坐标二维 diamond 投影。固定 g 时数据项 Hessian 为

\[
H_b=|g|^2A_k^HA_k+\alpha D_b^HD_b.
\]

按该目标归一化，若 \(\lambda_m>\lambda_{\max}(H_b)/2\)，负平方范数会使该子问题目标严格凹；但最小化严格凹函数仍然是非凸问题。EXPP 的全局 exactness 不意味着 PG 能找到全局最小点。

### B. 联合 W–m Majorization-Minimization

采用第 5 节完整记录软窗口模型：

\[
F(u,b,g)
=
\frac{1}{2\sigma^2}\|y-gA(u)b\|^2
+\frac{\alpha}{2}\|D_bb\|^2
+\lambda_Wh_W(u)+\lambda_mh_m(b).
\]

定义

\[
C_b=[A_0b,\ldots,A_{L-1}b],\qquad A_u=\sum_ku_kA_k,
\]

\[
r=gA_ub-y.
\]

固定 b,g 时：

\[
\nabla_uf
=
\frac{1}{\sigma^2}
\operatorname{Re}\{(gC_b)^Hr\}.
\]

固定 u,g 时，Wirtinger 梯度为：

\[
\frac{\partial f}{\partial b^*}
=
\frac{1}{2\sigma^2}
\left(
|g|^2A_u^HA_ub-g^*A_u^Hy
\right)
+\frac{\alpha}{2}D_b^HD_bb.
\]

增益更新为：

\[
g^\star=\frac{(A_ub)^Hy}{\|A_ub\|^2}.
\]

#### Hessian 结构

把复 b 拆成实部、虚部，令 \(\theta=(u,\operatorname{Re}b,\operatorname{Im}b)\)，则数据项 Hessian 可写成

\[
\nabla^2 f
=
\frac1{\sigma^2}J^TJ
+
\frac1{\sigma^2}
\sum_n
\operatorname{Re}
\left\{
r^H
\frac{\partial^2(gA(u)b)}
{\partial\theta_i\partial\theta_j}
\right\}.
\]

因为 \(A(u)b\) 对 u、b 分别线性、联合双线性：

- \(H_{uu}\) 是半正定 Gram 矩阵；
- \(H_{bb}\) 是半正定 LS Hessian 加差分先验 Hessian；
- 只有 u–b 混合二阶项包含残差曲率；
- 联合 Hessian 一般不定。

因此不能把联合问题称为凸优化。

#### MM 上界

对结构化窗口惩罚：

\[
h_W(u)=M+u^TGu-2M\|u\|^2.
\]

其中 \(G\succeq0\)，而负平方范数为凹项。由

\[
-\|u\|^2
\le
-2(u^t)^Tu+\|u^t\|^2,
\]

得到接触上界：

\[
\widehat h_W(u|u^t)
=
M+u^TGu
-4M(u^t)^Tu
+2M\|u^t\|^2.
\]

调制惩罚使用：

\[
-\|b\|^2
\le
-2\operatorname{Re}\{(b^t)^Hb\}
+\|b^t\|^2.
\]

每个 MM 子问题分别在 simplex 和 product-diamond 上求解：

- u 子问题的二次 Hessian 包含
  \[
  \sigma^{-2}|g|^2\operatorname{Re}(C_b^HC_b)+2\lambda_WG,
  \]
  是半正定的；
- b 子问题的 Hessian 包含
  \[
  \sigma^{-2}|g|^2A_u^HA_u+\alpha D_b^HD_b,
  \]
  也是半正定的。

可用投影梯度/FISTA 解子问题，采用回溯确保实际目标下降。固定参数下可取

\[
\eta_u\le 1/L_u,\qquad \eta_b\le1/L_b,
\]

其中 \(L_u,L_b\) 分别由相应 Hessian 的谱范数上界给出。

在固定 \(\lambda_W,\lambda_m\)、可行集紧、profile 分母有正下界、子问题精确求解或满足充分下降条件，并加入必要 proximal 项时，可利用 block-MM/BSUM 理论证明目标单调下降、迭代有界，极限点满足相应 block-stationarity/KKT 条件。

不保证全局联合最优。此外，改变 homotopy 惩罚权重会改变目标函数，跨阶段目标值不能直接当作同一个 Lyapunov 函数证明单调。

### C. 多假设窗口优化

维护多个物理窗口假设，而不是将多个窗口解释为一个实际混合脉冲：

\[
\mathcal H_t
=
\{(k_i,b_i,g_i,\ell_i,\pi_i)\}_{i=1}^K.
\]

每个假设拥有自己的调制和增益：

\[
g_i^\star
=
\frac{(A_{k_i}b_i)^Hy}{\|A_{k_i}b_i\|^2}.
\]

对每个候选窗口分别做精确 phase-sweep 或 MAP/EXPP 调制恢复，再按完整记录 profile likelihood 排序。

可选的归一化权重为

\[
\pi_i
\propto
\exp(-\ell_i)\,p(k_i),
\]

但这只是有限候选上的近似 posterior，不应称为完整 Bayesian posterior，除非对 g、b 和噪声模型进行了正确积分。

性质：

- 给定候选集时，可精确找到其中的最佳假设；
- 若候选集包含真实全局最优窗口，则不会因提前锁定单个 k 而丢失该解；
- 若 K<L 且没有严格上界剪枝，则没有全局最优保证；
- K=L 且每个 k 的 b 子问题精确时，退化为全局 ML 扫描。

复杂度约为 \(O(KB\log B)\) 加候选生成成本，内存为 \(O(KB)\)。必须报告 candidate recall@K，而不只是最终 accuracy。

---

## 8. 必须严格区分的理论保证

| 结论 | 可以证明什么 | 不能声称什么 |
|---|---|---|
| 固定 k,b 的 g 更新 | 全局最优闭式解 | 联合全局最优 |
| 固定 b 的 k 更新 | 全局相关峰 | 未知 b 时的联合最优 |
| 固定 k、无先验的 QPSK phase-sweep | 全局离散调制最优 | 有 Markov 先验时仍全局最优 |
| 所有 k + 精确 phase-sweep | 在给定模型下全局 ML | 模型失配下仍最优 |
| EXPP exact penalty | 惩罚问题全局最优解等于离散问题 | PG/MM 必然找到该解 |
| 固定参数 MM | 目标下降、极限点满足适当驻点条件 | 全局最优 |
| 最终硬量化 | 输出属于物理离散集合 | 量化结果是原混合整数问题全局最优 |

这是论文写作和实验报告必须遵守的边界。

---

## 9. 计算复杂度与现有算法比较

令 \(L=N-M+1\)，B 为 QPSK 块数。

| 方法 | 主要成本 | 主要风险 |
|---|---|---|
| Direct correlation search | 固定 b 时 \(O(LB)\) | 不能独立解决未知 b |
| 当前 Top-K | 粗搜索 + K 次迭代调制恢复 | 候选漏检、初始化依赖 |
| AO + phase-sweep | 每轮 \(O(LB+B\log B)\) | 坐标局部最优 |
| 全窗口 exact profile ML | \(O(LM+LB\log B)\) | 依赖独立 QPSK/公共复增益假设 |
| 联合 W–m MM | 每轮矩阵自由/卷积运算和投影 | 软窗口非物理、局部驻点 |
| 多假设 K-window | \(O(KB\log B)\) 加候选生成 | recall 依赖候选集 |

对当前 \(L=2881,M=320,B=16\)，应优先测量 exact profile ML 的实际延迟和内存，而不是先投入 W 的全矩阵优化。

---

## 10. 相关文献与创新边界

### 10.1 EXPP

1. Junbin Liu, Ya Liu, Wing-Kin Ma, Mingjie Shao, Anthony Man-Cho So, “Extreme Point Pursuit—Part I: A Framework for Constant Modulus Optimization,” arXiv:2403.06506。重点：Theorem 1 的 Lipschitz-gradient concavification 条件；Theorem 3/4 的误差界 exact penalty；MPSK 凸包误差界在 QPSK 下 \(\nu=1/\sin(\pi/4)=\sqrt2\)；homotopy 是算法策略，不是全局收敛证明。  
   https://arxiv.org/abs/2403.06506

2. Junbin Liu, Ya Liu, Wing-Kin Ma, Mingjie Shao, Anthony Man-Cho So, “Extreme Point Pursuit—Part II: Further Error Bound Analysis and Applications.” 重点：PPM/SAM 集合及 \(h(W)=M+\|W1\|^2-2\|W\|_F^2\)；其原始误差界针对 assignment 集合，不自动保证连续时间顺序。  
   https://www1.se.cuhk.edu.hk/~manchoso/papers/expp_pt2-TSP.pdf

### 10.2 联合同步与数据检测

3. Tai-Yuan Cheng and Kwang-Cheng Chen, “Fully Digital Joint Phase Recovery, Timing Synchronization and Data Sequence Demodulation,” MILCOM 1996；扩展论文发表于 IEICE Transactions on Communications, Vol. E80-B, No. 2, pp. 357–365, 1997。该工作已经明确研究联合载波相位、符号定时和数据序列估计，并从 ML 推导。因此不能把“联合同步与解调”本身作为本项目的新颖性。其调制、信号模型和算法与当前 RIS-LFM 单脉冲 QPSK 模型不同。  
   https://scholars.lib.ntu.edu.tw/server/api/core/bitstreams/ea13b646-f6ed-4279-b86a-76e812112092/content

4. K. Mackenthun, “A fast algorithm for maximum likelihood detection of QPSK or \(\pi/4\)-QPSK sequences with unknown phase,” IEEE PIMRC 1992, pp. 240–244, DOI: 10.1109/PIMRC.1992.279928。这是必须核查的相近工作。它研究未知相位下的 QPSK/\(\pi/4\)-QPSK 最大似然序列检测，不能把“公共未知相位可转化为相位搜索”单独宣传为全新思想。其摘要针对差分编码 MPSK 的多符号检测，和当前未差分编码、未知整数脉冲时延的模型仍有差别。  
   https://doi.org/10.1109/PIMRC.1992.279928

5. Giulio Colavolpe and Riccardo Raheli, “On Noncoherent Sequence Detection of Coded QAM,” IEEE Communications Letters, Vol. 2, No. 8, 1998, pp. 211–213。研究未知确定性载波相位下的非相干序列检测，采用 Viterbi 和 per-survivor processing。它说明公共未知相位与数据序列联合估计已有成熟研究。  
   https://www.tlc.unipr.it/colavolpe/papers/j4.pdf

### 10.3 雷达脉内调制估计与异步解调

6. Xiao-Hu Ru, Zheng Liu, Zhi-Tao Huang, Wen-Li Jiang, “Near-optimal estimation of radar pulse modulation waveform,” IET Signal Processing, 2016, DOI: 10.1049/iet-spr.2015.0273。该工作针对同一雷达发射机的一组截获脉冲，先用 cross-ambiguity function 联合对齐时延和频偏，再用 ML 累积估计调制波形。它是低 SNR 雷达调制估计的重要对照，但不是单脉冲、已知 LFM 参考、未知 QPSK 块序列的联合窗口恢复。  
   https://doi.org/10.1049/iet-spr.2015.0273

7. Toru Takahashi, Yasunori Kato, Kentaro Isoda, Yusuke Kitsukawa, “Study on a Doppler-Tolerant Waveform Design for Joint Radar and Communication Systems,” IEICE Transactions on Communications, Vol. E108-B, No. 2, pp. 189–207, 2025, DOI: 10.23919/transcom.2024EBP3039。该工作将通信符号嵌入 LFM 侧带子载波，并设计异步接收机：先通过雷达处理估计 delay/Doppler，再提取通信符号。它证明 LFM 异步同步与通信解调已有直接研究，但其符号嵌入位置、信号结构和解调方式不同。  
   https://doi.org/10.23919/transcom.2024EBP3039

### 10.4 当前可辩护的创新边界

目前不能声称：

- 首次联合同步和数据解调；
- 首次处理未知公共载波相位的 QPSK；
- 首次把 EXPP 用于窗口矩阵；
- 首次对连续窗口凸包进行一维参数化。

可能形成贡献的方向是：

1. 针对单个 RIS 调制 LFM 脉冲，建立包含未知整数窗口、未知复增益和离散 QPSK 块序列的完整记录 profile-likelihood 模型；
2. 利用公共复增益和 QPSK 结构，构造精确的窗口条件调制求解及联合全窗口 ML 算法；
3. 在该物理离散问题上，构造结构化窗口与 QPSK 的联合 EXPP-MM 松弛，并明确证明 exactness 条件和算法收敛边界；
4. 若多假设或联合 MM 相比 exact profile ML 有额外的低 SNR、鲁棒性或复杂度优势，再把它作为核心算法贡献。

最终新颖性必须在更完整的 IEEE Xplore / Google Scholar / arXiv 文献检索后再判断。

---

## 11. 分阶段实验计划

### Stage 0：协议和实现边界

- 新实验全部写入 results/joint_w_m_YYYYMMDD/；
- 不覆盖既有目录、checkpoint、输入数组或报告；
- 复用 SimulationConfig 和信号模型；
- 对每条记录固定同一份 y、x、true k、true b，所有方法配对；
- 新增 complex-gain 模式时保留原始正实 gain 模式；
- 先在 validation 选择参数，提交 lock，再生成最终 test。

### Stage 1：小规模数学正确性

构造小规模 \(N,M,B,L\)，可以穷举所有离散解，验证：

1. full-record LS 与 profile likelihood 等价；
2. 提取窗口模型遗漏窗口外能量的差异；
3. phase-sweep 与 \(4^B\) 穷举完全一致；
4. 全窗口扫描与穷举 \((k,b)\) 联合 ML 一致；
5. 全局 QPSK 旋转规范不改变 likelihood；
6. 连续软窗口模型在 \(u=e_k\) 处回到物理模型；
7. QPSK diamond 和 simplex 投影正确；
8. EXPP-I / EXPP-II 惩罚及误差界正确；
9. 全部梯度通过 central finite-difference；
10. MM 上界接触且始终不低于原目标。

### Stage 2：Oracle window 与 modulation

固定真实 k，针对多个可配置分段方案分别比较：

- Oracle + exact phase-sweep；
- Oracle + 当前 LS-EXPP-I；
- Oracle + \(\alpha=0\)；
- Oracle + \(\alpha=6\)；
- Oracle + complex-gain 随机相位；
- Oracle + positive-real gain。

分段配置至少覆盖不同 B、等长段和含较短末段的配置；改变采样频率时保持物理段持续时间不变，并检查 q_b 随 Fs 变化的行为。另设独立配置改变物理段持续时间，从而改变 B。所有配置都由通用 S 构造，不把 16 或 20 写入算法。目标是确认精确 phase-sweep 是否真正达到离散 ML，并明确 alpha 先验与独立随机段相位的失配影响。

### Stage 3：完整盲同步

统一比较：

1. Direct correlation search；
2. 现有 1D-EXPP；
3. 当前 Top-K Candidate Search；
4. Oracle-window modulation recovery；
5. 全窗口 exact profile ML；
6. AO + exact/EXPP modulation；
7. joint W–m MM；
8. multi-hypothesis K-window。

重点指标：

- Delay exact hit rate；
- Delay MAE；
- QPSK block accuracy / SER；
- Joint success rate（delay 与全部 block 同时正确）；
- Candidate recall@K；
- Gain NMSE 和相位误差；
- 完整 profile likelihood；
- 单条记录平均、P50、P95 运行时间；
- CPU/GPU 峰值内存。

### Stage 4：鲁棒性与独立测试

逐步增加：

- 随机复增益相位；
- 低 SNR；
- 未知初始化；
- 块边界轻微偏差；
- 不同段数 B、不同段长 q_b 和非等长分段；
- 采样频率 Fs 改变但物理段持续时间保持不变；
- 不采用分段常数结构（S=I）；
- 适量 Doppler 作为模型失配压力测试。

先冻结 validation 协议和参数，再运行独立 test。对配对方法报告 seed-level bootstrap 区间。不能仅凭单条轨迹或某一个 SNR 宣称优势。

---

## 12. Go / No-Go 标准与下一步

### Go：继续开发 W–m-MM 的条件

至少满足以下一项，并且结果在独立测试上成立：

- 低 SNR 下显著提高 delay hit / joint success；
- 在相同计算预算下提高 modulation accuracy；
- 对差初始化明显更鲁棒；
- 在相同性能下显著降低运行时间；
- 提供现有 Top-K 没有的严格可证明性质，并且该性质对实验有实际价值。

### No-Go：应放弃 W 作为主算法的情况

若全窗口 exact profile ML 已经达到或超过 W–m-MM，且复杂度可接受，则没有必要保留一个更复杂的连续矩阵优化器。

若 W–m-MM 仅仅把 u 写成 W、最终硬化仍等价于原来的相关峰搜索，且没有提升低 SNR 或初始化鲁棒性，则应将其作为负面结果记录，不作为论文主贡献。

### 建议的论文定位

暂定研究题目：

**Joint Blind Window and QPSK Modulation Recovery for RIS-Modulated LFM Pulses**

该题目只是工作标题。是否强调 Structured Extreme-Point Optimization，取决于联合 EXPP-MM 是否在实验中证明了独立价值。

### 当前停止点

本文件是第一阶段数学研究方案。当前不启动全规模实验，不改默认 solver，不改 TAES 稿件。下一步审阅：

1. 完整记录 profile-likelihood 是否作为主统计模型；
2. 一般分段常数模型 \(m=Sb\) 是否作为物理模型，且 B、q_b 仅作为可配置实验参数而非固定常数；
3. \(\alpha=0\) 是否作为独立均匀 QPSK 的主 ML 模型，正 alpha 是否仅作为有依据的 Markov 先验扩展；
4. exact phase-sweep 是否先作为任意 B 下联合离散问题的全局基准；
5. W–m-MM 是否仅作为候选算法，而非预设最终方案。

只有这些问题审阅通过后，才进入 Stage 1 的独立实现。

---

## References

- Liu et al., *Extreme Point Pursuit—Part I: A Framework for Constant Modulus Optimization*, arXiv:2403.06506.
- Liu et al., *Extreme Point Pursuit—Part II: Further Error Bound Analysis and Applications*.
- Cheng and Chen, *Fully Digital Joint Phase Recovery, Timing Synchronization and Data Sequence Demodulation*, MILCOM 1996 / IEICE 1997.
- Mackenthun, *A fast algorithm for maximum likelihood detection of QPSK or π/4-QPSK sequences with unknown phase*, PIMRC 1992.
- Colavolpe and Raheli, *On Noncoherent Sequence Detection of Coded QAM*, IEEE Communications Letters, 1998.
- Ru et al., *Near-optimal estimation of radar pulse modulation waveform*, IET Signal Processing, 2016.
- Takahashi et al., *Study on a Doppler-Tolerant Waveform Design for Joint Radar and Communication Systems*, IEICE Transactions on Communications, 2025.
