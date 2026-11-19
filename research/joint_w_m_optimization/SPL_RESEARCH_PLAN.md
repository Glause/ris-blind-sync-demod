# SPL 研究计划（2026-11-19 修订）：非合作 RIS 调制 LFM 回波检测与精确盲同步解调

状态：当前唯一有效的 SPL 执行计划；研究阶段，尚未达到投稿成熟度  
目标分支：research/joint-w-m-optimization  
本次修订基于 R1.3 审查和作者确认的非合作物理场景。

> **本文件取代此前“已知分段矩阵 S 的 Exact Profile-ML / Joint W–m”作为当前 SPL 主线的设定。** 旧版计划、PROPOSAL.md、Stage 1–3A 及 W–m 连续松弛材料保留为历史研究记录，不删除、不覆盖；除非作者另行批准，不再把“接收端已知分段边界”作为当前 SPL 的物理假设，也不继续把 Joint W–m MM 作为主线。

---

## 0. 已冻结的研究目标

### 0.1 真实物理场景

研究的是**非合作雷达对带有可编程超表面的目标进行探测**：

- 雷达知道自己发射的 LFM 参考波形。
- 雷达知道超表面采用四个 QPSK 离散相位状态：
  \[
  \mathcal Q=\{1,j,-1,-j\}.
  \]
- 雷达与超表面之间没有状态信息或控制协议共享。
- 雷达不知道目标是否存在、回波时延、传播复增益、实际 QPSK 状态序列、状态切换时刻、切换次数、分段数量或保持时间。
- 超表面可能以分段保持方式调制，但接收机不得使用真实分段边界或真实分段数量作为先验。

核心问题：

> 当目标上的超表面通过未知 QPSK 相位调制破坏传统 LFM 脉冲压缩的相干积累时，雷达能否仅利用已知发射波形，在低信噪比下检测目标，并联合恢复目标时延和超表面相位状态？

### 0.2 初始研究范围

第一阶段使用单个孤立目标回波、单个未知复传播增益和复高斯白噪声：

- 单脉冲；
- 单目标；
- 完整接收记录；
- 未知整数时延；
- 未知复增益；
- 已知 QPSK 四态集合；
- 未知 samplewise QPSK 状态；
- AWGN；
- 零脉内 Doppler。

当前模型不声称覆盖多径、杂波、载频偏差、相位噪声、非理想 RIS 状态、多目标、脉冲重叠或实测硬件。上述内容只能作为后续扩展，不能混入当前精确 ML 证明。

### 0.3 未知分段结构的正确表达

主模型直接使用：

\[
\mathbf m\in\mathcal Q^M.
\]

它允许每个采样点独立取四态，因此包含任意分段常值 QPSK 序列，也包含更快的状态变化。接收机不需要知道 B 或边界。

不要在主模型中写成已知的：

\[
\mathbf m=\mathbf S\mathbf b,\quad \mathbf b\in\mathcal Q^B
\]

因为这会重新引入接收端知道 S 的假设。

如果实际生成器采用分段保持状态，则在仿真中随机生成分段边界和状态，再将其展开为 samplewise m 输入接收机。真实边界只用于评价，不提供给接收机。

**未知分段数量和边界已经由 samplewise m 隐式包含。** 若要利用最小保持时间、切换率或段数先验提高性能，必须另行提出有物理依据的未知变点 / 模型选择方法；不得固定为 16 段、每段 20 点或其他预设周期。

从估计序列恢复的是可观测的相位状态变化。若控制器在一个边界前后恰好选择相同 QPSK 状态，该内部控制事件从回波中不可辨识，不应计为可恢复的真实相位切换。

---

## 1. 与 TAES 主线的边界

TAES 最新稿件为：

Blind Synchronization and Two-Bit Demodulation of RIS-Assisted Ambient Backscatter LFM Signals via Physics-Guided Candidate Search

TAES 与 SPL 的基础物理观测模型都涉及 samplewise QPSK 乘性调制。**不能再声称“未知分段边界”本身是 SPL 相对 TAES 的区别**，因为 TAES 接收机同样不使用已知分段边界。

真正的区别是研究任务、统计准则、求解保证和实验结论：

| 项目 | TAES | 当前 SPL |
|---|---|---|
| 目标存在性 | 以目标回波已存在为条件 | 显式检验 H0 / H1 |
| 核心任务 | 盲同步和序列恢复 | 非合作目标检测 + 精确联合估计 |
| 状态集合 | QPSK | QPSK |
| 状态序列 | samplewise，未知 | samplewise，未知 |
| 时延和增益 | 未知 | 未知 |
| 优化目标 | 带二次变差正则化的近似估计 | 无序列正则的离散 GLRT / ML |
| 主要方法 | STCI、Top-K、EXPP-I、homotopy、可选 CNN | GLRT、Profile-ML、Exact QPSK Phase Sweep、B1 Safe Search |
| 最优性 | 有限候选和有限迭代，不保证联合全局最优 | 目标是对原始离散模型给出全局 ML 认证 |
| 核心指标 | 时延和调制恢复 | Pd-Pfa、检测门限、检测后的时延和状态恢复 |

严格禁止将 TAES 的 EXPP-I、alpha=6 二次变差正则、STCI、局部 Top-K、CNN、2400 条测试观测、图表或逐记录结果复制到 SPL 作为新实验。

两篇论文可以共享必要的物理背景和经核对的代数事实，但必须：
1. 明确引用关联稿件；
2. 使用独立的实验协议、随机种子、输入记录和结果文件；
3. 不复用相同图表、逐记录数据或性能结论；
4. 不把同一推导改换符号后重复包装为两篇论文各自的独立创新；
5. 将 TAES 定位为条件于回波存在的正则化近似接收机，将 SPL 定位为显式 H0/H1 检验及精确离散 GLRT 接收机。

---

## 2. 非合作检测与联合估计模型

令完整接收记录为 y∈C^N，已知 LFM 参考为 x∈C^M，M≤N，合法整数时延集合为：

\[
\mathcal K=\{0,\ldots,N-M\},\quad L=N-M+1.
\]

定义 X=diag(x)，P_k 为将长度 M 脉冲插入完整记录第 k 个位置的矩阵。未知 QPSK 调制向量为 m∈Q^M，未知复传播增益为 g∈C。

初始假设：

\[
H_0:\quad \mathbf y=\mathbf w,
\]

\[
H_1:\quad \mathbf y=g\mathbf P_k\mathbf X\mathbf m+\mathbf w,
\quad
\mathbf m\in\mathcal Q^M,
\]

其中：

\[
\mathbf w\sim\mathcal{CN}(0,\sigma^2\mathbf I_N).
\]

主模型采用未知复增益。正实增益只作为数值单元测试或受限模型对照，不作为实际雷达主模型。

SNR 沿用每采样点定义：

\[
\mathrm{SNR}=10\log_{10}(|g|^2/\sigma^2),
\]

因为当前 LFM 和 QPSK 状态均为单位模。

### 2.1 复增益 Profile-ML

定义：

\[
E_x=\|\mathbf x\|_2^2,\qquad
\mathbf c_k=\mathbf X^H\mathbf P_k^H\mathbf y.
\]

由于 |m_i|=|x_i|=1：

\[
\|\mathbf P_k\mathbf X\mathbf m\|_2^2=E_x.
\]

固定 k、m 时，复增益的 ML 估计为：

\[
\hat g(k,\mathbf m)=\frac{\mathbf m^H\mathbf c_k}{E_x}.
\]

消去 g 后，完整记录的 profile improvement 为：

\[
J_k(\mathbf m)=\frac{|\mathbf m^H\mathbf c_k|^2}{E_x}.
\]

联合离散最大似然统计量：

\[
\boxed{
T(\mathbf y)=
\max_{k\in\mathcal K}
\max_{\mathbf m\in\mathcal Q^M}
\frac{|\mathbf m^H\mathbf c_k|^2}{E_x}
}
\]

注意：该目标必须从完整记录似然推导。||y||² 是 H0/H1 似然中的共同项，但在不同噪声方差处理下，不能随意丢弃其统计作用。

### 2.2 已知噪声方差的 GLRT

当 σ² 已知：

\[
\log\Lambda(\mathbf y)=\frac{T(\mathbf y)}{\sigma^2}.
\]

检测规则：

\[
T(\mathbf y)>\eta
\quad\Longrightarrow\quad H_1.
\]

阈值 η 根据目标虚警率 P_FA 确定。

### 2.3 未知噪声方差的 GLRT

若 H0/H1 共用一个未知 σ²，分别最大化噪声方差后：

\[
\hat\sigma_0^2=\frac{\|\mathbf y\|_2^2}{N},
\qquad
\hat\sigma_1^2=
\frac{\|\mathbf y\|_2^2-T(\mathbf y)}{N}.
\]

当残差严格为正时：

\[
\Lambda(\mathbf y)=
\left(
\frac{\|\mathbf y\|_2^2}
{\|\mathbf y\|_2^2-T(\mathbf y)}
\right)^N.
\]

等价的单调统计量为：

\[
\rho(\mathbf y)=\frac{T(\mathbf y)}{\|\mathbf y\|_2^2}.
\]

需单独处理 y=0、零残差、数值区间跨越阈值等退化情况。已知方差 GLRT 为主推导；未知方差版本作为重要的鲁棒检测扩展，是否进入主文由后续实验决定。

### 2.4 阈值与虚警率

T(y) 是对全部合法时延和 QPSK 序列取最大值的统计量。不同窗口之间相关，且 QPSK 序列本身是离散复合 nuisance 参数。

**不能直接套用单个匹配滤波器的卡方门限，也不能假设全部窗口独立。**

初始采用独立 H0 噪声记录进行阈值标定：
- calibration H0 与 test H0 完全分离；
- 每个检测器独立标定达到相同目标 P_FA 的阈值；
- 在独立测试 H0 上报告实际 P_FA 和置信区间；
- 在独立 H1 上报告 P_D；
- 若采用重要抽样或尾部分布外推，必须单独验证，不能代替直接 Monte Carlo 结果而不披露。

---

## 3. 精确 GLRT 求解器

### 3.1 Exact QPSK Phase Sweep

对每个窗口：

\[
J_k^\star=
\max_{\mathbf m\in\mathcal Q^M}
\frac{|\mathbf m^H\mathbf c_k|^2}{E_x}.
\]

复增益下利用有限事件相位扫描：

\[
\max_{\mathbf m\in\mathcal Q^M}
|\mathbf m^H\mathbf c|
=
\max_{\phi\in[0,\pi/2)}
\sum_{r=1}^{M}
\max\left(
|\Re(e^{-j\phi}c_r)|,
|\Im(e^{-j\phi}c_r)|
\right).
\]

使用 t=tan(phi) 将事件位置和候选目标转化为有理数，通过 Fraction 精确比较得到固定窗口的全局 QPSK 最优值。

该算法的基本有限事件思想已有非相干 PSK 文献先例，不应单独声称首次提出。它在本文中作为精确 GLRT 内层求解器。

### 3.2 B1 Safe Search

对每个窗口：

\[
U_1(k)=
\frac{(\sum_{r=1}^{M}|c_{k,r}|)^2}{E_x}
\ge J_k^\star.
\]

B1 使用该上界对时延窗口排序，维护可行 QPSK 序列产生的精确 incumbent，并仅在所有剩余窗口均有有效上界且：

\[
\max_{k\in\mathcal R}U_k^{\mathrm{upper}}
<
J_{\mathrm{inc}}^{\mathrm{lower}}
\]

时终止。

B1 不改变全窗口离散 ML 的最优解。它减少的是精确内层 QPSK 求解次数；它并不会自动消除全部窗口的相关量计算。

三角不等式本身不是原创。论文贡献应围绕它如何构成完整的非合作 GLRT 搜索、如何获得可验证的全局最优结果，以及实际计算收益。

### 3.3 数值认证

R1.3 是当前认证实现的基础，但其运行时舍入模式检查仍需补充。认证状态必须区分：
- CERTIFIED_UNIQUE；
- CERTIFIED_TIED_MIN_K；
- UNRESOLVED；
- 输入或运行环境不满足认证假设时拒绝认证。

不得将 UNRESOLVED 伪装成已认证，也不得用普通 float 相等判断数学并列。

复增益下，m 和 g 存在四重公共 QPSK 旋转歧义：

\[
\mathbf m\mapsto q\mathbf m,\quad
g\mapsto g/q,\quad q\in\mathcal Q.
\]

状态序列恢复指标必须采用 gauge-aligned SER / accuracy；绝对相位状态不能在没有额外相位参考时宣称唯一可辨识。

---

## 4. R1.3 审查状态与后续技术约束

### 4.1 已确认成果

R1.3 HEAD：

5fde1a601b32e2baa2fbf3ba65b6c0de68651437

- 修复无效窗口可能被提前终止遗漏的问题；
- T_i 构造、复数乘加、subnormal 和 underflow 误差界改为显式向外计算；
- 上界使用显式树形归约；
- exact E_x 和每个已求解窗口的相关量来自原始 binary64 输入的 Fraction；
- 复增益 Exact QPSK Phase Sweep、正实增益闭式解和全局 exact tie-break 已接入；
- residual / profile likelihood 有区间；
- 精确增益字段保留 Fraction；
- Qoder 报告相关测试 6526 passed，R1.3 新增 74 项。

### 4.2 R1.3 当前限制

- benchmark 仅 66 条记录、每 cell 3 条，是 smoke 验证，不是统计性能结论；
- 生产 B=16 复增益约 1.4× 加速；正实增益约慢 24.4×；
- 10 个 benchmark cell 中 9 个慢于 Full-window Exact ML；
- bound_s 占生产复增益运行时间约 61%；
- samplewise_b32 benchmark 是 M=B=32，不是 M=B=320；
- 已有 M=B=320 的 q=1 单元测试，但没有 M=320、N=3200 的完整 samplewise 性能 benchmark；
- tightness_certificate 在 66 条记录中没有实际触发；
- 真实记录尚未触发 UNRESOLVED，只有显式关闭 exact sweep 的测试覆盖。

因此，R1.3 当前是可信的精确参考实现和正确性基础，不应宣传为通用高性能生产求解器。

### 4.3 R1.4 必须完成的最小环境闭合

不修改 R1.3 历史文件，新建 R1.4：
1. 增加 round-to-nearest / ties-to-even 运行时探测；
2. 检查 NumPy 基本 ufunc 的舍入和渐进下溢行为，而不只检查 Python scalar arithmetic；
3. 检查 NumPy nextafter 与 sqrt 实际路径；
4. 将 float(Fraction) 正确舍入验证纳入明确的环境契约，或严格限定支持的解释器；
5. explained_abs_err 作为误差上界时向上舍入；
6. 修正 float_down_sat 对“略高于最大有限 float”的文档描述；
7. 修复 R1.3 benchmark 中 R1.1 inner_certified 读取 candidates[0] 而非返回 winner 对应候选的问题，避免错误报告历史对照；
8. 保留所有 R1.3 原始文件和结果，不覆盖历史。

若不能证明或检查某项环境假设，必须拒绝认证或明确限制支持平台。

---

## 5. 检测实验设计

### 5.1 H0 / H1 数据

H0：
\[
\mathbf y=\mathbf w.
\]

H1：
\[
\mathbf y=g\mathbf P_k\mathbf X\mathbf m+\mathbf w.
\]

H1 生成时使用真实的分段保持 QPSK 状态，但分段边界、状态数量和保持时间由生成器随机产生。接收机始终只得到 y、x 和 QPSK 字母表，不得到真实分段信息。

至少覆盖：
- 多种均匀保持时间；
- 非等长和随机保持时间；
- 不同实际状态变化次数；
- 相邻控制段状态偶然相同；
- samplewise 独立 QPSK 作为最一般压力测试。

不固定 16 段或 20 点，不向接收机传入真实 S 或 segmentation。

时延应在全部合法窗口中均匀抽取作为 fully blind 主实验，不能仅用窄 range prior。

主增益模型使用随机公共相位的复增益。噪声和目标记录使用独立、预注册的 seeds。

### 5.2 检测基线

至少比较：

1. **Conventional LFM matched filter**：假设未调制 LFM，未知复增益和时延；
2. **Sliding-window energy detector**：不利用已知相位调制结构的非相干能量基线；
3. **Oracle phase-aware matched filter**：知道真实 QPSK 状态序列，但仍不知道目标时延，作为性能上界；
4. **Proposed GLRT**：未知目标存在性、时延、复增益和 QPSK 序列；
5. **Full-window Exact GLRT**：作为 B1 计算加速的精确参考；
6. **B1-pruned Exact GLRT**：验证计算收益，不改变 GLRT 统计量。

每个检测器都独立标定阈值，确保相同目标 P_FA 后再比较 P_D。

### 5.3 核心指标

检测：
- P_D；
- P_FA；
- P_Miss；
- 固定 P_FA 下的检测 SNR 门限；
- P_FA / P_D 置信区间。

检测后的估计：
- 时延命中率和 delay MAE；
- gauge-aligned symbol SER / accuracy；
- 整帧 QPSK 序列完全恢复率；
- 可观测相位状态转移位置的 precision / recall / F1；
- 联合成功概率：目标被正确检测且时延、状态序列均满足预定义正确条件。

必须同时报告条件恢复率和无条件联合成功率，避免只在容易检测的记录上报告高恢复率。

### 5.4 样本量与阈值

P_FA 的置信区间精度决定 H0 样本量。若目标 P_FA 为 10^-3，需要足够多的独立 H0 记录；不能用几十条记录宣称低虚警率。

先用 validation/calibration H0 确定阈值，再用独立 H0 test 验证实际 P_FA。H1 的 SNR 网格和状态生成配置也必须在正式测试前冻结。

---

## 6. 当前执行阶段

### Stage R1.4：数值环境契约闭合

由 Qoder 执行。只修复 R1.3 的运行时环境假设、误差报告和历史 benchmark 记账问题，不重新设计 R1.3。

### Stage R2：全文文献审查

由 ChatGPT 独立执行，不交给 Qoder 做文献结论。重点检索：
- composite hypothesis / GLRT detection with unknown discrete modulation；
- noncoherent radar detection；
- phase-coded / phase-modulated LFM radar echo detection；
- unknown code sequence / nuisance discrete sequence detection；
- maximum over correlated matched-filter banks 的虚警门限；
- RIS / metasurface modulated radar and backscatter detection；
- unknown change-point / piecewise-constant sequence estimation。

必须逐篇比较假设、似然、检测统计量、算法、复杂度和实验条件，明确已有方法能否直接解决当前问题。

### Stage 4A：GLRT 数学推导与参考实现

由 Qoder 执行：
- 推导并测试已知 σ² GLRT；
- 推导并测试未知 σ² GLRT；
- 实现基于 R1.4 精确 profile-ML 的检测统计量接口；
- 建立 H0 noise-only 与 H1 piecewise-QPSK record 生成器；
- 在小尺寸记录上用 Fraction / 穷举建立独立 oracle；
- 比较 matched filter、energy detector、oracle detector 和 proposed GLRT 的统计量；
- 暂不启动大规模 Pd-Pfa campaign。

### Stage 4B：独立检测实验

Stage 4A 和 R2 完成审查后，冻结协议、SNR、P_FA、seed 和输入哈希，再开展正式检测实验。

### Stage 5：复杂度、鲁棒性和公平对照

- 完成 M=320、N=3200、samplewise B=320 的完整 R1.4 benchmark；
- 测量 H0 和 H1 下的 GLRT 计算成本；
- 评估 B1 对噪声记录的剪枝效率；
- 比较完整扫描和 B1；
- 若需要，评估未知分段保持时间的模型失配；
- 复杂环境扩展（Doppler、杂波、多径）暂不作为当前主模型的认证结论。

### Stage 6：SPL Go / No-Go

只有检测性能、虚警率、全局最优认证、计算成本和文献边界都通过独立审查，才进入正式论文写作。

---

## 7. 论文贡献与表述边界

当前建议的贡献组织：

1. **非合作检测模型**：建立未知目标存在性、未知时延、未知复增益和未知 QPSK 状态序列下的 RIS-modulated LFM 回波检测模型。
2. **精确 GLRT 接收机**：推导完整记录 GLRT，解析消去未知复增益，并对未知离散 QPSK 序列执行精确 Profile-ML。
3. **可认证搜索**：结合 Exact QPSK Phase Sweep 和安全窗口上界，在保持全局 ML 解的前提下减少精确内层求解。
4. **低 SNR 验证**：与传统 LFM 脉冲压缩、非相干能量检测和 Oracle 对照，评价目标发现、时延恢复及状态序列恢复。

不要声称首次提出一般 QPSK phase sweep、三角不等式或通用 branch-and-bound。贡献必须落在当前非合作检测问题的统计建模、精确接收机组合、可验证实现和低 SNR 证据上。

---

## 8. 代码与结果保护

- 所有工作只在 research/joint-w-m-optimization 分支；
- 不修改 main、TAES 分支、PR #1 或 research/expp-i-ii-window-search；
- 不修改 TAES 稿件、TAES 数据、TAES checkpoint 或 TAES 图表；
- 不覆盖 Stage 1–3A、R1、R1.1、R1.2、R1.3 的历史代码、报告和 benchmark；
- R1.4 和 Stage 4 新代码放独立目录；
- 每个实验冻结 seed manifest、代码 SHA、输入哈希；
- 保存所有失败、超时、UNRESOLVED、虚警和检测失败记录；
- 不根据 test 结果调整阈值或算法参数；
- 不复用 TAES 的 2400 条测试记录；
- Qoder 不负责外部文献结论，文献审查由 ChatGPT 独立完成。

## 9. 当前停止条件

当前只允许：
1. R1.4 数值环境契约闭合；
2. Stage 4A GLRT 数学推导、参考实现和小规模独立测试。

在作者与 ChatGPT Review 前，不启动正式大规模 Pd-Pfa campaign，不修改 TAES，不撰写投稿版论文。

最终目标不是展示一个优化器的速度，而是证明：

**在非合作超表面目标破坏传统 LFM 脉冲压缩的情况下，雷达能够从完整低 SNR 接收记录中可靠判断目标是否存在，并在检测成功后恢复目标时延和 QPSK 相位状态。**
