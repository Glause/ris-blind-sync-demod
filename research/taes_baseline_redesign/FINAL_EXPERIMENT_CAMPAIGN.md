# TAES 最终独立基线与完整实验周期

日期：2026-11-17。计划基线：`6cd8bc6fa6e13aa5d3d4eab35aaa25b717379746`。

状态：本轮完整实验计划，尚未执行。目标是在一个受控周期内完成求解器实现、正确性验证、验证集配置锁定、新测试集确认、独立基线比较、机制消融、CNN 泛化、诊断及资源评估。任何阶段未通过门槛时，必须保留阻塞状态，不得用未验证结果填补。

## 1. 研究决策

- HMO 不属于当前活动基线。它是作者自己的另一篇论文方法；已有映射、原文 PDF 和历史审查保留为档案，不继续复现、不跑新性能实验。
- MATLAB `fmincon` 不作为执行依赖。其 MATLAB 源码和 BLOCKED 报告保留为历史记录；活动通用连续求解器改为 Python 求解库。
- 主 Python 求解器：SciPy `scipy.optimize.minimize(method="trust-constr")`，命名为 **SciPy-TrustConstr-EXPP**。它是固定候选窗口内的通用连续优化器控制，不是独立端到端盲同步算法。
- 可选第二求解器：若环境中可安装并通过正确性验证，则加入 `cyipopt` / IPOPT；不作为主实验必需依赖。SLSQP 仅用于小尺寸交叉检查，除非 M=320 profiling 证明可行，否则不作为全尺寸主结果。不得把 CVXPY 当作完整替代，因为正的极点促进惩罚会令后期目标非凸，普通 DCP 求解路径不适用。
- 活动比较矩阵：Proposed Mathematical Receiver、Joint Discrete GA、Full-delay AM-DP、Full-delay EXPP-I、SciPy-TrustConstr-EXPP（固定窗口求解器对照）、MF、STCI-only、STCI+LS、Proposed+CNN。Oracle Window 单独诊断，不作为可实现盲接收机。
- 不预设 Proposed 获胜。结果可以支持、限制或否定当前性能优势主张。

## 2. Python 通用求解器设计

### 2.1 SciPy trust-constr

固定候选窗口、复增益和惩罚系数时，严格求解当前 EXPP 连续子问题：

[
F(m;g,\lambda)=\tfrac12\|y_k-gXm\|_2^2+
\tfrac{\alpha}{2}\|Dm\|_2^2-
\tfrac{\lambda}{2}\|m\|_2^2,
\quad m\in\mathcal D^M.
]

令 (m=u+jv)，实变量 (z=[u;v])。沿用当前 4M 条稀疏线性不等式菱形约束，不得替换成圆或方形。

使用 SciPy `LinearConstraint` 表示稀疏约束矩阵，提供解析梯度及精确稀疏 Hessian。对当前二次子问题，令

[
H=|g|^2\operatorname{diag}(|x|^2)+\alpha D^TD-\lambda I,
\qquad H_{\mathbb R}=\operatorname{blkdiag}(H,H).
]

必须通过有限差分及独立矩阵表达验证目标、梯度、Hessian 和约束。后期同伦目标可能非凸；trust-constr 只提供局部数值解，不作全局最优声明。保存 success/status、optimality、constraint violation、nfev/njev/nhev、CG 迭代、时间和最终目标。

SciPy 官方接口支持 trust-constr 的稀疏约束 Jacobian、线性约束及 Hessian/Hessian-vector 产品；实现时按实际安装版本核对 API，不照搬未经验证的默认参数。

### 2.2 cyipopt 可选

若当前 conda 环境已有可用 Ipopt 库，或可在不破坏环境的情况下安装，则以相同目标、梯度、稀疏 Jacobian/Hessian 和相同初值进行对照。必须记录 Ipopt 与 cyipopt 版本、线性求解器、退出状态和稀疏结构。若环境不可用，记录为 optional unavailable，不阻塞 SciPy 主路线，也不伪造结果。

### 2.3 严格配对

SciPy-TrustConstr-EXPP 与原 LS-EXPP-I 必须使用同一候选窗口、同一原始初始调制向量、同一初始复增益、同一数值 lambda 路径、同一 alpha、同一外层增益更新、同一硬量化和最终精确增益重拟合。路径准备成本单独记录并计入总成本；不得免费调用 Proposed 结果作为初值。非凸阶段的局部收敛、不同退出状态和不可行输出全部如实保留。

该实验只比较内层连续求解器，不得把它写成独立端到端盲同步基线。主比较中的 GA/AM-DP 才提供独立求解器证据。

## 3. 正式数据与隔离协议

### 3.1 数据规模

目标协议为六个 SNR：(-4,-2,0,2,4,6) dB；每个 SNR 200 个独立 record seed。正实增益和均匀随机常相位增益成对生成，共 1200 个底层记录、2400 个条件观测。

随机相位条件只旋转干净脉冲，不改变 range、RIS 序列、噪声实现；相位由独立 SeedSequence 规则产生，并在各 SNR 间按协议配对。不得改仿真器默认模型来迎合某个求解器。

### 3.2 seed 审计

在生成任何新测试数组前，扫描仓库全部历史协议、manifest、运行日志和结果元数据，识别已使用的训练、验证、测试及诊断 seeds。已观察过的 9999–10198、120000–120049、130000–130199 及其他历史 seeds 不得再称为新的未见确认集。

新测试 seed 列表必须在查看新测试结果之前生成、审计、提交并冻结。不得尝试多个 seed 区间后挑选结果较好的区间。若找不到合适的连续区间，可使用一次性生成的固定 seed 列表并提交其哈希。

### 3.3 训练与验证

- 训练数据和已有 CNN checkpoints 不得被测试数据覆盖。
- 已有三组 positive-only 和三组 phase-augmented CNN checkpoints 在完整性核验通过后复用；记录每个 checkpoint 哈希。
- 现有 validation seeds 可用于新基线的超参数和预算选择，但测试 seed 绝不参与选择。
- 若发现训练/验证划分或 checkpoint provenance 不满足原协议，先报告并修复训练流程；不能直接把旧 checkpoint 当作已验证模型。

## 4. 活动基线与正式比较

### 4.1 核心端到端比较

| 方法 | 角色 | 数据范围 |
|---|---|---|
| Proposed Mathematical Receiver | 当前锁定的完整盲接收机 | 全部正式测试记录 |
| Joint Discrete GA | 联合整数时延与逐采样四态序列的通用随机优化 | 全部正式测试记录；optimizer seeds 0–4 全部报告 |
| Full-delay AM-DP | 全合法时延扫描；固定增益下四状态 DP 精确，增益与序列有限交替 | 先在验证集 profiling；通过可行性门槛后全测，否则使用预先固定的分层子集并明确标记 |
| Full-delay EXPP-I | 全合法时延扫描，内层使用原 EXPP-I | 先在验证集 profiling；完整扫描或预先固定分层子集，记录 coverage 和预算 |
| MF | 未调制匹配滤波时延估计 + 固定直接切片 | 全部正式测试记录 |
| STCI-only | STCI 时延 + 固定直接切片 | 全部正式测试记录 |
| STCI+LS | STCI 时延 + 相同 LS-EXPP-I 调制恢复 | 全部正式测试记录 |
| Proposed+CNN | 数学接收机 + CNN 时延修正 + 同一物理解调器 | 全部正式测试记录；三个训练初始化分别报告 |

GA 和 AM-DP 的优化器随机种子 0–4 全部保留，不按每条测试记录选最好一次。报告每条记录的跨优化器 seed 均值及 seed 间波动；信号记录 bootstrap 与优化器 seed 波动分开处理。暖启动仅允许观测量构造的可行初始个体，不得调用 Proposed 输出作为免费初始解。

Full-delay 方法必须说明是否真正完成全部 (L=N-M+1) 个合法时延。若预算截断，报告实际访问数、coverage、未完成原因和 incumbent；不得仍标作完整扫描结果。

### 4.2 固定窗口通用求解器对照

在预先固定的分层验证/测试子集上，从共同 fast-screening 规则获得相同候选窗口。比较：
- 原 LS-EXPP-I；
- SciPy-TrustConstr-EXPP；
- 若可用，cyipopt/IPOPT。

三者同初值、同数值 lambda 路径和同复增益更新公式。该组报告连续目标、量化后离散目标、约束违反、退出状态、nfev/njev/nhev、时间和内存。它是 inner-solver ablation，不进入端到端盲同步主表。

### 4.3 Oracle Window

真实时延仅在独立诊断组提供，用来隔离窗口已对齐时的调制恢复误差。不得把它称为严格准确率上界，也不得把它与盲同步算法混排。

## 5. 全部机制消融

在验证集锁定参数后，对新测试集运行以下预先指定的消融；所有变体共享相同底层信号数组：

1. **Delay update**：历史 native delay iteration 与 exact gated argmax。
2. **Candidate score**：raw correlation、stabilized profile、full-record regularized profile、hard-quantized exact-gain profile。
3. **Modulation penalty**：homotopy、none、fixed-terminal。
4. **Candidate count**：Top-1、Top-4、Top-8、Top-17。
5. **Search radius**：H=2、4、8、16。
6. **Outer refinement rounds**：1、2、3。
7. **Candidate recall/failure decomposition**：local generation、fast screening、final ranking 的逐阶段 recall、hit 和失败数量。
8. **SciPy solver choice**：LS-EXPP-I 与 trust-constr 的同窗口同初值对照；可选 Ipopt 另列。

一次只改变一个因素，除非某个组合在原协议中已明确预注册。不得根据新测试结果再新增变体或选择最有利配置。alpha=6 和论文锁定主方法参数保持不变，不把测试集用作 alpha sweep。

## 6. CNN 实验

1. Positive-only 与 phase-augmented 两种训练家族都在两种增益测试条件下评估。
2. 每个家族的三个训练初始化分别报告，不能把三个网络当成三倍独立测试样本。
3. 报告 Mathematical、CNN corrected 以及 shared-hit 条件准确率。
4. CNN 只预测有界 delay residual；修正后重新调用相同物理解调器。
5. 不允许 test-time family switching、SNR gate 或测试集 checkpoint 选择。
6. 训练时间、推理时间、特征构建、重新解调分别记录；CNN 训练成本不得隐藏在数学接收机耗时中。

## 7. 预算、统计与资源评估

### 7.1 验证集预算锁定

先在 validation 上做小规模 profiling，测出 Proposed 的 per-record 时间分布及各基线工作量。之后锁定低/中/高预算档，优先以 Proposed validation median runtime 的固定倍数定义；所有预算、停止边界、初始化、重启数、GA population/generation、AM-DP starts/iterations、SciPy/IPOPT tolerances 均写入配置并提交哈希。

同时报告自然完成时间与同等墙钟预算下的精度—时间曲线。完整时延扫描被截断时必须报告 coverage，不能只报告 incumbent 的精度而隐去未访问窗口。

### 7.2 评价指标

主表统一报告：
- Delay MAE；
- Exact-delay Hit；
- 四状态公共 QPSK 旋转对齐后的 modulation accuracy；
- own-hit conditional accuracy 及分母；
- common-hit conditional accuracy 及分母；
- 共同原始离散 full-record objective；
- runtime、峰值内存、预算消耗和 scan coverage。

目标值、真值准确率和计算效率分别解释；不能用其中一个替代另两个。

### 7.3 不确定性

- 每个 SNR 使用 paired-record bootstrap。
- pooled 结果按 record seed 跨六个 SNR 做 cluster bootstrap。
- 10000 次 bootstrap，随机种子 1729，保持与既有协议一致。
- GA/AM-DP optimizer seeds 在 record 内聚合或分层报告，不能作为额外独立 signal records。
- co-primary endpoint 预先指定为 delay hit 和 modulation accuracy；MAE 为关键次级指标。对预先指定的 Proposed vs GA、Proposed vs AM-DP 比较执行预定的多重比较控制；其他对照标注为消融或描述性分析。

### 7.4 定性与失败分析

- 从验证集预先选择一条说明性记录，规则和 record ID 在测试前冻结；不按测试结果挑成功样本。
- 重新生成相位恢复、窗口对齐图，保留 true/recovered phase、true/estimated window。
- 对 GA、AM-DP 和 Proposed 记录失败案例；不隐藏其他算法更好或本文失败的样本。

## 8. 计算可行性与分层执行规则

Full-delay AM-DP、Full-delay EXPP-I 和 trust-constr 的成本可能显著高于 Proposed。先在 validation 上进行完整 profiling。若全量 2400 条条件观测不可行：
- 在打开测试集前确定固定分层子集，按 SNR 和 gain phase 均衡抽取；
- 该子集 seed 列表及哈希预先提交；
- 只在该子集上报告昂贵基线，清楚标明 n；
- 其他可行方法仍在完整测试集上评估；
- 不把子集结果与全量结果混成同一表格，也不把预算截断方法标为完整全域求解。

该规则不是事后挑样本，而是由 validation profiling 决定的预先计算可行性门槛。

## 9. 结果与文件保护

所有新代码、配置、seed 列表、数据 archive、逐记录输出、checkpoint 清单、日志和图表放入独立目录，例如：

`research/taes_baseline_redesign/` 与 `results/taes_baseline_redesign_campaign_<locked_id>/`。

必须保留：
- Git commit SHA、dirty status；
- Python/NumPy/SciPy/可选 cyipopt/IPOPT 版本；
- CPU 型号、线程数、BLAS 信息；
- 数据与 checkpoint 哈希；
- solver config/hash、随机状态；
- 每条记录每种方法的 delay、hard sequence、gain、objective、status、runtime、work counts；
- 所有失败、超时和未完成 scan；
- bootstrap 脚本、统计输出、绘图源代码和最终图表。

不覆盖旧 results、旧 checkpoints、论文 PDF 或既有图像。

## 10. 论文更新门槛

本轮所有实验完成并经过人工审查前，不修改论文主结果、摘要、引言结论或性能主张。实验结束后再将结果分为：
- 独立端到端比较；
- 固定窗口求解器消融；
- 搜索/评分机制消融；
- CNN 泛化与训练稳定性；
- Oracle 诊断；
- 复杂度与运行时间。

任何基线更优、方法失败或预算不足都必须如实保留。最终论文结论由结果决定，而不是由计划预设。

## 11. 执行停止条件

这是一个完整实验周期，不再在 A2 后自动停下来等待用户另行授权；但每个门槛必须通过后才能进入下一步：
1. Python solver 数学和单元测试通过；
2. full-size validation profiling 与预算锁定完成；
3. 新测试 seed、配置、代码哈希冻结；
4. 正式测试和所有预注册消融完成；
5. 统计、资源和保护审计通过；
6. 交付完整报告，等待作者审查后再改论文。

任何数学正确性失败、测试泄漏、配置漂移、结果文件覆盖或环境不可复现，都必须停止并报告，不得跳过门槛。
