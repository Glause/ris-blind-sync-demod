# Codex 执行任务：SPL Stage 3B — Exact Profile-ML、Phase Sweep 与 B1 数值安全

目标分支：research/joint-w-m-optimization

开始前同步远端并确认 HEAD。完整阅读：
- research/joint_w_m_optimization/SPL_RESEARCH_PLAN.md（尤其顶部的 2026-11-17 执行修订）
- research/joint_w_m_optimization/PROPOSAL.md
- research/joint_w_m_optimization/STAGE1_REPORT.md
- research/joint_w_m_optimization/STAGE2_ORACLE_REPORT.md
- research/joint_w_m_optimization/STAGE3A_REPORT.md
- exact_ml.py、phase_sweep.py、profile_likelihood.py、multihypothesis.py、model.py、segmentation.py 及相关测试。

本任务文件落实 SPL_RESEARCH_PLAN.md 的 Stage 3B。若旧文档与顶部执行修订冲突，以顶部执行修订为准。

## 一、研究定位与边界

SPL 独立推进 Exact Profile-ML + Exact QPSK Phase Sweep + B1 Safe Branch-and-Bound。TAES 不实施 B1。两条线不得合并研究主线、共享实验数据或复制结果表/图/结论；只允许借鉴经过核验的数学推导。

SPL 主模型为 y=g P_k X S b+w，其中 S 是已知、可配置的分段展开矩阵；段数 B、每段采样长度、非等长段和短尾段均可变，不得固定 16 段。另做 S=I_M、B=M 的 samplewise 泛化实验。不得将未知分段边界估计写成已完成方法。

本轮不把 Joint W-m MM、软窗口矩阵优化或 EXPP-MM 重新设为主线。Stage 1-3A 结果只读保留，不覆盖、不重跑完整 108-cell campaign。

## 二、Stage 3B-C1：代码与代数审计

逐项核对完整记录模型、P_k、X、S 的维度和共轭转置方向。定义 c_k=S^H X^H P_k^H y、E_x=||x||^2。证明在 S 列支撑互不相交且完整覆盖采样点、QPSK 单位模的条件下，b^H S^H X^H X S b=E_x。复增益与正实增益必须分开推导。

Profile likelihood 必须从完整记录似然推导，明确 ||y||^2 是跨 k 的常数，不能只从窗口内残差推导。复增益下 g_hat=b^H c_k/E_x、J_k=|b^H c_k|^2/E_x；正实增益下 J_k_plus=[Re(b^H c_k)]_+^2/E_x。

审计当前 Phase Sweep 对所有退化情形的处理：零分量、重复事件、退化区间、端点、并列最大值、确定性 tie-break、公共 QPSK 旋转等价。小尺寸 B=1..8 必须与 4^B 穷举逐实例一致。

## 三、Stage 3B-C2：B1 数学与浮点安全

实数精确算术下验证：

    U1(k) = (sum_r |c[k,r]|)^2 / E_x >= J_k_star.

证明按 U1 降序访问、维护由可行 QPSK 序列计算得到的 incumbent，并在剩余上界严格低于 incumbent 时停止，返回与完整扫描相同的全局 ML 最优值。明确并列最优和最小 k tie-break 的处理。

必须严格区分实数域上界证明与浮点实现安全。不得仅凭经验 epsilon、一次 nextafter 或普通 float64 比较宣称形式化安全。

优先实现可审计的向外上界包络 U_upper 和 incumbent 可行目标的向下包络 J_lower，剪枝仅在 max_remaining U_upper < J_lower 时进行。分析相关计算、复数模、累加、平方、除法的误差来源；覆盖 dtype、B、M、L、E_x 和累加顺序。若无法提供可信的浮点认证，必须明确降级为 empirically conservative pruning，并停止使用 strict floating-point safe 的表述。

对小尺寸用高精度或穷举 oracle 检查每一次剪枝决定；大尺寸对普通 float64、保守包络和高精度审计作对照。任何误剪、结果不一致或安全证明缺口都必须保留并报告，不得调 margin 直到测试看起来通过。

**针对 Stage 3A 现有实现的额外审计要求：**

1. 核对 `STAGE3A_REPORT.md` §4.4 中“按 B1 上界升序处理窗口”的表述。当前 `bound_driven_full_prune` 的代码使用 `np.argsort(-upper)`，即按上界降序处理；以实际代码和数学证明为准，在 Stage 3B 审计报告中记录该文档不一致，不覆盖冻结的 Stage 3A 报告。
2. 当前实现先计算全部窗口的 `fast_block_correlations`，再计算 B1、排序并减少精确求解次数。必须把全窗口相关构造成本计入，不得把“只精确求解少量窗口”描述成“只计算少量窗口”。
3. 当前普通 float64 的 `upper[k] <= best_value` 停止条件尚未提供浮点认证。不得直接沿用为严格安全条件；按本节要求实现/验证 `U_upper` 与 `J_lower`，并用严格不等式剪枝。

## 四、Stage 3B-C3：Samplewise 泛化（最高优先级）

设置 S=I_M、B=M、m in Q^M，不引入分段先验。测试 M=160、320；多个 N/M 与 L=N-M+1；预注册低、中、高 SNR；复增益与正实增益分开。

比较 Full-window Exact-ML + Exact Phase Sweep、B1 Safe Branch-and-Bound；必要时小尺寸 4^M 穷举 oracle。逐记录核对最优 k、profile score、gain、QPSK 序列（复增益下按公共旋转等价）、精确求解窗口数、剪枝数、相关时间、Phase Sweep 时间、排序时间、总时间和峰值内存。

正实增益的内层优化是 O(M) 闭式解，B1 的排序/上界成本可能抵消收益，不预设其加速。samplewise B=M 若剪枝效率退化，必须如实报告；不得沿用分段 B=16 的 1/2881 或加速比。

## 五、Stage 3B-C4：一般分段模型补充

先审查 Stage 3A 已有 B=8,12,14,16,32、非等长和短尾段的覆盖。只补真正缺失的配置，不为增加表格重复实验。可覆盖 M=160/320/640、不同 N/M、段长分布和预注册 SNR。所有配置和 seeds 必须在查看新结果前冻结。

## 六、复杂度、性能与论文边界

分别报告相关构造/全部上界计算、排序、Phase Sweep 调用次数、标量 Phase Sweep 理论复杂度、当前向量化实现复杂度、总运行时间和内存。不能把标量 O(B log B) 直接当作当前批量实现复杂度；检查是否存在 O(B^2) 广播或事件处理。

B1 不减少所有窗口的相关计算。论文贡献不能写成首次提出未知相位 QPSK 检测或三角不等式；重点是完整记录 RIS-LFM 联合时延/离散调制 profile-ML 接收机及可证明的安全剪枝。

## 七、实验协议、保护与停止

先完成正确性门槛和 validation profiling，再冻结配置、seed manifest、代码 SHA、输入 hash。审计所有历史 seeds，不得把 Stage 3A 或历史 test seeds 重新称为未见确认集。正式 test 不得用于选择参数、浮点 margin、候选顺序或剪枝规则。

新增结果放入独立 Stage 3B 目录；保留全部失败、超时、零剪枝和不一致样本。不得覆盖 Stage 1-3A 的代码、报告、JSONL、图表或结果。

只允许提交到 research/joint-w-m-optimization。不得修改 TAES、main 或 research/expp-i-ii-window-search；不得 force-push、merge 或重写历史。

交付 STAGE3B_IMPLEMENTATION_AUDIT.md、STAGE3B_NUMERICAL_SAFETY_REPORT.md、STAGE3B_SAMPLEWISE_REPORT.md、冻结协议与 seed manifest、测试和逐记录结果、复杂度/运行时间表、图表及 SPL 投稿成熟度评估。完成 Stage 3B 后停止，等待作者 Review；不要自行写最终投稿稿件或投稿。