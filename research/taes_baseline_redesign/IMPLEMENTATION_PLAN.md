# TAES 独立基线：更新实施计划

更新：2026-11-17。基线：`6cd8bc6fa6e13aa5d3d4eab35aaa25b717379746`。本轮完整执行协议见 [FINAL_EXPERIMENT_CAMPAIGN.md](FINAL_EXPERIMENT_CAMPAIGN.md)。

## 活动比较矩阵

| 方法 | 定位 |
|---|---|
| Proposed Mathematical Receiver | 当前锁定的端到端数学接收机 |
| Joint Discrete GA | 联合整数时延与逐采样四态序列的通用随机优化基线 |
| Full-delay AM-DP | 完整时延扫描；固定增益条件下 DP 精确，联合交替不保证全局最优 |
| Full-delay EXPP-I | 完整时延扫描控制，用于隔离局部候选搜索的影响 |
| SciPy-TrustConstr-EXPP | 固定候选窗口内的通用连续优化器对照，不是端到端盲同步算法 |
| cyipopt/IPOPT（可选） | 若环境可用，作为第二套稀疏 NLP 求解器敏感性对照 |
| MF / STCI / STCI+LS | 传统同步参照 |
| Proposed + CNN | 学习增强，单列训练和推理成本 |
| Oracle Window | 真实时延诊断，不是可实现盲接收机或严格准确率上界 |

HMO 已从活动基线和后续任务移除。HMO 映射、原始论文和历史审查保留为档案，不删除、不继续复现。COA 不加入活动矩阵。

## Python 通用求解器决策

MATLAB `fmincon` 环境阻塞，活动实现改为 Python。主求解器为 SciPy `trust-constr`，使用稀疏 `LinearConstraint`、解析梯度和精确稀疏 Hessian；同一固定窗口、同一 QPSK 凸包、同一 EXPP 惩罚目标和同伦路径。由于后期目标非凸，结果是局部数值解，不作全局最优声明。

`cyipopt` / IPOPT 仅在运行环境可用且通过相同正确性测试时加入；不可用不阻塞 SciPy 主路线。SLSQP 只作小尺寸交叉检查，除非 M=320 profiling 证明适用。CVXPY 不作为后期非凸惩罚目标的直接替代。

原 MATLAB FMINCON 代码和 `FMINCON_A2_REPORT.md` 保留为历史研究记录，不再作为本轮活动执行入口。

## 已完成的工作

- A1：统一全记录离散目标、小尺寸完整枚举、固定增益四状态 DP、AM-DP、联合离散 GA、小尺寸时延扫描、EXPP-I 只读适配和计时接口。
- 原生 MATLAB FMINCON：实现和 Python 代数镜像已提交，但真实 MATLAB 执行 BLOCKED；不能将其视为通过的求解器实验。
- ScanConfig 已按 AMConfig / EXPPConfig 做类型检查。
- 以上实现正确性证据见 `reports/STAGE_A1_REPORT.md` 和 `reports/FMINCON_A2_REPORT.md`。这些不是正式 SNR 性能实验。

## 本轮完整实验周期

按 [FINAL_EXPERIMENT_CAMPAIGN.md](FINAL_EXPERIMENT_CAMPAIGN.md) 执行，不再把本轮停在 A2 后等待另行授权。顺序为：

1. 实现并验证 SciPy trust-constr；可选验证 cyipopt；完善全尺寸 GA、AM-DP、EXPP-I 和统一记录接口。
2. 在验证集 profiling，锁定各方法超参数、计算预算、优化器 seeds 和昂贵全扫描基线的执行范围。
3. 扫描全部历史 manifests/日志，审计 seed；冻结新测试 seed 列表、代码和配置哈希。
4. 在六个 SNR、配对正实/随机常相位条件下完成独立基线比较。
5. 完成预注册的 delay update、candidate score、penalty、Top-K、search radius、outer rounds 等机制消融。
6. 完成 CNN 三训练初始化、phase augmentation、Oracle Window、candidate recall/failure decomposition、定性图和运行时间/内存评估。
7. 完成 paired/cluster bootstrap、预算与失败记录审计，交付完整结果报告。

若全时延 AM-DP、全时延 EXPP-I 或 trust-constr 的全量成本过高，必须先依据 validation profiling，在打开新测试结果前锁定分层子集和样本数；不得把子集结果伪装成全量结果，也不得把被预算截断的扫描称为完整扫描。

## 保护规则

所有新代码、配置、seed 列表、数据和输出集中在 `research/taes_baseline_redesign/` 与新的独立 `results/taes_baseline_redesign_campaign_<locked_id>/`。不得覆盖旧 results、checkpoints、论文 PDF 或图像。

已观察过的测试 seeds 不得再次称为未见确认集。新测试 seeds 必须在测试生成前完成历史审计、提交并冻结。超参数只由验证集选择；测试集只运行一次冻结配置。

main、`research/expp-i-ii-window-search`、`research/joint-w-m-optimization` 不得修改；PR #1 保持 Open、Draft、未合并。任何数学、数据隔离、配置哈希或保护检查失败时立即停止并报告。

## 论文更新门槛

完整实验和统计审查通过前，不修改论文主表、摘要、结论或性能主张。所有独立基线结果、机制消融、CNN 泛化、Oracle 诊断和资源评估交付后，由作者审查，再决定如何重构 Experiments。
