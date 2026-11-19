# Codex 执行任务：TAES 的 Exact-ML 有限诊断（明确不做 B1）

目标分支：refactor/taes-paper-and-cleanup

开始前必须同步远端并确认当前 HEAD。完整阅读：
- research/taes_baseline_redesign/WM_TRANSFER_REVIEW.md
- research/TAES_FINAL_REVIEW_PLAN.md
- reports/taes_final_review/FINAL_REVIEW_REPORT.md
- reports/taes_final_review/IMPLEMENTATION_AUDIT_FINAL.md
- research/repo_cleanup/REPOSITORY_CLEANUP_AUDIT.md

本任务文件优先于仓库中任何旧的 TAES Codex task。若旧文件要求 blockwise control、B1 或全规模 Exact-ML，均以本文件和 WM_TRANSFER_REVIEW.md 为准。

## 一、研究决策（不可更改）

TAES 不实现 B1 Safe Branch-and-Bound。不得实现 B1/B2/B3/B4 上界、排序剪枝、早停或任何 branch-and-bound 变体；不得把 B1 纳入 Proposed、baseline、ablation 或论文附录。若 Exact-ML profiling 显示成本过高，也必须停止并报告，不得自行补做 B1。

TAES 继续保持原有 samplewise 物理模型：

    y = g P_k X m + w,    m in Q^M,    Q={1,j,-1,-j}.

不得引入 S、固定 B、固定 16 段、已知分段边界或 blockwise oracle control。不得修改仿真器、数据生成过程、默认 solver、TAES_FINAL_PRESET、A2_FINAL_PRESET、冻结实验数据、checkpoint、论文 PDF 或现有 campaign。

## 二、本轮唯一允许的研究范围

只研究 Full-window Exact Profile-ML 是否值得作为独立诊断参考。它是 alpha=0 的未正则化离散 ML；TAES Proposed 是 alpha=6 的正则化 LS-EXPP-I。两者目标不同。不得把 Exact-ML 说成 Proposed 的全局最优解、同目标求解器或 Proposed 的严格性能上界。

完整记录推导必须从

    y = g P_k X m + w

出发。定义 y_k=P_k^H y、c_k=X^H P_k^H y、E_x=||x||^2。对固定 k,m，

    g_hat = m^H c_k / E_x,
    J_k(m) = |m^H c_k|^2 / E_x.

正实增益 g>=0 单独处理：

    g_hat_plus = [Re(m^H c_k)]_+ / E_x,
    J_k_plus(m) = [Re(m^H c_k)]_+^2 / E_x.

核对 X、P_k 的维度、共轭转置方向、完整记录常数项和窗口外噪声。不能对已经截取的 y_k 再应用 P_k^H。

## 三、分阶段执行

### Stage A：小尺寸数学正确性

1. 新增隔离的 Exact-ML 诊断模块，不改生产 solver。
2. 复增益 Exact QPSK Phase Sweep 在 M=1..8 与 4^M 穷举逐实例比较。
3. 正实增益闭式解在 M=1..8 与 4^M 穷举逐实例比较。
4. 覆盖零相关分量、重复事件、退化区间、并列最优、确定性 tie-break 和复增益下公共 QPSK 旋转等价。
5. 测试必须覆盖 profile score、最优序列、gain 和 delay 排序；失败即停止。

### Stage B：仅 validation 的全窗口 profiling

只有 Stage A 全部通过才可进入。使用仓库中明确属于 validation 的数据；先审计 seed 与历史数据的重叠，不得使用已观察 test 记录来选择配置。

至少检查 M=160、320，复增益和正实增益分开，遍历所有 L=N-M+1 个合法窗口。只运行无剪枝 Full-window Exact-ML + Exact Phase Sweep，不实现 B1。

分别记录相关向量构造、逐窗口 phase sweep、完整扫描和峰值内存；给出 wall-clock、P50/P95、实际 phase-sweep 次数（应等于扫描窗口数）及机器/软件环境。和 Proposed、Full-delay EXPP-I 的时间只能作描述性比较，并明确目标函数不同。

若数据生成器当前不能产生 M=160 而不修改冻结仿真器，则不要改仿真器；说明限制，并仅使用已有合法 validation 配置。

### Stage C：停止并等待作者 Review

完成 Stage A/B 后立即停止。不要自行生成新 test seeds，不要开展正式 held-out campaign，不要修改论文正文。向作者提交继续/终止建议；若认为需要正式测试，另交方案等待批准。

## 四、交付物

所有新文件仅放在 research/taes_baseline_redesign/ 和 reports/taes_exact_ml_diagnostic/。提交：

- 公式与现有 TAES 实现的逐项审计；
- M=1..8 穷举一致性测试及日志；
- validation profiling 协议、逐记录输出和汇总；
- 相关计算、Phase Sweep、总运行时间和内存拆分；
- 对 Exact-ML 是否值得保留的结论；
- 明确声明未实现 B1、未改 Proposed、未改数据和既有结果。

## 五、分支保护

只允许提交到 refactor/taes-paper-and-cleanup。不得修改 main、research/expp-i-ii-window-search 或 research/joint-w-m-optimization。不得 force-push、merge PR #1 或重写 Git 历史。按小阶段提交；若发现分支状态与预期不符，先报告，不要覆盖。

完成后停止，等待作者 Review。