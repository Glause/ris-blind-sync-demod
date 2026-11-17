# Codex 执行任务：TAES 有限 Exact-ML 诊断（明确不实现 B1）

目标分支：`refactor/taes-paper-and-cleanup`

开始前同步远端，确认当前分支和 HEAD。完整阅读：

- `research/taes_baseline_redesign/WM_TRANSFER_REVIEW.md`（以修订版为准）
- `research/TAES_FINAL_REVIEW_PLAN.md`
- `reports/taes_final_review/FINAL_REVIEW_REPORT.md`
- 当前 TAES 论文的物理模型、优化问题、求解器和复杂度章节
- 当前 samplewise solver、候选搜索、仿真配置和正确性测试

本任务落实修订后的迁移审查计划。若其他旧任务文件仍要求 TAES 实现 B1，以 `WM_TRANSFER_REVIEW.md` 的最新修订为准。

## 一、研究定位与硬边界

TAES 继续使用：

```
y = g P_k X m + w,    m in Q^M,
Q = {1, j, -1, -j}.
```

TAES Proposed 保持 `alpha=6` 的 LS-EXPP-I 正则化候选搜索。Exact-ML 仅是可能有用的 `alpha=0` 诊断参考，不是 Proposed 的同目标求解器，也不是 Proposed 的全局最优解。

**本任务明确禁止实现 B1 Safe Branch-and-Bound。**

不得实现或引入：

- B1/B2/B3/B4 上界；
- 按上界排序、剪枝或早停；
- 任何 branch-and-bound；
- W–m 的分段模型、固定段数、固定段长或已知边界；
- Joint W–m MM 或软窗口矩阵优化。

不要修改默认 `solve_joint`、`TAES_FINAL_PRESET`、`A2_FINAL_PRESET`、`alpha_tv=6`，也不要改动已有 CNN、论文正文或冻结实验结果。

## 二、Stage A：独立数学核对与小尺寸正确性

在独立研究目录中核对完整记录 Profile-ML：

```
y_k = P_k^H y
c_k = X^H P_k^H y = X^H y_k
E_x = x^H x = M
```

注意 `P_k^H y` 已经是候选窗口，不得重复应用窗口算子。

复增益模型：

```
g_hat(k,m) = m^H c_k / E_x
J_k(m) = |m^H c_k|^2 / E_x
```

正实增益模型单独实现：

```
g_hat_plus(k,m) = [Re(m^H c_k)]_+ / E_x
J_k_plus(m) = [Re(m^H c_k)]_+^2 / E_x
```

要求：

1. 复增益下实现独立的 Exact QPSK Phase Sweep，采用有限事件区间搜索；可参考 SPL 分支的数学推导，但不要把 SPL 分支的分段代码或实验结果直接搬入 TAES。
2. 正实增益下实现逐坐标闭式 QPSK 优化，不做不必要的公共相位搜索。
3. 对 `M=1,...,8`，分别与完整 `4^M` 穷举逐实例比较最优值和最优符号序列。
4. 覆盖零相关分量、重复相位事件、退化区间、并列最大值、确定性 tie-break，以及复增益下的公共 QPSK 旋转等价。
5. 核对完整记录残差中的 `||y||^2` 常数项、复增益共轭方向、矩阵维度和能量归一化。
6. 将代码和测试放在 `research/taes_baseline_redesign/` 下的独立子目录，不改生产 solver。

Stage A 未通过时立即停止，报告数学或实现问题，不进入 Stage B。

## 三、Stage B：Validation-only Full-window Exact-ML profiling

只有 Stage A 全部通过后才进行。此阶段只评估完整扫描的实际可行性，不使用 B1，不做任何上界剪枝。

- samplewise 模型：`S=I_M, B=M)，不引入分段先验；
- 优先使用当前可用且未用于参数选择的 validation 记录；
- 覆盖 `M=160` 和 `M=320`；若当前配置无法自然提供其中一个尺寸，说明原因，不修改原始仿真器来迎合实验；
- 复增益和正实增益分别报告；
- 扫描全部合法时延 `L=N-M+1`；
- 复增益使用 Exact QPSK Phase Sweep；正实增益使用闭式子问题；
- 记录相关计算、Phase Sweep、总运行时间、峰值内存和实际扫描窗口数；
- 与当前 Proposed、Full-delay EXPP-I 的计算成本作描述性比较。

不得使用已观察的正式测试集来选参数、挑结果或重新命名为未见测试集。不得根据 Stage B 结果修改 Proposed。

如果没有合规的 validation 数据，或完整扫描成本明显不合理，记录为阻塞并停止，不得擅自生成新的正式测试集。

## 四、Stage C 不在本轮授权范围内

即使 Stage A/B 成功，也不得自行启动新正式测试集、扩展 SNR campaign、修改论文或将 Exact-ML 加入主表/附录。

完成 Stage A/B 后，向作者提交 Go/No-Go 建议，等待明确 Review。只有作者批准后，才能另行制定 Stage C 的 seed、配置和正式实验协议。

## 五、交付与分支保护

交付目录：

```
research/taes_baseline_redesign/samplewise_exact_ml/
reports/taes_exact_ml_diagnostic/
```

至少提交：

- Profile-ML 公式与现有代码映射；
- Phase Sweep 数学说明和实现；
- 小尺寸穷举测试及结果；
- 若 Stage A 通过，validation-only profiling 脚本、逐记录日志和性能报告；
- 是否值得继续 Exact-ML 诊断的 Go/No-Go 建议；
- 明确说明没有实现 B1、没有修改 Proposed、没有改论文、没有覆盖历史数据。

只允许提交到 `refactor/taes-paper-and-cleanup`。不得修改 `main`、`research/expp-i-ii-window-search` 或 `research/joint-w-m-optimization`；不得 force-push、merge 或重写历史。

按逻辑拆分 commit 并 push。完成后停止，等待作者 Review。
