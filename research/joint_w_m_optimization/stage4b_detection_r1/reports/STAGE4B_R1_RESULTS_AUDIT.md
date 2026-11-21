# Stage 4B-R1 正式结果审计与分层分析报告

**分支** `research/joint-w-m-optimization` ｜ **基线 HEAD** `83a70c38140a333f6b68d65ee7ebd1bab0229b20`
**冻结协议 SHA256** `89996c18a1d7323aa25e0f5244eb497beb0be14dcd806f657dd39f103df967d4`（**未改**）
**性质** 离线审计 + 分层分析 + 统计修订。**不重跑实验、不重生成记录、不覆盖 checkpoint、不改 GLRT/Phase Sweep/B1/阈值/协议。**
**产物** `results/stage4b_r1_audit.json`、`stage4b_r1_stratified.json`、`stage4b_r1_comparisons.json`、`m320_stage5_issues.json`、`figures/fig1–fig5.pdf/png`
**确定性重建** `python -m research.joint_w_m_optimization.stage4b_detection_r1.run_r1`

> 本轮把 Stage 4B 正式实验的证据整理得更充分、严谨、适合论文。核心目标不变：非合作条件下从低 SNR 完整接收记录检测 QPSK 相位调制 RIS 目标并恢复时延与调制序列。

---

## 1. 数据完整性与统计审计（任务 A）

`audit.py` 从 checkpoint **重新推导**并与存储结果交叉核对，22 项检查 **全部 PASS（0 FAIL / 0 阻塞）**：

| 组 | 检查 | 结果 |
|---|---|---|
| 协议 | A01–A02 协议哈希一致（`89996c18…`） | PASS |
| 计数 | A03–A07 H1=26640、H0 calib=18000、H0 test=18000、总=62640，与存储一致 | PASS |
| 认证 | A08 全 26640 `CERTIFIED_UNIQUE`；A09 unresolved/退化/界/账务/支配违反全 0 | PASS |
| 独立性 | A10 H0 calib/test/H1 种子两两不相交（**用 checkpoint 实际种子**）；A11 与 manifest 逐一致；A12 manifest 协议哈希一致 | PASS |
| 统计量 | A13 `glrt_T` 列 == `float(T_exact)`（最大误差 **0.0**）；A14 `glrt_rho`∈[rho_lo,rho_hi]⊂[0,1]；A15 五统计量全有限 | PASS |
| 阈值/数据集 | A16 每检测器阈值由其**自身 H0 calib** 重推与存储一致；A17 P_FA 在 **H0 test** 重算一致；A18 P_D 在 **H1** 重算一致 | PASS |
| 配对 | A19 四组配对 discordant 计数在**同一 H1** 重算一致 | PASS |
| 重建 | A20 `analysis.run_analysis(write=False)` **逐字节复现**存储 JSON | PASS |
| 报告核对 | A21–A22 见 §6 措辞修订 | PASS（信息项） |

**三个统计层次严格区分**（审计确认无互替）：
1. **统计量大小**：逐点 $T\ge T_{\text{genie}},T\ge T_{\text{MF}}$ 是定理（0 违反），**不蕴含**检测概率序。
2. **匹配 P_FA 的检测概率**：配对 McNemar（§4–5）。
3. **检测后恢复**：时延/SER/整帧/联合（§7）。

**结论**：原始实验数据与统计计算**正确、可复现**；未发现 P0/P1 数据错误。修订均为 P2 表述/方法学（§6）。

## 2. 正式检测结果汇总（沿用冻结阈值）

标定（分布无关单侧容忍界）：p=0.05 per-cell 秩 2870（conf 0.951）、family-wise 秩 2885 均 VALID；p=0.001 per-cell 秩 3000（conf 0.950）VALID、**family-wise INSUFFICIENT**（需 n≥6394）。

实测 P_FA（独立 test n=3000）：p=0.05 各检测器 0.034–0.059（近目标）；**p=0.001 GLRT-T 全 6 几何 0/3000**（单侧 95% 上界 0.001），MF 最高 6/3000。

P_D（目标 P_FA=0.05）核心格局不变：**GLRT-T ≫ MF**（M=32/0dB 差 +0.38~+0.40）；**GLRT-T ≈ Energy**（差 ~±0.02）；GLRT-rho 系统性低于 GLRT-T；Genie 远高于盲检测。详见图 1。

## 3. 六种调制模式分层（任务 B，描述性）

按 geometry × SNR × mode 分层，**所有模式用同一冻结 H0 阈值**（不按模式重标定），真实分段不传入接收机。样本守恒校验全 OK（M8/16 每格 60、M32 每格 250）。

### 3.1 检测：GLRT-T P_D 按模式（M=32, N=160，每格 250）

| 模式 | −4dB | 0dB | +4dB | +8dB |
|---|---|---|---|---|
| uniform q=2 | 0.340 | 0.964 | 1.000 | 1.000 |
| uniform q=4 | 0.372 | 0.964 | 1.000 | 1.000 |
| uniform q=8 | 0.340 | 0.976 | 1.000 | 1.000 |
| nonuniform | 0.392 | 0.940 | 1.000 | 1.000 |
| random blocks | 0.356 | 0.936 | 1.000 | 1.000 |
| samplewise | 0.332 | 0.972 | 1.000 | 1.000 |

Energy P_D 按模式与 GLRT-T 几乎重合（0dB：0.936–0.972）。

### 3.2 恢复：GLRT-T 按模式（M=32, N=160）

**+8dB**（delay 全 1.000）：

| 模式 | 控制段数 | SER | 整帧恢复 |
|---|---|---|---|
| uniform q=2 | 16 | 0.021 | 0.632 |
| uniform q=4 | 8 | 0.031 | 0.656 |
| uniform q=8 | 4 | 0.028 | 0.648 |
| nonuniform | 8.2 | 0.027 | 0.688 |
| random blocks | 17.2 | 0.014 | 0.620 |
| samplewise | 32 | 0.034 | 0.608 |

**0dB**：所有模式整帧恢复 **0.000**，SER 0.625–0.647，delay 0.256–0.324。

### 3.3 解释（完全依据数据，不预设）

- **检测对模式不敏感**：各模式 P_D 差异 ≤0.06（−4dB）至 ≤0.04（0dB），在 250/格抽样噪声内；+4dB 以上全饱和。**保持时间长短、等长/非等长/随机分段均未带来一致的检测优势或劣势。**
- **恢复对模式亦不敏感**：+8dB 整帧 0.608–0.688、SER 0.014–0.034，差异小且无单调趋势。samplewise（32 段）整帧略低（0.608）、SER 略高（0.034），random blocks SER 最低（0.014），但差异在抽样误差内。
- **长保持 vs 短保持**：控制段数从 4（uniform q=8）到 32（samplewise）变化，整帧恢复并未随之单调下降——因为 samplewise 接收机不利用分段先验，恢复难度主要由每符号 SNR 与 M 决定，而非真实分段结构。
- **0dB 检测到 ≠ 解调出**：所有模式整帧恢复 0，尽管 P_D~0.94–0.98。
- **样本量限制**：每格 60/250，以上为**描述性证据**，不作模式间显著性结论。

## 4. GLRT-T vs Matched Filter 配对比较 + Holm（任务 C）

36 组 geometry×SNR（目标 P_FA=0.05），同一 H1、冻结阈值、精确 McNemar + Newcombe 配对 score CI + Holm 校正：

- **原始显著 25/36 → Holm 校正后 23/36**。
- Holm 后失去显著的 2 格：
  - M8_N40/+8dB：raw p=0.031 → Holm p=0.375，差 +0.017（饱和区）。
  - M16_N48/−4dB：raw p=0.0097 → Holm p=0.126，差 +0.069（低 SNR）。
- 11 格原始即不显著：多为 −4/−2dB（低 SNR、差小）与 +8dB（饱和）；**M8_N24/0dB raw p=0.087、差 +0.053** 是过渡区真实例外。
- 强显著格集中在 M=16/32 的 0/+2/+4dB（差 +0.16~+0.40，Holm p<0.001）。

**结论**：GLRT-T 相对 MF 的优势在中高 SNR、较大 M 下稳健（Holm 后仍 23/36 显著）；低 SNR 与饱和区不显著。

## 5. GLRT-T vs Energy Detector 配对比较 + Holm

- **原始 0/36 显著，Holm 后仍 0/36**（以精确 McNemar 为显著性判据）。所有 36 格 P_D 差 ~±0.02。
- 代表性 Newcombe 95% CI：M32_N96/0dB 差 +0.002 [−0.005,+0.009]；M32_N160/0dB 差 +0.002 [−0.006,+0.010]；M8_N24/0dB 差 −0.017 [−0.047,+0.014]。
- **边界不一致（如实说明）**：35/36 格 Newcombe CI 跨 0；唯一例外 M16_N80/+2dB（b/c=7/1）score CI [+0.0005,+0.036] 略微排除 0，但精确 McNemar p=0.070 不拒绝、Holm 后亦不显著。这是 score CI 与精确条件检验在极少 discordant 对时的已知边界差异，**不构成显著检测差异**。显著性以精确 McNemar+Holm 为准。

**结论**：在匹配 P_FA 下，**没有证据表明 GLRT-T 与 Energy 的检测概率不同**。这是描述性"未拒绝差异"，**不是等效性证明**（见 §6）。

## 6. Holm 校正与配对置信区间修订（任务 C）+ 发现的问题

### 6.1 多重比较
原始 Stage 4B 报告未对 36 组比较做多重校正。本轮加 **Holm-Bonferroni**（每个检测器对一个族）：GLRT-vs-MF 25→23，GLRT-vs-Energy 0→0。报告同时给原始与校正后显著性，**不丢弃不显著格**。

### 6.2 配对差值 CI：Wald → Newcombe score
原 `paired_difference` 用 **Wald** CI `diff ± z·sqrt((b+c)/n²−(b−c)²/n³)`。审查发现：
- **小 discordant / 饱和退化**：当 b=c=0（两检测器全检出或完全一致），Wald 给 **零宽 [0,0]**，冒充完美精度。
- Wald 在配对二元小样本下覆盖不足。

本轮加 **Newcombe (1998) method-10 混合 Wilson score 配对 CI**：对两边际检测率各取 Wilson score 区间，再用配对相关系数 $\phi=(p_{11}-p_1p_2)/\sqrt{p_1(1-p_1)p_2(1-p_2)}$ 组合——**是真正的配对区间**（含相关修正），不是独立样本区间冒充。保留精确 McNemar 与 Wald（仅对照）。

模拟验证（4000 次/场景）：Newcombe 覆盖率 0.94–0.99（名义 0.95），饱和退化给有限 CI（如 n=1500 全检出 → [−0.0026,+0.0026]）而非 Wald [0,0]。有 discordant 时 Newcombe 与 Wald 接近但略宽（更保守）。**GLRT≈Energy 的结论不变**（所有 CI 仍跨 0）。

### 6.3 本轮发现的问题（均 P2，无 P0/P1）

| 级别 | 问题 | 修订 |
|---|---|---|
| P2 | 原报告"几乎全部 SNR≥0 格 GLRT>MF 显著"措辞过强 | 精确化：SNR≥0 共 24 格，原始 18 显著、6 不显著（5 格为 +8dB 饱和，1 格 M8_N24/0dB p=0.087 为过渡区例外）；Holm 后更少 |
| P2 | Wald CI 在 b=c=0 时零宽 [0,0] | 改用 Newcombe 配对 score CI（有限、有依据），Wald 仅留对照 |
| P2 | 36 组比较未做多重校正 | 加 Holm，报告校正前后 |
| P2 | "GLRT≈Energy 统计不可区分"易被读作等效证明 | 改述为"未拒绝差异；非等效证明（未预设 TOST 等效界）" |
| P2 | Newcombe score CI 与精确 McNemar 在 M16_N80/+2dB 边界不一致（CI 排除 0 但 p=0.070） | 显著性以精确 McNemar+Holm 为准；如实标注该边界差异 |

**无 P0/P1**：数据完整性、认证、阈值、数据集、配对、确定性重建全部通过；原始实验结论稳健。

## 7. 检测后时延与 QPSK 恢复（任务 B/D）

沿用冻结 GLRT-T（P_FA=0.05）检出参考，无条件 + 条件并列（详见 stratified JSON 与图 3）：
- +8dB：delay 0.96–1.00，整帧 0.61–0.87（M=32 需 32 符号全对），SER 0.01–0.10。
- 0dB：M=32 整帧 0（检出 ~0.97 但解调不出）；M=8 整帧 ~0.03。
- 条件恢复率高于无条件，低 SNR 尤甚；只报条件率会夸大。
- **模式间恢复差异小**（§3.2），无一致"易恢复模式"。

## 8. 统计置信区间及其限制

- P_FA/P_D：精确 Clopper–Pearson + Wilson（边际）。
- 配对差值：**Newcombe method-10 score CI**（推荐）+ 精确 McNemar；Wald 仅对照。
- 多重比较：Holm（族内）。
- **限制**：每 SNR 格 M8/16=360、M32=1500；模式分层每格 60/250（描述性）。小样本下个别差异不显著；**不声称超出样本支撑的结论**；未拒绝 ≠ 等效。

## 9. 当前结果可以支持的结论

1. 非合作 GLRT 在匹配 P_FA 下**显著优于传统 LFM 匹配滤波**（中高 SNR、较大 M；Holm 后 23/36 显著，差最高 +0.40）。
2. GLRT 提供**认证的全局最优时延 + QPSK 状态恢复**，MF/能量检测无此能力。
3. GLRT-T 在 **p=0.001 全 6 几何 0/3000 虚警**（per-cell 容忍界保证）。
4. 检测与恢复对**调制模式不敏感**（samplewise 模型覆盖各分段结构，性能相近）。
5. **检测到 ≠ 解调出**：0dB 高 P_D 但整帧恢复 ~0。
6. 数据与统计**正确、可确定性复现**（22 项审计全过）。

## 10. 当前结果不能支持的结论

1. **不能**声称 GLRT 检测概率优于能量检测（0/36 显著，CI 跨 0）；也**不能**声称二者等效（未做 TOST）。
2. **不能**声称某调制模式更易检测/恢复（差异在抽样噪声内，描述性）。
3. **不能**声称 family-wise p=0.001 保证（n=3000<6394）。
4. **不能**声称低 SNR（−4/−2dB）GLRT 显著优于 MF（多不显著）。
5. **不能**把逐点统计量序当作检测概率序。
6. **不能**外推到 M=320 检测性能（仅计时基准）或多普勒/杂波/多径。

## 11. M=320 计算瓶颈与 Stage 5 建议（任务 E）

详见 `m320_stage5_issues.json`。要点：H0 噪声 B1 仅剪枝 **10.3%**（解 2584/2881 窗，~76min/条）；H1 剪枝 **94.3–98.6%**（1–5min/条）；精确有理 Phase Sweep 占 ~99% 运行时间。

| 优先级 | 问题 | 方向 |
|---|---|---|
| P0 | M=320 H0 认证检测成本不可行（n=2995 标定 ~158 天） | 更紧窗口上界；近似预筛+精确复核；未知分段先验降有效 B（不固定段数） |
| P1 | 精确扫描占 ~99%（~1.8s/窗@B=320） | 向量化有理算术/候选约简，保持精确 |
| P1 | B1 剪枝噪声弱、信号强 | 噪声专用上界/早停；H0 尾重要抽样（须单独验证） |
| P2 | M=320 未做全窗口等价 | 单条全窗口参考或结构性论证 |
| P2 | 鲁棒性扩展延期 | Stage 5 多普勒/杂波/多径，须重建认证链 |

**本轮不实现优化器、不启动 Stage 5。**

## 12. 图表（IEEE SPL 双栏，PDF 矢量 + PNG）

| 图 | 内容 | 路径 |
|---|---|---|
| fig1 | P_D–SNR 曲线（GLRT-T/MF/Energy，6 几何） | `results/figures/fig1_pd_snr.pdf` |
| fig2 | 六模式检测对比（M16_N80, M32_N160） | `results/figures/fig2_mode_detection.pdf` |
| fig3 | 六模式 SER 与整帧恢复（M32_N160, 0/+8dB） | `results/figures/fig3_mode_recovery.pdf` |
| fig4 | 检测概率 vs 整帧恢复（检测≠解调） | `results/figures/fig4_detection_vs_recovery.pdf` |
| fig5 | GLRT vs Energy 配对差 + Newcombe CI（Holm 显著标红） | `results/figures/fig5_paired_energy.pdf` |

## 13. 交付与复现

- 新代码：`stage4b_detection_r1/{audit,stratified,paired_stats,comparisons,figures,m320_bottleneck,run_r1}.py`
- 测试：`tests/joint_w_m_optimization/test_stage4b_r1.py`
- 复现：`python -m research.joint_w_m_optimization.stage4b_detection_r1.run_r1`（从 checkpoint 确定性重建）
- 原始 Stage 4B 报告/checkpoint/manifest/协议**未覆盖**；历史目录零修改。