# Stage 4B-R1-Fix 报告：Newcombe Method 10 数学修复与独立统计复核

**分支** `research/joint-w-m-optimization` ｜ **基线 HEAD** `3f2a1dd938d575d602984dad110cabbc05cb89b2`
**性质** Stage 4B-R1 的统计修复。**不重跑 Stage 4B 实验、不重生成 H0/H1、不覆盖原始 checkpoint/manifest/协议/正式结果、不改 GLRT/Phase Sweep/B1、不启动 Stage 5。**
**修改范围** 仅 `stage4b_detection_r1/` 分析目录与 `tests/joint_w_m_optimization/` 专属测试。
**复现** `python -m research.joint_w_m_optimization.stage4b_detection_r1.run_r1`、`...coverage_simulation`、`...checkpoint_audit`

---

## 1. 原实现的数学错误（P1-01）

原 `newcombe_paired_score_ci()` 声称实现 Newcombe (1998) **Method 10**，但实际只实现了 **Method 8**（未修正 Pearson φ）：

```
phi = (p11 - p1*p2) / sqrt(p1(1-p1)p2(1-p2))      # 未修正
```

**缺少 Method 10 特有的连续性修正**。依据原论文（Statist. Med. 17:2635–2650，第 4、5 节，Method 10，第 268–269 行）：

> "10. Method using score intervals but continuity corrected φ̂: as method 8 above, but with the numerator of φ̂ replaced by max(eh−fg−n/2, 0) if eh>fg."

后果：
- 正相关（eh>fg）时 φ 被高估 → CI 偏窄、覆盖不足；
- **关键退化**：f=g=0 且 e=h=n/2 时 Method 8 产生**零宽区间（ZWI）[0,0]**（论文第 6(c) 节明确指出），Method 10 应给有限区间。原实现继承了该 ZWI 缺陷。

## 2. 修复后的具体公式

四格表（计数尺度）：e=n11, f=n10, g=n01, h=n00，n=e+f+g+h；p1=(e+f)/n, p2=(e+g)/n, diff=(f−g)/n。

**相关系数（计数尺度，保证 n/2 量纲正确）**：
```
den   = sqrt((e+f)(g+h)(e+g)(f+h))
num   = e*h - f*g
若 den==0:        phi = 0                      （任一边际频数为零，论文第4节）
若 eh>fg 且修正:  num = max(eh - fg - n/2, 0)   （Method 10 连续性修正）
否则:             num = eh - fg                 （eh<=fg 不修正）
phi   = num / den
```
**n/2 是计数尺度修正，绝不从概率尺度分子中减。**

**Wilson 边际 + Method 8/10 组合（保留不变）**：
```
l1,u1 = Wilson(p1);  l2,u2 = Wilson(p2)
dl2 = p1-l1;  du2 = u1-p1;  dl3 = p2-l2;  du3 = u2-p2
lower = diff - sqrt(dl2² + du3² - 2·phi·dl2·du3)
upper = diff + sqrt(du2² + dl3² - 2·phi·du2·dl3)
```
退化：phi=0 时 Wilson 仍有效；无 NaN/Inf；区间截断到 [−1,1]；**必含点估计 diff**。
`continuity_correction=False` 复现 Method 8 供对照。

## 3. 原始与修正后 CI 的差异

**Table III 验证（17 案例，M8 与 M10 均复现论文，最大误差 5e-5，4 位小数舍入内）**。代表：

| (e,f,g,h) | M8（原/未修正） | M10（修正后） | 论文 M10 |
|---|---|---|---|
| (36,12,2,0) | [0.0569,0.3404] | [0.0569,0.3404] | [0.0569,0.3404]（eh<fg 不修正） |
| (20,12,2,16) | [0.0618,0.3242] | [0.0562,0.3292] | [0.0562,0.3292]（修正后更宽） |
| (27,0,0,27) | **[0,0] ZWI** | **[−0.0351,0.0351]** | [−0.0351,0.0351] |
| (53,0,0,1) | [−0.0640,0.0640] | [−0.0729,0.0729] | [−0.0729,0.0729] |

**实际数据上的差异**：正相关格 CI 变宽（更保守）。最重要地，**修复解决了 R1 报告的边界不一致**：
- M16_N80/+2dB（b/c=7/1）：修复前（M8）CI [+0.0005,+0.0364] **排除 0** 而 McNemar p=0.070 不拒绝；修复后（M10）CI **[−0.00044,+0.0371] 跨 0**，与检验一致。
- **GLRT vs Energy 的 36 格中 CI 排除 0 的格数：1 → 0**。现在 CI 与精确 McNemar 完全一致（0/36 显著）。

## 4. 多场景覆盖率模拟（独立、可复现）

`coverage_simulation.py`：10 场景 × n∈{60,360,1500} × 20000 次，固定种子（BASE_SEED=20261123，逐场景派生）。比较 **M10（修正）/ M8（未修正）/ Wald**。每场景给真实四格概率、真实差、种子、覆盖率、平均宽度、ZWI 比例。**不只看平均覆盖**。

汇总（跨 30 场景格）：

| 方法 | 平均覆盖 | 最小覆盖 | <0.93 的场景数 |
|---|---|---|---|
| **M10（修正）** | **0.9702** | **0.9445** | **0** |
| M8（未修正） | 0.9658 | 0.9422 | 0 |
| Wald | 0.9228 | **0.4132** | **5** |

关键边界/小 discordant 场景（n=60）：

| 场景 | M10 | M8 | Wald | Wald ZWI 比例 |
|---|---|---|---|---|
| near_saturation | 1.0000 | 1.0000 | **0.4132** | 0.587 |
| low_discordant | 0.9983 | 0.9958 | 0.8284 | 0.160 |
| margins_near_0 | 0.9989 | 0.9972 | 0.8275 | 0.161 |
| margins_near_1 | 0.9990 | 0.9973 | 0.8316 | 0.158 |
| moderate_pos_corr | 0.9824 | 0.9422 | 0.9021 | 0.025 |
| identical | 1.0000 | 1.0000 | 1.0000 | 1.000（ZWI 恒含 0 但误导） |

**结论**：M10 在所有场景覆盖 ≥ 名义或保守（最小 0.9445），且**逐场景 ≥ M8**；Wald 在边界/小样本灾难性失效（最小 0.41）。M10 偏保守（小 n 时覆盖常 >0.95、CI 略宽）是连续性修正的代价，与论文 Table IV（M10 平均 CP 0.9672 > M8 0.9505）一致。完整逐场景数据见 `results/coverage_simulation.json`。

## 5. 联合 72 项 Holm 敏感性分析（P2-01）

保留两个预定义 36 项族，另将 72 个精确 McNemar p 值合并做 Holm：

| 口径 | 显著数 |
|---|---|
| 原始（72 项，α=0.05） | **25** |
| 两个 36 项族 Holm（MF 23 + Energy 0） | **23** |
| **联合 72 项 Holm** | **21** |

联合校正更严格：MF 的 M8_N40/0dB（36-Holm p=0.0446 → 联合 p=0.159）与 M16_N80/−2dB（0.0186 → 0.0633）在联合下失去显著。每行同时报告原始 p、36 族调整 p、联合 72 调整 p 与三种显著性。**联合 72 是敏感性分析，两个 36 族仍是主确证检验；统计显著≠实际等效。**

## 6. 更新后的图表

- **fig5_paired_energy**（PDF+PNG）：用修正后 M10 CI 重绘；36 条 CI 全跨零参考线；加**图例**（红=Holm 显著、蓝=未拒绝、黑线=零差）；标题 0/36 显著。
- **fig1–fig4 保留原设计**（Pd–SNR、模式检测、模式恢复、检测vs恢复），不作不必要改动。

## 7. checkpoint 哈希审计（P2-03）

`checkpoint_audit.py`：对 363 个冻结产物（360 二进制 checkpoint + protocol/manifest/analysis 3 文本）记录**相对路径、字节大小、内容 SHA256、数据类别、几何**，并与基线提交 `83a70c38` 的同文件内容 SHA256 比对。

- **SHA256 为文件内容哈希（hashlib），非 Git blob SHA1。**
- 文本产物因 Windows CRLF 检出与 git LF blob 差异，比对前做 CRLF→LF 归一化；**二进制 checkpoint 绝不归一化**（按原始字节）。
- 结果：**363/363 未修改，0 修改，0 基线缺失，all_unmodified=True**。见 `results/checkpoint_sha256_audit.json`。

## 8. 测试结果

- 新增 `test_stage4b_r1_fix.py`：**61 项**（34 个 Table III 参数化 M8/M10、连续性修正直接单元、退化/边界、相关符号、随机表 CI 性质、快速覆盖 sanity、联合 72 Holm、checkpoint 审计）。
- 更新 `test_stage4b_r1.py` 边界注释与断言（修复后 Energy CI 全跨 0）。
- 全量回归 `tests/joint_w_m_optimization`：**6777 passed / 0 failed**（6694 原 + 22 R1 + 61 Fix）。

## 9. 原始 Stage 4B 数据完整性核验

- `audit.py` 22 项全 PASS：62640 条、26640 H1 全认证、种子不相交且匹配 manifest、阈值/数据集/配对正确、`run_analysis(write=False)` 逐字节复现存储 JSON。
- 协议 SHA256 `89996c18…` **未变**；checkpoint/manifest/analysis 内容 SHA256 与基线一致（§7）。
- 本轮**未覆盖**任何原始实验数据或正式统计结果；`stage4b_detection/` 历史目录零修改。

## 10. 尚存问题及其影响

1. **M10 偏保守**：小 n/高一致时覆盖常 >0.95、CI 略宽。这是连续性修正的固有代价（论文亦如此），不影响结论方向，只使区间更谨慎。
2. **联合 72 Holm 仅为敏感性分析**：主确证仍用两个预定义 36 族；不得把联合显著性当作等效性证据。
3. **修复不改变检测结论**：GLRT≫MF（36 族 Holm 23/36）、GLRT≈Energy（0/36）不变；修复只让 CI 更可靠并消除边界不一致。
4. **M=320 成本瓶颈不变**（H0 ~76min/条、剪枝 10.3%）：属 Stage 5，本轮不处理。
5. **平台/换行约定**：checkpoint 审计对文本做 CRLF 归一化是 Windows 检出约定所致；换平台须保持同一归一化规则以保证哈希可比。

**本轮到此停止，不启动 Stage 5，等待作者与 ChatGPT 独立 Review。**