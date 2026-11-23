# Stage 5B-C 冻结输入配对诊断报告（Phase 4）

**严格边界**：仅从冻结种子**确定性重建**有限条输入（`h0_record/h1_record/lfm_reference`，与 campaign/benchmark 完全一致），并以存储的 `y_sha256/x_sha256` **校验重建正确**；**不修改** checkpoint / seed manifest / 协议；**不重新生成正式数据集**；**不更新正式统计**；**不改 P_FA 标定**；**不启动 2995 条 H0 标定**。结果仅诊断，不写入正式论文结果。

数据：`results/frozen_diagnostic_small.json`、`frozen_diagnostic_m320h1.json`、`frozen_diagnostic_m320h0.json`。
配对：同输入 `glrt_detect(sweep_impl="reference")` vs `"accelerated"`；比较 T_exact、k_hat、symbols、certification、tied_ks、solved/pruned 窗数 + 真实运行时间。

## 1. 小几何冻结 Stage 4B 输入（H0+H1，多几何）

| 几何 | hyp | SNR | sha 校验 | 等价 | ref(s) | acc(s) | 加速比 | solved | pruned | 认证 |
|---|---|---|---|---|---|---|---|---|---|---|
| M8_N24 | H0 | – | ✓ | ✓ | 0.01 | 0.00 | 2.12× | 1 | 16 | CERTIFIED_UNIQUE |
| M8_N24 | H1 | −4 | ✓ | ✓ | 0.02 | 0.02 | 1.40× | 7 | 10 | CERTIFIED_UNIQUE |
| M16_N48 | H0 | – | ✓ | ✓ | 0.04 | 0.02 | 2.00× | 4 | 29 | CERTIFIED_UNIQUE |
| M16_N80 | H1 | −4 | ✓ | ✓ | 0.02 | 0.01 | 1.82× | 3 | 62 | CERTIFIED_UNIQUE |
| M32_N96 | H0 | – | ✓ | ✓ | 0.95 | 0.27 | 3.56× | 39 | 26 | CERTIFIED_UNIQUE |
| M32_N96 | H1 | −4 | ✓ | ✓ | 0.40 | 0.11 | 3.74× | 16 | 49 | CERTIFIED_UNIQUE |
| M32_N160 | H0 | – | ✓ | ✓ | 0.56 | 0.15 | 3.62× | 23 | 106 | CERTIFIED_UNIQUE |
| M32_N160 | H1 | −4 | ✓ | ✓ | 0.57 | 0.16 | 3.50× | 23 | 106 | CERTIFIED_UNIQUE |

## 2. M=320 冻结 benchmark H1（多 SNR，全记录真实计时）

| SNR | sha | 等价 | ref(s) | acc(s) | 加速比 | solved | pruned | 认证 |
|---|---|---|---|---|---|---|---|---|
| 0 dB | ✓ | ✓ | 334.05 | 12.97 | **25.75×** | 165 | 2716 | CERTIFIED_UNIQUE |
| 4 dB | ✓ | ✓ | 169.63 | 5.71 | **29.71×** | 83 | 2798 | CERTIFIED_UNIQUE |
| 8 dB | ✓ | ✓ | 71.98 | 2.65 | **27.19×** | 39 | 2842 | CERTIFIED_UNIQUE |

## 3. M=320 冻结 benchmark H0（剪枝应力案例，全记录真实计时）

| hyp | sha | 等价 | ref(s) | acc(s) | 加速比 | solved | pruned | 认证 |
|---|---|---|---|---|---|---|---|---|
| H0 | ✓ | ✓ | **4875.8**（~81.3 min） | **150.0**（~2.5 min） | **32.51×** | 2584 | 297 | CERTIFIED_UNIQUE |

与冻结 benchmark 的剪枝结构一致（solved 2584 / pruned 297 ≈ 10.3%），认证 CERTIFIED_UNIQUE、tied_ks=[607] 新旧相同。参考实测 4875.8s 略高于原 benchmark 4558.9s（环境/并发差异），为本次配对真实测量。

## 4. 观察与结论

- **全部配对 T_exact/k_hat/symbols/认证/tied_ks/solved/pruned 完全一致**（等价=True），冻结输入 sha 校验全通过 ⇒ 新实现不改变任何正式统计量与认证路径。
- **H0 与 H1 加速不一致但都为正（全记录）**：小几何 H0 ~2–3.6×、H1 ~1.4–3.7×；M=320 H1 ~26–30×；**M=320 H0 ~32.5×**（4875.8s→150.0s）。M=320 H0 收益最大（几乎全为噪声窗、剪枝弱、解窗 2584）；H1 收益来自被解窗中的噪声窗。与 Phase2 单窗结论（相干单窗无收益）不矛盾。
- 无 H1 退化（所有 H1 加速比 >1）。
- 内存：单窗 tracemalloc +~15%；M=320 H0 全记录进程峰值 ~72–75 MB，**无异常增长**。

## 5. 是否具备切换默认的条件

数学等价（Phase1/3）、BnB 认证路径（Phase3）、冻结输入配对（Phase4 small+H1+H0）**全部通过**；性能真实改善（M=320 H0 32.5×、H1 26–30×）且无 H1 退化。**建议**将 `sweep_impl="accelerated"` 设为生产默认，但**本轮不切换**，待作者最终确认。回退方式：改回默认 `"reference"`（旧实现完整保留）。