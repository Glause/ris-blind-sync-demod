# EXPP-I / EXPP-II 诊断实验报告

研究基线：`4fdc976`；分支：`research/expp-i-ii-window-search`。所有新增产物均在本目录及 `research/`，未修改默认 V3、既有结果、checkpoint 或稿件。原论文到公式/定理/算法/代码的精确对照见 [source audit](../../research/expp_source_audit.md)，PDF 原始字节与 SHA-256 见 [references](../../research/references/)。

## 结论先行

1. 原文支持固定增益凸调制子问题从零惩罚开始，但不要求所有数值例子必须取零。起点、每阶段优化深度、初始化可行性和 gain 交替存在交互，不能用一个消融否定 EXPP 理论。
2. 调制 penalty 归一化为 `lambda_repo=2*lambda_source`。旧程序每个 penalty 只做一步；本研究按相同总梯度预算和相同阶段数分别比较，不把额外计算收益冒充算法优势。
3. 时延目标在固定调制下有直接全局顶点解 `argmax |v_k|`。负 gamma 的凸化初始化在已知真实调制时改善有限迭代定位，但从粗窗口构造的估计调制会形成自洽的错误峰；这不是单靠 penalty 可消除的问题。
4. 交接文档和历史 MATLAB 中的 W 数据梯度有共轭不一致，已记录后才在独立研究实现中采用正确梯度。默认 V3 不涉及此 W 梯度且未改变。
5. PPM/SAM 不等于连续且有时间顺序的脉冲窗。当前 W 实验没有支持用它替代合法窗口的一维参数化；结构化 W 的最终定位未改善初始粗估计。
6. 历史原型的较好定位与其 MATLAB 移动积分约定混杂。必须比较共同物理解码，不能把不同粗初始化、alpha 和迭代预算的收益归给 W。

## 1. 理论与正确性门控

先获取并逐条核对两篇作者 PDF，再实现新变体。Part I pp.4–6：Eq.(8)、Theorem 1、Eq.(9)、Sec.III-C 与 Algorithm 1；Part II pp.2–4：PPM/SAM 集合、Theorems 1/2、Eqs.(10)–(16)；pp.6–7：MM/外推 PG、阶段内停止规则。完整映射、假设与适用范围在 source audit 中。

实矩阵 W、复向量 y/t、c=y^H Wt 时，正确梯度为 `-2 Re(conj(c) conj(y) t^T) = -2 Re(c y t^H)`。历史表达式使用 `conj(c) y t^H`，不是该目标的梯度；它甚至会在 t 旋转 j 倍时反转方向，而目标保持不变。

小规模中央有限差分最大相对误差：data 2.715e-9、PPM 6.447e-10、TV 1.441e-10、order 4.808e-11。CPU/GPU 小矩阵结果一致；无噪声 Oracle 恢复 100%。初始 CUDA 内存统计需先初始化设备的错误已修复并保留失败说明，没有产生或覆盖实验数据。

最终测试前 24 项测试通过；后续一般 SAM 检查使测试总数为 25。SymPy 1.14 的实 W/复数据梯度四个分量精确化简误差均为零。已检查列投影、PPM 零惩罚、MM 接触/上界、边界 TV=2R、逆序、连续窗凸包恒等式，以及两类 PPM 结构反例。

## 2. 固定数据、选择和预算

- Oracle 验证：六个 SNR 各 50 条，种子 30000–30049，共 300 记录/50 个独立种子簇。
- W/时延验证：每个 SNR 的前 10 个验证种子，共 60 记录；14 组 W 系数共 840 个矩阵已无损保存并重放核对。
- 最终测试：-4、-2、0、2、4、6 dB 各相同 200 条，种子 9999–10198，共 1200 记录/200 种子簇。读取受保护的原始数组，不重选样本。
- 默认信号、alpha=6、量化器和四向全局相位处理一致。训练旧种子 20000–22399 与新验证集也不重叠。
- 参数锁已在 `417911c` 提交，之后才执行新方法最终测试。该旧 benchmark 曾用于 V3，不宣称它在整个研究历史中从未被观察；本次决策只使用独立验证数据。
- 95% 区间使用 10000 次配对百分位 Bootstrap，seed=1729；汇总按种子簇保留跨六个 SNR 的相关性。区间逐项覆盖，不作为多重比较同时显著性的证明。

Oracle 五类控制为零起点、负起点、无惩罚、固定在 0.9/1.1 Hessian 最大特征值。相同预算 100 梯度时，每个 gain pass 分配 50 步：inner=1/5/10/25，对应 50/10/5/2 个阶段。相同阶段数 10 时比较 inner=1/5/10/25，以及相对变化 1e-4、每阶段最多 25 步的停止规则。固定阈值 penalty 在一个 gain pass 内固定，gain 更新后按新曲率重设。两次 gain 更新、初始可行投影和其 LS gain 对所有可比控制相同；原始不可行初值/120 步单列参考。

W 优化完整 3200×320 实矩阵，GPU 内部转置只为列投影连续存储，不做隐式接收行门控。记录 raw/normalized 系数转换：`Phi=f/s+lambda*h/M+gamma*TV/2+eta*p_order/(M-1)`，`s=||y||²||t||²`。每个 AM 三轮，各 6 阶段×10 步；固定阶段上界主化及实际下降检查均通过。它是明确的 PG 研究实现，不冒充作者应用中的完整外推 MM 算法。

## 3. Oracle Window：先分离调制恢复

下表为全部 1200 条的等 SNR 汇总。每个 SNR、全部 42 个设置的四指标、目标、能量、QPSK 距离、gain 误差、运行时间和梯度计数见 `oracle_all_settings_per_snr.csv` 及原始记录。

| 设置 | Acc (%) | 配对差 vs旧参考 | 95% CI (百分点) | 平均梯度 | 平均 norm ratio |
| --- | --- | --- | --- | --- | --- |
| legacy_current_120 | 94.00000 | +0.00000 | [0.0, 0.0] | 120.0 | 1.0000 |
| legacy_current_120_feasible | 93.87396 | -0.12604 | [-0.1638, -0.0875] | 120.0 | 1.0000 |
| zero_budget100_inner25 | 94.09115 | +0.09115 | [0.01146, 0.16719] | 100.0 | 1.0000 |
| negative_budget100_inner1 | 93.67865 | -0.32135 | [-0.36927, -0.27395] | 100.0 | 1.0000 |
| none_budget100_inner1 | 91.19297 | -2.80703 | [-2.9526, -2.66145] | 100.0 | 0.3283 |
| zero_stages10_inner25 | 94.67396 | +0.67396 | [0.59167, 0.75625] | 500.0 | 1.0000 |
| negative_stages10_inner25 | 95.02630 | +1.02630 | [0.94089, 1.11407] | 500.0 | 1.0000 |

零起点的收益依赖阶段深度。相同 100 次梯度预算下，零起点 inner=1 并不是最佳；inner=25 较好。增加到 500 步的十阶段控制进一步改善，但它不属于验证选择的 100 步预算，未被事后挑作默认。负起点在较深的阶段求解下也可较好，因此“负起点必错”没有依据。

无惩罚在 Oracle 下较差，尽管非惩罚目标可以更低、连续解能量更小。未正则化的自由 gain 联合松弛有尺度退化；真实代码保留 1e-8 稳定项，不能把数学上的退化直接等同于有限程序发散。gain、norm、QPSK 距离与符号准确率分别报告。

![Oracle accuracy](figures/oracle_accuracy_and_paired_intervals.png)

![Stage budget](figures/stage_depth_and_budget.png)

![Trajectory](figures/oracle_continuation_trace.png)

轨迹示例固定为首个测试种子 9999、-4 dB，记录的是阶段结束点，连接线不意味着每个内层迭代均被画出。lambda/gain 改变时目标也改变，不能把跨阶段的 F 曲线当作固定目标的单调性证明；PG mapping 标注为最后一步更新前的映射。

## 4. 时延 EXPP：已知与估计调制分开

| 诊断 | Delay MAE | Hit (%) | Mod Acc (%) | Conditional (%) |
| --- | --- | --- | --- | --- |
| native_known | 0.917 | 36.500 | 74.289 | 94.648 |
| positive_known | 1.278 | 34.500 | 69.526 | 94.992 |
| convex_negative_known | 0.348 | 86.750 | 90.688 | 94.754 |
| none_known | 1.131 | 36.417 | 71.187 | 94.682 |
| fixed_known | 1.411 | 32.250 | 68.129 | 95.809 |
| convex_negative_restricted_known | 0.526 | 88.250 | 90.739 | 94.754 |
| native_estimated | 1.411 | 32.250 | 68.129 | 95.809 |
| convex_negative_estimated | 1.411 | 32.250 | 68.129 | 95.809 |

负 gamma 初值是 -1.1||v||²，足以使 ambient Hessian 正定；该条件在单纯形上是充分条件，不声称最弱必要条件。全单纯形与 gate-restricted 投影分开标注。负起点会暂时把质量分布到相关门控外；仅将 v 置零并不等于限制 u 的支撑。

对 gamma>=0，三角不等式给出最大值 `max_k |v_k|²+gamma`，在最佳相关顶点达到。已保存 `delay_closed_form_audit.jsonl`，只核算原输出的目标差，不新增或选择一个部署接收机。已知真实调制时，凸化起点明显改善原有限迭代结果；估计调制时，所有这些控制的最终索引都与固定 v 的直接最优顶点一致，却仍常是错误的粗窗口。解决固定子问题不等于解决未知调制的联合问题。

![Delay gate](figures/delay_convexification_and_gate.png)

## 5. 完整盲同步 EXPP-I

| 设置 | Delay MAE | Hit (%) | Mod Acc (%) | Conditional (%) |
| --- | --- | --- | --- | --- |
| v3_reference | 1.205 | 73.083 | 82.155 | 97.367 |
| current_feasible_budget100 | 1.282 | 71.417 | 81.277 | 97.381 |
| zero_selected | 1.099 | 74.750 | 83.096 | 97.291 |
| negative_selected | 1.282 | 71.417 | 81.277 | 97.381 |
| no_penalty_selected | 0.751 | 77.917 | 84.175 | 95.104 |
| best_validation_selected | 1.099 | 74.750 | 83.096 | 97.291 |

别名：`current_feasible_budget100` 与本次负起点赢家相同；`best_validation_selected` 与零起点赢家相同。未把别名当作独立方法或独立数据。所有可比研究变体每候选 100 次调制梯度，冻结 V3 每候选 120 次；新控制还有共同选定的时延初始化与可行初值，不能把所有相对 V3 的变化都归因于 lambda 起点一个因素。

各方法共同命中集合：{'n': 770, 'accuracy_percent': {'v3_reference': 98.14975649350649, 'current_feasible_budget100': 98.09456168831169, 'zero_selected': 98.08116883116882, 'negative_selected': 98.09456168831169, 'no_penalty_selected': 97.09496753246754, 'best_validation_selected': 98.08116883116882}}。自己的命中子集与共同子集不是同一估计对象。

无惩罚在这条完整流水线上优于冻结 V3，却在 Oracle 下较差，说明它同时改变窗口评分/选择与调制恢复。旧存档的无惩罚 87.17% 使用旧的 raw 初值、120 步与原时延程序；本次验证选定 100 步可行初值控制不是同一配置，不能混用数字。没有依据最终测试结果更换任何配置。

![Blind](figures/blind_expp_i_metrics.png)

## 6. EXPP-II：assignment 约束与脉冲窗不同

下表主视图均保留实际方法的物理读出，历史 native port 包含不同的 alpha、初始化和预算；公平对照必须同时看 common physical decoder。每个 SNR 的主视图、共同物理解码和不具物理窗口保证的 relaxed assignment 诊断均保存在 `window_all_views_per_snr.csv`。后者的 row-support peak 只是代理起点。

| 方法 | Delay MAE | Hit (%) | Mod Acc (%) | Conditional (%) |
| --- | --- | --- | --- | --- |
| v3_reference | 1.205 | 73.083 | 82.155 | 97.367 |
| W_PPM | 105.573 | 7.333 | 45.121 | 97.962 |
| W_PPM_TV | 1.411 | 32.250 | 68.129 | 95.809 |
| W_PPM_TV_ORDER | 1.411 | 32.250 | 68.129 | 95.809 |
| W_ORIGINAL_MATCHED | 1.411 | 32.250 | 68.129 | 95.809 |
| W_ORIGINAL_NATIVE_PORT | 0.886 | 61.500 | 80.972 | 97.072 |
| ONE_D_MATCHED | 1.411 | 32.250 | 68.129 | 95.809 |
| W_PPM_HARD | 1.411 | 32.250 | 68.129 | 95.809 |

| 方法 | 平均 h(W) | 碰撞率 | 硬支撑段数 | 硬相邻逆序 | 到连续窗距离 |
| --- | --- | --- | --- | --- | --- |
| v3_reference | 0.000 | 0.0000 | 1.000 | 0.000 | 0.000 |
| W_PPM | 1245.370 | 0.9181 | 25.225 | 141.607 | 19.238 |
| W_PPM_TV | 75.399 | 0.0000 | 1.000 | 0.000 | 1.558 |
| W_PPM_TV_ORDER | 22.253 | 0.0000 | 1.000 | 0.000 | 0.495 |
| W_ORIGINAL_MATCHED | 0.000 | 0.0000 | 1.000 | 0.000 | 0.000 |
| W_ORIGINAL_NATIVE_PORT | 0.000 | 0.0000 | 1.000 | 0.000 | 0.000 |
| ONE_D_MATCHED | 0.000 | 0.0000 | 1.000 | 0.000 | 0.000 |
| W_PPM_HARD | 0.000 | 0.0000 | 1.000 | 0.000 | 0.000 |

PPM-only 产生非连续、乱序及碰撞，优化的相关分数不是实际合法脉冲窗口恢复率。增加 TV/order 限制了硬列选择，但连续 W 仍可具有非零 h 和非零连续窗距离；硬支撑一段、无逆序并不证明软矩阵本身已经合法。`W_PPM_HARD` 是所选结构化 W 的确定性最近连续窗投影，不是一个额外独立优化器；本协议原本已用共同硬窗口反馈调制，其物理性能相同是设计结果。

硬投影最大化 `sum_j W[k+j,j]`，是 Frobenius 最近的合法 P_k，但不保证最接近真实 k。结构化 W、历史 matched 及一维 matched 的最终 k 在全部测试记录上与共同初始 STCI 相同。历史 native port 的最终 k 也全部等于它自己的初始粗定位；其粗定位命中 61.5%，不同于 production valid-window STCI 的 32.25%。共同 alpha=6 解码得到 80.25%，自己的历史相位程序为 80.97%，不能据此声称 W 带来定位提升。不能进一步断言所有中间迭代都未移动；现有直接结论是最终窗口未变。

源论文的 PPM h=0/误差界不包含连续性或时间顺序，且本次验证权重远低于保守充分 exactness 界。TV 在连续域可以偏向弥散质量；order 项对某些合法窗口的凸混合也为正。这些是被测雷达扩展的限制，不是原论文定理的反例。只实现物理 kappa=1；一般 SAM 的 capped projection/小型 kappa=(2,1) 检查另行通过，不把多选样本矩阵冒充当前脉冲模型。

![Window](figures/window_common_physical_metrics.png)

![Geometry](figures/window_structure_diagnostics.png)

![Counterexamples](figures/ppm_geometry_counterexamples.png)

代表矩阵固定为每个 SNR 的首个种子 9999，没有挑成功例。图中为 log10(max(W,1e-8))，真实矩阵没有被阈值化；PDF/EPS 内的热图是栅格层，所有原始浮点矩阵以 sparse CSC 无损保存，曲线/文字是矢量。

![W low SNR](figures/W_matrices_snr-4.png)

![W high SNR](figures/W_matrices_snr6.png)

## 7. 目标下降与历史控制

正确研究实现使用包含 PPM/TV/order 的二次上曲率主化；数据项 Hessian 为负半定，因此其正向上曲率界可小于梯度 Lipschitz 范数。两者在日志中分开，未把漏掉项的分母称为完整 Lipschitz 界。所有受检固定阶段下降均通过。

历史控制的同一 penalty 步目标上升次数：{'W_ORIGINAL_MATCHED': 8256, 'W_ORIGINAL_NATIVE_PORT': 12068}。这些控制保留错误共轭、缺少完整 penalty 步长项及 FISTA/单步 penalty 更新；不能拿其结果否定正确的 EXPP-II 理论，也不能把所有非单调现象单独归因于某一个缺陷。

W 目标采用含常数 M 的 h 形式，与源 Eq.(11) 在固定 lambda 下等价；跨 lambda 的常数也变化，不能直接比较不同阶段 F 的高低。phase F=f-lambda_repo||m||²/2 与 W 的正 h 惩罚不是同一归一化。后 AM 原始分数、固定子问题终值和硬投影前后数值均分开标注。

## 8. 时间、梯度和内存

主测试日志给出全部 1200 记录的观测时间，Oracle/blind 为 8 个单线程 CPU worker，W 为同一 RTX4090 上 4 个并发进程。它们包括诊断开销，不被当作独占设备的单帧延迟。另用预先固定的 12 个验证代表（每 SNR 首两个种子）进行串行、无阶段日志计时；这是小样本延迟 pilot，不宣称硬实时 P95 保证。无阶段日志的最终结构/目标读出仍保留。

| 串行窗口程序 | n | Mean ms | P50 ms | P95 ms |
| --- | --- | --- | --- | --- |
| ONE_D_LEAN | 12 | 52.967 | 52.605 | 57.993 |
| W_PPM | 12 | 270.291 | 274.854 | 295.171 |
| W_PPM_TV | 12 | 283.096 | 281.518 | 310.130 |
| W_PPM_TV_ORDER | 12 | 306.620 | 302.273 | 341.161 |
| W_ORIGINAL_MATCHED | 12 | 269.825 | 270.024 | 293.891 |
| W_ORIGINAL_NATIVE_PORT | 12 | 880.694 | 874.859 | 948.507 |
| ONE_D_MATERIALIZED_DIAGNOSTIC | 12 | 213.295 | 214.505 | 221.391 |

`ONE_D_LEAN` 不为报告额外构造 N×M 矩阵，是低维程序的正确时间参考；`ONE_D_MATERIALIZED_DIAGNOSTIC` 单列该诊断成本。历史 port 利用单位参考下的解析三对角最大特征值，不代表 MATLAB 重复 eig 的运行时间。

变量本身：W 为 1,024,000 个 real64（7.8125 MiB），u 为 2881 个 real64（约 22.5 KiB）；一维程序还使用约 14.07 MiB 的复滑窗 Y，因此不能把 22.5 KiB 冒充其总内存。GPU peak allocated 逐调用重置统计，不含全部驱动上下文；CPU RSS 是 worker/进程高水位，包含运行库与先前计算，不是隔离的变量内存。每个 SNR 的实际峰值与梯度计数在资源 CSV；向量梯度与百万变量矩阵梯度不能被当作等 FLOP。

## 9. 完整性核验与产物索引

- 120 个旧文件 SHA-256 完全一致：默认源代码、旧实验、checkpoint 和稿件保持原样。
- 50400 份 Oracle 输出、1,672,800 个 Oracle 轨迹条目核对通过。
- 7200 份盲同步输出核对通过，冻结 V3 逐记录重现旧结果。
- 9600 个 W 均经独立稀疏几何检查，共同物理解码与 soft 解码逐矩阵重算；1,216,800 条 W 轨迹核对。
- 汇总配对准确率 CI 独立重采样种子簇核算。

| 产物 | 位置 |
|---|---|
| 精确原论文/文本/哈希 | `research/references/` |
| 理论/代码/公式/定理对照 | `research/expp_source_audit.md` |
| 预定义参数 | `research/diagnostic_protocol.json` |
| 最终测试前参数锁 | `validation_lock.json` |
| 默认/旧产物保护清单 | `default_snapshot.json` |
| 原始验证输入 | `validation_inputs.npz` |
| Oracle 原始 JSONL、全部阶段/增益轨迹、最终连续变量 | `oracle_validation/`, `oracle_test/` |
| 延时 known/estimated 全记录、分布和阶段 | `delay_validation/`, `delay_test/` |
| 盲同步全记录、候选终值和胜出候选轨迹 | `blind_test/` |
| 全尺寸 W 每记录/每方法/每阶段、全部最终矩阵、三种相位读出 | `window_validation/`, `window_test/` |
| 低维目标闭式核算（非部署方法） | `delay_closed_form_audit.jsonl`, `delay_closed_form_summary.json` |
| 串行时间原始样本 | `serial_benchmark/raw.jsonl` |
| 完整每-SNR数值/目标/资源 | 本目录所有 CSV |
| PDF/EPS/PNG | `figures/`, `figures/manifest.json` |
| 核验 | `verification.json`, `delay_and_resource_verification.json` |

## 10. 边界与未解决问题

- 只验证原来的单脉冲、零脉内多普勒、正实模拟 gain 和复高斯噪声；未验证多径、杂波、硬件非理想或实测数据。
- 验证 W 只有 10 个独立种子跨六 SNR；权重网格/阶段预算有限，且没有达到保守充分 exactness 权重，不能把负面结果外推为所有 W 方法都不可能有效。
- 不给有限 PG/MM/交替程序套用全局最优证明。固定 gain 的凸性不等于自由 gain 联合问题凸性。未正则化自由 gain 存在尺度退化，保留原稳定更新但不悄悄修改模型。
- 序列顺序/连续性扩展是雷达模型候选，不是原论文 PPM/SAM 定理。当前 order 对合法窗口凸混合的惩罚也是限制。
- 历史 MATLAB control 是明确的算法 port，不是 bitwise MATLAB 执行，也不是预算/初始化完全相同的公平组。
- 单帧矩阵图和轨迹固定第一种子，仅作解释，不宣称代表全部测试总体；所有总体结论使用完整记录。
- 稿件和默认 V3 的更新等待用户审阅本报告，本次不做部署或论文结论替换。

## 复现与引用

所有 runner 拒绝覆盖已有目录。`COMMANDS.txt` 给出完整顺序；可设置 `EXPP_DIAGNOSTICS_OUTPUT` 到新的独立目录重跑。参数应先用独立验证选择并提交锁，才运行最终测试。

原论文依据：Junbin Liu, Ya Liu, Wing-Kin Ma, Mingjie Shao, Anthony Man-Cho So，*Extreme Point Pursuit—Part I: A Framework for Constant Modulus Optimization*；*Part II: Further Error Bound Analysis and Applications*。使用作者网站的精确 PDF，不猜测未印出的 journal/DOI 字段。[Part I](https://www1.se.cuhk.edu.hk/~manchoso/papers/expp_pt1-TSP.pdf)，[Part II](https://www1.se.cuhk.edu.hk/~manchoso/papers/expp_pt2-TSP.pdf)。

工具说明：paper-lookup、scientific-critical-thinking、sympy 的过程指导引用 Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, Aubrey M. Brueckner (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*, [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065)。元数据于 2026-11-13 核对当前 v2；这是工具归因，不是本方法理论或效果证据。
