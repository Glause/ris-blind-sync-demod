# TAES 独立基线完整周期：作者审查报告

日期：2026-11-17。锁定 ID：`4f604720fec2`。起点：`416f584`。

本轮正式执行和冻结统计均已完成；论文未修改。结果支持当前配置相对本轮 GA/AM-DP 的性能优势，但不支持“在所有独立方法、所有指标或所有 CNN 泛化条件下全面领先”的主张。Full-delay EXPP-I 在匹配子集上有略高的 pooled hit；positive-only CNN 对随机相位的泛化明显失败。GA 超参数选择的独立验证波形覆盖有限，比较不能被推广为所有 GA 配置的上限。

## 1. 交付入口与执行范围

结果根目录：[campaign_4f604720fec2](../../../results/taes_baseline_redesign_campaign_4f604720fec2/)。优先阅读：

- [完整数字与区间总表](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/FINAL_REPORT.md)、[六 SNR 全量主表](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/MAIN_RESULTS_CI.md)。
- [匹配完整扫描子集](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/MATCHED_SCAN_CI.md)、[全部机制消融](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/ABLATIONS_CI.md)。
- [CNN 三初始化稳定性](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/CNN_STABILITY.md)、[CNN 修正成功和伤害计数](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/cnn_harm_success.json)。
- [每个优化器 seed 的结果](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/optimizer_seed_results.csv)、[所有状态](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/RUN_STATUS.md)、[固定窗口逐记录对照](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/fixed_window_solver_records.csv)。
- [候选召回与失败分解](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/candidate_recall_failure.json)、[基线逐记录失败比较](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/failure_cases.csv)。
- [完整资源/工作量/条件分母 JSON](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/summary.json)、[阶段计时](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/runtime_components.csv)、[预定主要统计检验](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/primary_tests.json)。
- [图像目录](../../../results/taes_baseline_redesign_campaign_4f604720fec2/analysis/figures/)：25 组 PDF/EPS/PNG，包括主结果、扫描子集、六类消融、预算、memory/coverage、候选召回、固定窗口和单记录图。

| 项目 | 实际完成范围 |
|---|---|
| Python NLP | SciPy 1.15.3 `trust-constr`，解析梯度、精确稀疏 Hessian、稀疏 LinearConstraint 菱形；不是端到端盲接收机 |
| 全尺寸与数学门槛 | 165 tests passed；DP/AM JIT 与参考实现一致；稀疏 Hessian 含 M=320；小尺寸 SLSQP 凸阶段交叉检查 |
| 数据 | 6 SNR ×200 record seeds ×2 配对增益条件，共2400观测；只有200独立 record-seed 簇 |
| 全量正式比较 | Proposed、GA 五优化器 seeds、MF、STCI-only、STCI+LS、两家族 CNN 各三个初始化 |
| 预算扫描 | AM-DP 五 seeds、Full-delay EXPP-I 均在全部2400观测上运行低/中/高预算，保存实际 coverage |
| 自然完整扫描 | 预先锁定每SNR/相位78条，共936观测；AM-DP 五 seeds，EXPP-I 一次；均遍历全部2881合法时延 |
| 固定窗口 NLP | 预先锁定每SNR/相位3条，共36观测；原PG与trust-constr，同窗口/初值/数值λ路径/增益公式；四档资源运行 |
| 机制 | 21个预定命名配置（含相同配置别名），每个2400观测；六因素逐一改变 |
| 诊断 | 全量 Oracle、own/common-hit、三轮 recall/failure、CNN fix/harm、固定验证记录定性图 |
| 统计 | 10000 bootstrap，seed1729；record-seed聚类；8项预定 pooled co-primary 检验 Holm FWER0.05 |
| 不可用 | cyipopt/IPOPT 不可用；旧 CNN 训练 wall-clock 无原始记录，明确 unavailable；未重训、未伪造 |

这里“自然完成”是相应有限算法定义的完成，不表示联合全局最优。固定增益四态 DP 的条件精确性不传递为联合增益/序列/时延问题的全局最优性。

## 2. 冻结与新测试数据

`a487949` 提交了代码 SHA、预算、配置、checkpoint 身份和新 seed 列表，推送后才生成测试数组；`e1b12ec` 保存原始信号与全量 base/CNN/Oracle/消融输出。test seeds 唯一选择为1001000–1001199，没有尝试多个区间按性能选集。

历史审计保留工作区文本、所有可达 Git 历史文本及 JSON seed 范围的证据；没有将已观察的9999/120000/130000系列称作新确认集。配对随机相位只旋转干净脉冲，truth、noise、distance 保持原实现；数组与压缩文件各有 SHA。统计程序再次核对全部2400输入文件。

已有六个 checkpoint 的 dataset SHA、checkpoint SHA、2040/360 record-level 分割与训练 provenance 通过。固定同一家族的三个初始化平均是性能摘要，不是三网 ensemble，也不在测试时按 SNR/相位选家族。

**验证局限必须随结论保留：**原始配置/预算选择只有 validation record seed120000，跨六 SNR/两相位共12条件，独立波形簇只有1。正式实验后按已记录计划补做旧 validation seeds120001–120009、同六个GA/两个AM候选配置的探索性审计，所有候选结果均保留，未更换正式参数。

补充审计中，所选 GA STCI 配置平均准确率59.951%，同资源候选 energy 初始化配置64.958%；这说明配置排序对验证波形敏感，不能把本轮锁定 GA 结果写成充分调优 GA 的能力边界。AM 两配置为71.933%与71.920%。这些只是锁定后的验证敏感性描述，不用于重选或修补正式测试结果。

## 3. 核心结果及解释

以下数值是六 SNR pooled。完整95%区间、每SNR、Own/Common hit及分母见链接表，不能将 pooled 观测数当作独立簇数。

| 全量，每相位n=1200 | 正实 Hit/Accuracy (%) | 随机相位 Hit/Accuracy (%) |
|---|---:|---:|
| Proposed |84.083 /88.264|82.333 /87.442|
| GA，五优化器seed均值 |35.650 /65.043|34.167 /64.789|
| MF + direct slicing |2.583 /33.260|2.917 /33.897|
| STCI-only + direct slicing |35.750 /58.427|34.167 /58.211|
| STCI+LS |35.750 /69.754|34.167 /69.243|
| positive-only CNN均值 |92.972 /91.485|43.944 /70.082|
| phase-augmented CNN均值 |86.528 /90.718|85.667 /90.599|

| 匹配自然扫描子集，每相位n=468、78簇 | 正实 Hit/Accuracy (%) | 随机相位 Hit/Accuracy (%) |
|---|---:|---:|
| Proposed |85.470 /88.986|84.829 /88.949|
| GA，五seed均值 |33.547 /65.462|41.026 /66.916|
| AM-DP，全部2881窗口 |61.752 /74.893|60.684 /74.367|
| Full-delay EXPP-I，全部2881窗口 |85.684 /88.714|85.684 /88.934|

Proposed 与 Full-delay EXPP-I 的准确率很接近，后者 hit 略高；未将这一描述性比较补作新的预定主要检验。主比较 GA 在全量集上、AM-DP 在其锁定子集上，与各自匹配的 Proposed 作配对比较。

八项预定 co-primary 差异方向均有利于 Proposed，Holm p约0.000800；原始p下限由10000次重采样决定，不能写成p=0。GA的正实/随机相位 hit差为48.433/48.167个百分点，accuracy差23.221/22.653个百分点。AM-DP分别为23.718/24.145、14.093/14.582个百分点。逐项95%区间及99.375%保守family区间在primary_tests.json。结论限于锁定配置与上述验证局限。

共同原始离散 full-record objective 一律先硬量化，再精确拟合复增益，含窗外能量与alpha=6相邻差分惩罚。它与真值准确率不是同一评价量。Full-delay EXPP-I用该离散目标跨窗口选择；Proposed保留自身连续正则评分规则，两者并非只差扫描范围。

## 4. 机制消融与失败

- Native delay iteration 与 exact gated argmax 在本轮最终结果相同；原生迭代均值耗时较长。该有限数据上的相同结果不是一般等价定理。
- Regularized score 正实 accuracy88.264%，raw/profile/hard均83.066%；随机相位为87.442%对83.133%。后三者在本轮选窗相同，不据此推导一般等价。
- 无调制惩罚显著退化：正实/随机相位 accuracy53.549%/54.857%；固定terminal为74.304%/73.470%；原homotopy为88.264%/87.442%。
- Top17与H4在部分指标优于冻结Top8/H8；不按此测试结果改参数。三轮相对两轮的 pooled accuracy 增益很小，耗时增加；所有点都报告。
- 第三轮正实失败191条：local generation11、screening66、ranking114；随机相位失败212条：23、78、111。局部候选召回不是最终hit，排序与恢复仍是重要误差来源。
- CNN也会伤害数学解。例如phase-augmented seed0在随机相位1200观测中修复78个hit，同时破坏44个；positive-only seed0修复62个、破坏514个。全部家族/初始化/条件的成功和失败保留，不按记录取最好网络。
- Oracle Window仅给真实时延，正实/随机相位accuracy93.886%/94.100%；仍受有限相位优化及噪声影响，不能作为严格准确率上界。

定性图严格使用测试前固定的验证记录seed120000、−2dB、positive_real：真实k=1432（零基），Proposed误差0、accuracy94.375%；GA seed0误差+1、51.875%；AM-DP seed0误差−1、49.375%；CNN seed0误差0、94.375%。本例CNN没有改善，图中如实相同。全记录横轴上1采样偏移不易目测，数值标签显示偏移，不以此图替代整体统计。

## 5. 通用优化器与计算预算

trust-constr保持alpha=6、原始QPSK菱形、同数值lambda路径、同第四次方初值和增益更新公式。原生m_sign_init含菱形外初值，控制实验保留这一共同起点；通用求解器先恢复可行性，不能把初始点可行性与最终可行性混同。正式解析梯度/Hessian不依赖数值差分。

36个自然资源档NLP运行均尝试全部120阶段，其中8个所有阶段局部正常退出，28个至少一阶段未正常收敛。共4320阶段，81个非成功退出；自然档阶段终点约束违反最大值0。低/中/高预算还保留预算退出以及1个`infeasible_or_numerical`阶段结果。硬判决仍合法，不把正常硬判决掩盖连续不可行或局部非收敛。

固定窗口每相位只有18个观测/3簇，候选窗口可能本身错误。自然档trust-constr accuracy正实65.816%、随机76.719%，匹配PG为66.163%/76.823%；不能从该小规模对照推出通用NLP优劣的一般结论。连续目标只在共同参考增益/末端lambda下比较；原始各阶段保持自己的固定增益/λ记录，不能直接跨阶段比较惩罚目标大小。

CPU：Intel Xeon Gold5317；Python3.11、NumPy2.2.6、SciPy1.15.3、Numba0.68.1；24个绑定物理CPU的worker，每worker BLAS/OMP/MKL一线程。环境及数值库明细见locked_config.json。Numba JIT/模型warmup记录在worker文件，未并入每记录延迟；更早的解释器导入未重构计时。文件读取和真值评价也不算接收机推理。

| 自然执行，单优化器运行的平均时间 | 正实 | 随机相位 |
|---|---:|---:|
| Proposed，全量 |258.13ms|252.26ms|
| GA，全量，每seed |5170.89ms|5162.37ms|
| AM-DP，锁定子集，每seed |1582.15ms|1557.53ms|
| Full-delay EXPP-I，锁定子集 |14350.94ms|14267.57ms|
| trust-constr，固定窗口子集 |22130.92ms|20739.17ms|
| 匹配原PG，固定窗口子集 |5.85ms|5.26ms|

五个优化器seed是五次分别计费的运行，不是一次上述时间就能获得五seed平均性能。自然运行与低/中/高三档分别重新执行，均保留工作量。

NLP的fun/jac/hess是实际回调/API计数；准备共同lambda路径的原PG另需120次梯度更新，其时间已经计入preparation_seconds及总时间。回调内部目标/梯度共同计算还可能产生重复算术，不能将API计数直接当成精确FLOP数。

三预算为160.871/482.612/1608.705ms。时钟是合作式停止，初始化也计费，实际超额保留。GA、AM-DP和EXPP截断情况见RUN_STATUS及coverage；例如高档AM平均coverage约93.5%，EXPP约11.3%，不能把它们都写成全扫描。部分预算运行无可行incumbent，hit/accuracy计0；MAE/objective仅对有输出者计算，并列分母。

自然扫描子集按validation的10800秒/方法投影选择（原字段名含resource_ceiling）。实际自然EXPP调用墙钟累计约3.72小时、AM五seed约2.04小时；前者超过3小时投影。锁定程序未实现方法级累计硬中止，因而不能声称严格守住3小时方法总上限；这些额外耗时如实计入结果，并未免费删去。单线程调用墙钟和并行机器上的实际CPU占用时间也不能完全等同。

Proposed维持固定完整程序，其平均时间超过低档预算，因此**这里不是对所有接收机逐记录严格同硬时限的公平性证明**。报告自然时间、预定rounds消融和通用基线的合作式预算曲线，不夸称所有方法同一低档hard deadline。Numba/NumPy/SciPy实现差异、进程竞争及采样开销均影响速度，不能只凭语言库差异宣称理论复杂度优势。

内存为10ms采样进程RSS及增量，base进程还加载六个CNN；不是每算法隔离allocator峰值，短峰可能漏采。旧CNN训练wall-clock无记录，不填零、不凭epoch估计。feature、inference、redemod、Proposed阶段均值/P50/P95另见runtime_components.csv。

## 6. 正确性、归档及保护

执行前门槛165 tests passed，证据在validation/correctness_gate.txt。Hessian方向有限差分检查M=1/2/4/320、lambda=−30/0/40；rtol/atol2e−7，矩阵对称性精确；M=1..4凸阶段与SLSQP目标差<1e−6。原A1/A2目标、梯度、枚举与随机重放测试一并通过。

独立只读复核从硬序列重建171350个可行输出：full-record objective最大绝对误差1.592e−12、复增益误差0、accuracy误差0；检查48715个有可行输出的扫描的visited/coverage、完整状态、保存的incumbent和条件轨迹单调性。全部2400输入SHA复核。完整检查JSON见analysis/postexecution_audit.json；预算无输出的状态保留，未强行补解。

原始independent JSON/NPZ共约14GiB，lossless tar.xz约2.2GiB。每个archive的每个成员均按原始SHA逐字节验证，原文件本地保留，Git提交压缩档及索引。恢复一条记录：

```sh
tar -xJf results/taes_baseline_redesign_campaign_4f604720fec2/independent_archive/positive_real_-4_1001000.tar.xz -C results/taes_baseline_redesign_campaign_4f604720fec2
```

全档恢复后可按冻结driver的analyse命令在新的分析输出目录复现；现有输出采用exclusive write，禁止覆盖。正式推理/统计所列冻结SHA全部未漂移。冻结之后新增的归档、只读核验和格式化脚本不被正式推理/统计程序调用，不修改估计量或参数。额外旧验证审计单独压缩归档，不混入正式新测试结果。

保存轨迹的粒度须准确说明：trust-constr为同伦阶段及内部回调，GA为每代incumbent，AM为每窗口条件交替目标及扫描incumbent，Full-delay EXPP-I为每窗口最终目标及扫描incumbent，Proposed为每轮候选评分与选窗。原生PG没有逐梯度步连续目标日志；不能将窗级/轮级记录描述成其完整逐梯度轨迹。本轮未改原生求解器增加此类日志。

766个起点已跟踪文件中，只有research下ga.py发生已有文件变更（新增显式观测STCI初始化选项，原默认energy及数学目标保留）；src、仿真器、论文、既有数据、checkpoint、PDF/图像全部保持SHA。main与两个受保护W分支ref核对不变；PR#1只读核验为Open、Draft、未合并，未调用PR写操作。

## 7. 待作者审查事项

1. 决定是否采用上述独立基线和明确的扫描/优化器角色；不再用历史receiver版本作独立baseline。
2. 审查验证波形覆盖不足及GA初始化敏感性，避免将本轮有限GA设置描述为最强或普遍基线。
3. 决定如何如实表述Full-delay EXPP-I接近或略好hit、Proposed的计算折中，以及CNN相位泛化失败。
4. 明确全扫描子集、固定窗口3簇、合作式预算/RSS采样、缺失训练时间等限制，不能隐去。
5. 若后续希望更充分调参或严格逐记录硬时限比较，需另行锁定验证设计与新的确认协议；本轮不依据已打开测试结果补调或改写结论。

本轮停止于交付研究结果，未更新论文。Scientific Agent Skills方法引用：Kassis、Agarwal、He、Patel、Brueckner (2026)，https://arxiv.org/abs/2609.00065 ；未添加到论文参考文献。
