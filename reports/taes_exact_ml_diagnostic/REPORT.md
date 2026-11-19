# TAES 有限 Exact-ML 诊断：Stage A/B 交付与 Review 建议

起点`74b9694cfdcbddb1675dcc8b4c6729691405fb53`，工作分支`refactor/taes-paper-and-cleanup`。

**Stage A/B完成，停在作者Review门槛。** 未修改论文或冻结实验，未实现B1/B2/B3/B4、Branch-and-Bound、分段先验、blockwise oracle或Joint W–m算法，未运行正式测试。标题中的论文最终完善不被解释为本轮改写授权。

## 结论：有条件Go保留独立诊断，不直接进入论文主表或正式测试

本实现已正确解决所声明的alpha=0离散Profile-ML，M320无剪枝完整扫描在本机约1.17–1.20s，计算成本没有构成当前诊断的阻塞。不需要也没有理由为本轮自行补做B1。

建议保留数学推导、实现和结果，供作者审查是否另行预注册“正则化与纯数据拟合的区别”这一科学问题。**不建议直接当成Proposed的同目标全局解、严格解调上界或新增主表算法**。alpha=6的先验和gain约束都影响目标；当前验证仅两个历史seed簇、一个SNR，也没有评估新的确认集恢复性能。若作者认为该区别值得进入论文，须另行批准协议，本轮不执行。

## 1. Stage A

277项独立测试通过，相关回归总计458项通过。M1..8完整4^M枚举，保存256个增益模型实例、2796160个枚举候选的对照；最优分数最大相对误差4.61e−16，全部返回序列属于枚举数值最优集合。零分量、重复事件、退化区间、并列最优、公共旋转、增益、完整残差及全部时延排序均通过。

14个正实近边界/极弱分量实例选取的代表与容差内枚举首代表不同，已逐例披露，未伪称256个代表都相同；没有用枚举输出修补Phase Sweep。详细[Stage A报告](STAGE_A_REPORT.md)及[推导—代码映射](../../research/taes_baseline_redesign/samplewise_exact_ml/DERIVATION_AND_MAPPING.md)。

## 2. Stage B资源结果

仅8个验证条件观测，每方法三次计时，共84次；尺寸M160/M320分别遍历L1441/L2881。输入使用历史validation，M160通过原配置接口生成独立尺寸变体，详见[输入审计](VALIDATION_AUDIT.md)。不同M同时改变了bandwidth/fs，不能作纯尺寸信号控制。原观察数据不称为未见测试集。

以下为每组两个seed×三次计时的经验mean/P50/P95，单位秒；不是六个独立信号，不是Bootstrap区间：

| M/物理相位 | Exact复增益 | Exact正实增益 | Proposed(alpha6) | Full-delay EXPP-I(alpha6) |
|---|---|---|---|---|
|160/正实|0.454/0.448/0.483|0.089/0.090/0.090|0.092/0.091/0.096|4.920/4.848/5.235|
|160/随机相位|0.493/0.456/0.631|不适用|0.093/0.093/0.096|4.783/4.724/5.066|
|320/正实|1.166/1.156/1.218|0.378/0.254/0.802|0.743/0.419/1.981|10.858/10.997/11.414|
|320/随机相位|1.201/1.174/1.284|不适用|0.174/0.169/0.212|10.750/10.726/10.986|

M320复增益相关构造均值正实14.80ms/随机4.52ms，内层求解1151.08/1196.33ms；M160对应1.85/1.73ms与451.52/490.88ms。所有阶段mean/P50/P95、峰值及增量内存见[完整资源表](stage_b/RESOURCE_TABLE.md)、[CSV](stage_b/summary.csv)、[JSON](stage_b/summary.json)。没有剔除相关构造、Proposed或正实闭式求解中的慢运行。

采样进程RSS均值：Exact复增益约40–41MiB(M160)、51.6MiB(M320)，相对起点增量约4.7–5.0/16.2MiB；Proposed约43.3–43.5/104–105MiB；Full-delay参考约170–172/235–236MiB。完整P50/P95与OS高水位在JSON/CSV，不能用这些数值直接宣称内在算法内存优势：Full-delay适配加载Numba/JIT辅助库，Proposed/STCI与本实现的数组构造不同。1ms采样也可能漏掉短峰，进程高水位包含导入/warmup，均非隔离分配器峰值。

环境：Xeon Gold5317，Python3.11.15、NumPy2.2.6、SciPy1.15.3、Numba0.68.1，单线程、逻辑CPU0绑定，CPU执行，无MATLAB/GPU依赖。每个worker记录实际数值库线程配置及setup/warmup。共享主机调度波动明显，尤其M320正实条件，不能据这张小表给出论文级通用速度优势结论。

## 3. 完整扫描、重放及目标审计

84/84运行完成，无失败、超时或部分扫描。24次复增益扫描各窗口恰一次Sweep，共51864次；另24次计时外的获胜窗口轨迹重建明确单列，进程实际总调用51888次。12次正实扫描共25932次闭式窗口求解。没有任何上界排序、剪枝或遇到好分数后提前退出。

28组“记录×方法”三次输出确定性重放通过；全部输入哈希、硬QPSK可行性及扫描数量通过。重建最大增益误差7.11e−16，完整记录残差重算误差0。复增益Exact-ML的数据残差不高于同记录上alpha6方法返回解的数据残差，这只是alpha0目标的可行解比较，不是解调正确率或alpha6目标上界。见[审计JSON](stage_b/audit.json)。

每个run有原始JSON/NPZ及worker日志：保存所有窗口的分数/增益/硬序列/耗时/区间数，获胜窗口的相位事件支持曲线，以及参考的窗级目标与incumbent轨迹。原生产PG逐梯度日志未增加。正实gain约束与复增益约束分开，不能把它们的gain-profile目标混称为同一统计问题。

## 4. 保护、清理与交付位置

- [源代码及复现入口](../../research/taes_baseline_redesign/samplewise_exact_ml/README.md)
- [Stage A完整证据](stage_a/gate.json)、[458项回归日志](regression_tests.txt)
- [Stage B协议、输入身份及源码锁](stage_b/input_manifest.json)、[运行状态](stage_b/completion.json)
- [清理审查](CLEANUP_REVIEW.json)：没有确认可删的临时源文件/重复脚本，因此删除0个。所有历史实验、报告、checkpoint和复现材料保留。
- [保护审计](PROTECTION.json)：原跟踪文件SHA与保护分支refs保持基线值，新文件仅限research/taes_baseline_redesign/及reports/taes_exact_ml_diagnostic/。

同步后的.gitignore让3个Nov13旧LaTeX日志重新显示为untracked，内容未改、未删除、未提交。没有编译或修改论文PDF。最终只推送TAES工作分支，不合并PR#1，不重写历史。

**当前停在Stage C Review：没有新正式测试集、没有新SNR性能实验、没有论文改写或主表/附录扩展。**

过程方法引用（仅报告，不加入论文）：Kassis, Agarwal, He, Patel, Brueckner (2026), [Scientific Agent Skills](https://arxiv.org/abs/2609.00065)。2026-11-17核对当前arXiv记录，用于审查过程，不作为Exact-ML数学或性能证据。
