# A1 验收报告（仅代数检查与微型计时）

基线 `0141afb826652b51e7fb74ae13fa4520f812160b`；工作区初始干净，fetch 后快进更新，无 reset/force-push。仅执行 A1，**不是整套基线或正式实验完成**。

## 已交付

统一三路径全记录目标、实际参考能量分母的精确增益消去、可序列化结果/输入哈希/配置哈希/随机状态、显式状态与合作式预算；M≤7 完整联合枚举与公共旋转约简；固定增益四状态 DP、多初始化 AM-DP；逐采样联合整数 GA；小尺寸完整时延包装和只读 EXPP-I 适配；有限计时及 HMO 原文映射。

接口边界：AM-DP 的 `solve_window` 是显式固定窗口入口；盲搜索由完整扫描驱动器提供。扫描 A1 安全范围 M≤32、L≤64，截断结果标记 complete_scan=false。不会运行 N=3200 的全时延 sweep。GA 不引用枚举或 Proposed。默认暖启动为观测能量粗定位＋四次方相位补偿和直接四态判决；多启动与种群初始化全部计费。默认 AM-DP 两个起点，不把退化零增益作为唯一策略。

## 实际测试

命令：`PYTHONPATH=.:src python -m pytest research/taes_baseline_redesign/tests -q`。使用 `/home/gzh/miniconda3/envs/radardiffusion/bin/python`，最终 **70 passed**，控制台保存在 stage_a1_pytest.txt。

运行 `python -m research.taes_baseline_redesign.acceptance` 生成 stage_a1_checks.json；其文件访问审计钩子禁止打开 results/checkpoints。所有输入是独立固定种子的代数数组，不调用仿真器，不读取性能测试信号或预测。

- 三条共同目标路径最大误差：1.776e-15。
- 固定增益 DP 对完整枚举最大差：8.882e-16；测试含 M=1…7、非单位模参考、零增益/零观测、平局、固定增益不能强制首符号为1。
- 公共旋转约简的联合枚举目标差：0.000e+00。M=1…7 各自检查全部合法时延，不是局部候选枚举。
- AM 条件更新轨迹最大增加：1.776e-15；输出增益与最终硬序列精确 LS 拟合一致。测试覆盖数值单调性失败分类、序列稳定、预算截断和多初始化计费。重复状态检测已实现，但不声称有限状态自动保证所有设置有限步收敛。
- GA seeds 0…4 的重放与可行性均通过，精英历史最优不恶化；对本次微型样例的最优性差距为 [6.512213, 7.175965, 12.525869, 5.806617, 6.10098]。差距非零如实保留，不构成实现失败，未调用枚举补齐。
- 完整扫描覆盖、指定顺序验证、截断覆盖率、无可行输出、预算内 incumbent 及原 EXPP 输出逐项一致检查通过。

## 计时接口

运行 `python -m research.taes_baseline_redesign.profiling --output <报告JSON>`；启动前设 OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1。CPU `Intel(R) Xeon(R) Gold 5317 CPU @ 3.00GHz`，绑定逻辑 CPU 0；版本、线程库信息和内存测量口径见 stage_a1_profile.json。无 JIT、模型或 checkpoint 加载。每项预热1次、测量3次；输入生成、导入、读盘及写日志排除；初始化和结果构造计入调用时间。内存另一次调用使用 tracemalloc，未跟踪的原生分配及子进程不包含，进程 RSS 为生命周期高水位而非每算法独占峰值。

| 有限调用 | N/M | 均值/P50/P95 ms |
|---|---|---|
| am_dp | 12/5 | 2.080 / 2.048 / 2.188 |
| ga | 12/5 | 1.697 / 1.707 / 1.719 |
| expp_window | 12/5 | 2.844 / 2.866 / 2.924 |
| small_scan | 12/5 | 9.896 / 9.889 / 9.936 |
| am_dp | 3200/320 | 11.684 / 11.631 / 11.852 |
| ga | 3200/320 | 2.001 / 2.013 / 2.015 |
| expp_window | 3200/320 | 3.653 / 3.640 / 3.692 |

这些配置预算不同，DP 是解释器实现；**不能据此宣称算法速度优势或锁定正式预算**。没有六 SNR 性能比较。原生 EXPP 调用为不可抢占内核，时间预算在调用边界合作式检查，可能超出一个内核的时间；工作量按已完成原生循环记录。硬 work limit（函数评价/DP工作量/扫描数量）与时间预算不是同一种保证。

函数评价计数指共同 full/profile 评价；DP 回溯目标核验单独记为 dp_cost_checks，转移数/状态数/DP调用数另列；原生梯度数与线搜索数独立记录，缓存精英沿用的适应度也单独计数。所有计数不是“统一迭代次数”。时间记录的 initialization/solve 为互斥阶段，另有 overhead。

## EXPP 与 HMO 的范围限制

只读适配调用原 `ls_expp_i`、`m_sign_init`、`hard_quantize`；默认2个gain pass、每pass60步，保留原1e-8稳定项和最终量化位置。原生增益、连续输出与外部无稳定项的精确硬判决 gain 分开保存。不能把内部稳定增益当成精确消元，也不改变 Proposed 内部排序。实际论文入口是 `TAES_FINAL_PRESET`（direct_argmax＋regularized）；历史 `solve_joint` 默认仍是 native_expp＋raw，不能混用。A1 未实现 Proposed/CNN 正式统一适配器，属 A2。

HMO 映射见 HMO_IMPLEMENTATION_MAP.md，涵盖原式(6)–(31)和Algorithm 1/2。梯度尺度、差分端点、Algorithm 2 的 t<Tmax、线搜索索引/常数、同伦序列、零分母/重启及硬判决仍待原PDF复核和研究审查。A1.6 的 PASS 仅表示映射交付，不表示 HMO 已复现；无 hmo.py 假实现，无正式 HMO 性能实验。

## 分批提交与保护

目标/接口 `b6685be`；AM-DP `88f010a`；GA `18fd9b8`；扫描/计时 `7df24a5`；验收补充（包括输入身份追溯）见本报告所在提交。

A1.0、A1.1、A1.2、A1.3、A1.4、A1.5、A1.6映射交付、A1.7：PASS。HMO 的正式实现和未决数学细节为 A2 待审，不作为 A1 已验证项。

全部 720 个基线文件流式哈希复核不变；论文、默认算法、仿真器、checkpoint、历史数据和两个原计划文档均未改动。main、两条W研究线的本地/远端引用与初始快照一致；联合W分支本地原本不存在，未创建。详见 protection_baseline.json 和 stage_a1_protection.json。原数据只做原始字节哈希，不作解析。

完成后正常推送当前 TAES 分支，保持 PR #1 Open/Draft/未合并。**在此停止，等待 A1 审查；未进入 A2/B/C/D。**
