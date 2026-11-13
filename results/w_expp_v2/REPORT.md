# Structured W-EXPP-II v2：完整实验报告

本轮结论：**不建议把当前结构化 W-EXPP-II 作为独立主算法或性能贡献纳入论文。**
结构化窗口凸包、惩罚的精确拉回及误差界可以作为理论说明/附录与负面消融保留。
本轮不修改默认 V3 或现有稿件，也不从测试消融中另选一个赢家。

## 1. 数学结论及适用范围

完整证明见 [THEORY.md](../../research/w_expp_v2/THEORY.md)。两篇精确作者 PDF 的哈希在 `sanity.json`；原件位于 `research/references/`，没有重新下载或修改原件。

- `W=T(u)=sum u_k P_k` 是合法窗口凸包的精确一维参数化，`T*T=M I`。变量数为 L=2881；没有额外表达能力。
- `G_kl=(M-|k-l|)_+`，`h(u)=M+u^T G u-2M||u||²`；归一化 `pW=h/M=r+2 sum_(k<l)(1-|k-l|/M)_+ u_k u_l`，`r=1-||u||²`。
- h 的零点恰为合法窗口顶点。对 L>=2，`c_min=2M-min(M,L-1)`，已独立证明锐界 `dist(u,E)<=sqrt(2)h/c_min`、`dist(W,S)<=sqrt(2M)h/c_min`，半质量最远两窗取等号。
- 已证明在 C 上最近 PPM 可取同一个全局 shift，因此 `dist(W,PPM)=dist(W,S)`。这补足原 Part-II 界在新约束/新目标集上的适用性；实际使用的是上面的更强独立界。
- 泛化的 Lipschitz 目标有相应充分 exact-penalty 阈值。当前固定调制相关目标更简单：**所有正惩罚的全局最优窗口都等于最大相关峰**，Direct Search 给出闭式解；lambda=0 也总有最优顶点。
- 额外项惩罚相近窗口的混合更重。它改变有限步路径，不增加全局统计信息，也不是连续性正则。
- 梯度、Hessian、投影、MM 上界、局部极小点顶点性质、固定参数 PG 的下降/驻点极限以及 O(N+L log L) 每步复杂度均已推导。结构化惩罚的切空间 Hessian 可不定，负起点一般不能将其凸化。

这里比较的是原相关分数的连续扩展；没有改成含 `||Wt||²` 分母的另一种 gain-profiled 分式模型。窗口相关目标与调制正则 LS 并非同一个联合 Lyapunov 函数，因此不声称盲 AM 全局收敛。

## 2. 数据、参数选择及公平预算

信号完全沿用原 SimulationConfig：N=3200、M=320、单脉冲、零脉内多普勒、2-bit 调制和复高斯噪声。每个 SNR（-4、-2、0、2、4、6 dB）使用相同种子对应的同一数组；所有方法逐条匹配。

验证种子 **70000–70029**，六 SNR 共180条；最终新测试种子 **100000–100199**，每 SNR 200条、共1200条。`validation_lock.json` 已在 **513863d** 提交，之后才生成测试数组。没有复用旧测试数组，也没有根据新测试重选种子或主参数。

两个惩罚的主参数均由验证 K=8 完整盲同步平均准确率选择，随后比较 Hit、MAE，最终以较小 lambda 打破平局。候选网格为0.01、0.1、1.0；结果为 `{'one_d': 0.01, 'structured': 0.01}`。Oracle 调制器不参与选择。

所有方法使用同一有效窗 STCI、同一初始化、三轮 AM、同一增益更新、同一原始 sign 调制初值和同一 alpha=6、2×60-step LS-EXPP-I。1D 是保留 `-gamma||u||²` 目标的**匹配 PG 实现**，与 W 采用相同数据归一化和阶段预算，不声称逐比特复现默认加速/门控代码。

主 PG 均为60步，6阶段×10步、lambda从0线性升至终值。Direct 不浪费60步去重复闭式解。固定调制阶段所有方法解同一子问题；完整盲同步将 K=1 与 K=8 分组比较：每组三种方法候选数和调制预算一致。W+Search 即结构化 K=8，必须同时与 Direct+Search、1D+Search 比较。K=8 对 K=1 的提升只能归为搜索/解调预算因素。

验证后、测试前增加了共同安全步长的诊断控制，隔离保守曲率界的影响，详见 [PRETEST_ADDENDUM.md](../../research/w_expp_v2/PRETEST_ADDENDUM.md)。该控制不进入选择；旧/新协议哈希与全部冻结配置及核心代码哈希同时保存在锁中。原有选择规则、权重网格和主配置没有改变。

## 3. 正确性与先 Oracle 后盲同步

测试前 **38 项测试通过**。数值梯度误差最高约1.45e-10；SymPy 精确验证拉回及 Hessian。另检验矩阵/向量等价、锐误差界、最近 PPM/合法窗口距离相等、无额外表达力、闭式全局界、切空间不定性、MM/PG 条件和强度匹配更新。

早期设置断言失败及修正保留在 `setup_attempt0.json` 和 `GATE_NOTES.md`；它们发生在生成验证/测试数据之前。没有删除失败实验或覆盖先前结果。

Oracle Window 使用同一个调制器，所有窗口方法在这个阶段共享结果：Mod Acc **94.05599%**，95% CI **[93.615, 94.471]**。这是已知窗口的诊断上限，不是盲定位结果。

## 4. 已知/估计调制下的窗口定位

| 调制条件/窗口方法 | Delay MAE | Hit % | Mod Acc % | Conditional % |
| --- | --- | --- | --- | --- |
| known/direct_K1 | 0.000 | 100.000 | 94.056 | 94.056 |
| known/one_d_selected_K1 | 1.267 | 36.500 | 70.970 | 96.510 |
| known/structured_selected_K1 | 1.267 | 36.500 | 70.970 | 96.510 |
| estimated/direct_K1 | 1.267 | 36.500 | 70.970 | 96.510 |
| estimated/one_d_selected_K1 | 1.267 | 36.500 | 70.970 | 96.510 |
| estimated/structured_selected_K1 | 1.267 | 36.500 | 70.970 | 96.510 |

已知真实调制时 Direct 利用闭式解；有限步 PG 的局部窗口不能被宣传为更优全局求解。估计调制由同一粗窗口构造，得到的相关峰与错误粗定位自洽；这些结果与联合初始化瓶颈一致，但不构成针对所有其他联合模型的因果证明。

全28个独立窗口配置、每 SNR 的指标、置信区间、目标差、质量分布和运行时间分别见 `window_*_per_snr.csv` 与 `window_objectives_geometry_per_snr.csv`。known 是真实调制辅助诊断，不能当作盲接收机。这个阶段的优化时间与后续调制时间分别记录。

![Known and estimated](figures/known_vs_estimated_window_location.png)

## 5. 完整盲同步：全部新测试记录

| 方法 | Delay MAE | Hit % | Mod Acc % | Conditional % | Acc 95% CI | 串行均值 ms |
| --- | --- | --- | --- | --- | --- | --- |
| direct_K1 | 1.266 | 36.583 | 70.977 | 96.517 | [68.534, 73.369] | 13.161 |
| one_d_selected_K1 | 1.267 | 36.500 | 70.970 | 96.510 | [68.524, 73.358] | 24.586 |
| structured_selected_K1 | 1.267 | 36.500 | 70.970 | 96.510 | [68.524, 73.358] | 48.467 |
| direct_K8 | 1.058 | 75.750 | 83.295 | 97.243 | [82.253, 84.313] | 83.831 |
| one_d_selected_K8 | 1.058 | 75.750 | 83.295 | 97.243 | [82.253, 84.313] | 95.028 |
| structured_selected_K8 | 1.058 | 75.750 | 83.295 | 97.243 | [82.253, 84.313] | 118.372 |

所有指标为六 SNR 等样本汇总；每个 SNR 的完整数字和资源在 `blind_all_methods_per_snr.csv`，不是只展示总体或高 SNR。

惩罚直接配对对照：

| W 方法 | 匹配 1D 参考 | Acc Δ (百分点) | 配对 95% CI | Delay MAE Δ | 配对 95% CI |
| --- | --- | --- | --- | --- | --- |
| structured_selected_K1 | one_d_selected_K1 | 0.000 | [0.000, 0.000] | 0.000 | [0.000, 0.000] |
| structured_selected_K8 | one_d_selected_K8 | 0.000 | [0.000, 0.000] | 0.000 | [0.000, 0.000] |

最终窗口/准确率逐记录差异计数（W 对1D）为 `{'1': {'different_final_delay': 0, 'different_accuracy': 0}, '8': {'different_final_delay': 0, 'different_accuracy': 0}}`。主 K=8 的 W−1D 调制准确率差为 **0.000 个百分点，95% CI [0.000, 0.000]**。同样的接收决策不意味着中间软 u 完全相同。

样本中零差的 Bootstrap 区间不证明未来所有样本的有限步轨迹完全等价，也不替代预设容限的统计等价检验。

![K1](figures/blind_metrics_K1.png)
![K8](figures/blind_metrics_K8.png)

## 6. 完整冻结消融，无测试集选优

本轮共 **40 个盲同步配置**。包括整个预定义权重网格、去除惩罚、移除额外重叠项（即 r）、2r 与 pW/2 的强度控制、共同步长、固定/同伦/负起点、顶点/均匀/局部混合初值、30/60/120步、K=1/4/8 与 H=0/8/16。一次改变一个因素，匹配控制同时保留。

| 冻结设置 | MAE | Hit % | Acc % | 匹配惩罚参考 | Acc Δ | 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| one_d_selected_K1 | 1.267 | 36.500 | 70.970 | one_d_selected_K1 | 0.000 | [0.000, 0.000] |
| one_d_selected_K8 | 1.058 | 75.750 | 83.295 | one_d_selected_K8 | 0.000 | [0.000, 0.000] |
| structured_selected_K1 | 1.267 | 36.500 | 70.970 | one_d_selected_K1 | 0.000 | [0.000, 0.000] |
| structured_selected_K8 | 1.058 | 75.750 | 83.295 | one_d_selected_K8 | 0.000 | [0.000, 0.000] |
| direct_K1 | 1.266 | 36.583 | 70.977 | direct_K1 | 0.000 | [0.000, 0.000] |
| direct_K8 | 1.058 | 75.750 | 83.295 | direct_K8 | 0.000 | [0.000, 0.000] |
| one_d_grid_l0.1 | 1.058 | 75.750 | 83.295 | one_d_grid_l0.1 | 0.000 | [0.000, 0.000] |
| one_d_grid_l1.0 | 1.058 | 75.750 | 83.295 | one_d_grid_l1.0 | 0.000 | [0.000, 0.000] |
| structured_grid_l0.1 | 1.058 | 75.750 | 83.295 | one_d_grid_l0.1 | 0.000 | [0.000, 0.000] |
| structured_grid_l1.0 | 1.058 | 75.750 | 83.295 | one_d_grid_l1.0 | 0.000 | [0.000, 0.000] |
| no_penalty_K8 | 1.058 | 75.750 | 83.295 | no_penalty_K8 | 0.000 | [0.000, 0.000] |
| double_one_d_l0.1 | 1.058 | 75.750 | 83.295 | one_d_grid_l0.1 | 0.000 | [0.000, 0.000] |
| half_structured_l0.1 | 1.058 | 75.750 | 83.295 | one_d_grid_l0.1 | 0.000 | [0.000, 0.000] |
| one_d_shared_bound | 1.058 | 75.750 | 83.295 | one_d_shared_bound | 0.000 | [0.000, 0.000] |
| structured_shared_bound | 1.058 | 75.750 | 83.295 | one_d_shared_bound | 0.000 | [0.000, 0.000] |
| one_d_shape_l0.1_shared | 1.058 | 75.750 | 83.295 | one_d_shape_l0.1_shared | 0.000 | [0.000, 0.000] |
| double_one_d_shape_l0.1_shared | 1.058 | 75.750 | 83.295 | one_d_shape_l0.1_shared | 0.000 | [0.000, 0.000] |
| structured_shape_l0.1_shared | 1.058 | 75.750 | 83.295 | one_d_shape_l0.1_shared | 0.000 | [0.000, 0.000] |
| half_structured_shape_l0.1_shared | 1.058 | 75.750 | 83.295 | one_d_shape_l0.1_shared | 0.000 | [0.000, 0.000] |
| one_d_fixed | 1.058 | 75.750 | 83.295 | one_d_fixed | 0.000 | [0.000, 0.000] |
| one_d_negative_start | 8.747 | 70.250 | 79.537 | one_d_negative_start | 0.000 | [0.000, 0.000] |
| one_d_uniform | 11.651 | 70.000 | 79.398 | one_d_uniform | 0.000 | [0.000, 0.000] |
| one_d_local_mixture | 1.058 | 75.750 | 83.295 | one_d_local_mixture | 0.000 | [0.000, 0.000] |
| one_d_steps30 | 1.058 | 75.750 | 83.295 | one_d_steps30 | 0.000 | [0.000, 0.000] |
| one_d_steps120 | 1.058 | 75.750 | 83.295 | one_d_steps120 | 0.000 | [0.000, 0.000] |
| one_d_K4 | 1.015 | 71.917 | 81.176 | one_d_K4 | 0.000 | [0.000, 0.000] |
| one_d_H0 | 1.267 | 36.500 | 70.970 | one_d_H0 | 0.000 | [0.000, 0.000] |
| one_d_H16 | 1.225 | 75.917 | 83.352 | one_d_H16 | 0.000 | [0.000, 0.000] |
| structured_fixed | 1.058 | 75.750 | 83.295 | one_d_fixed | 0.000 | [0.000, 0.000] |
| structured_negative_start | 1.058 | 75.750 | 83.295 | one_d_negative_start | 3.758 | [2.505, 5.190] |
| structured_uniform | 16.502 | 69.250 | 78.911 | one_d_uniform | -0.487 | [-0.862, -0.177] |
| structured_local_mixture | 1.058 | 75.750 | 83.295 | one_d_local_mixture | 0.000 | [0.000, 0.000] |
| structured_steps30 | 1.058 | 75.750 | 83.295 | one_d_steps30 | 0.000 | [0.000, 0.000] |
| structured_steps120 | 1.058 | 75.750 | 83.295 | one_d_steps120 | 0.000 | [0.000, 0.000] |
| structured_K4 | 1.015 | 71.917 | 81.176 | one_d_K4 | 0.000 | [0.000, 0.000] |
| structured_H0 | 1.267 | 36.500 | 70.970 | one_d_H0 | 0.000 | [0.000, 0.000] |
| structured_H16 | 1.225 | 75.917 | 83.352 | one_d_H16 | 0.000 | [0.000, 0.000] |
| direct_K4 | 1.015 | 71.917 | 81.176 | direct_K4 | 0.000 | [0.000, 0.000] |
| direct_H0 | 1.266 | 36.583 | 70.977 | direct_H0 | 0.000 | [0.000, 0.000] |
| direct_H16 | 1.225 | 75.917 | 83.352 | direct_H16 | 0.000 | [0.000, 0.000] |

自引用表示该行没有对应的同条件1D配对，不声称有独立差异。主配置和统计对照均不根据这张表替换。负起点只对1D具有相应凸化解释；W 的负起点是无此保证的轨迹消融。增加步数属于预算消融，不能用来超过已知闭式最优值。H=0/K=1 的确定性重复保留并标注，不视作独立方法证据。

逐因素的严格成对结果：

| 成对因素 | 1D Acc % | W Acc % | W−1D (百分点) | 95% CI |
| --- | --- | --- | --- | --- |
| 共同安全步长 | 83.295 | 83.295 | 0.000 | [0.000, 0.000] |
| 固定惩罚 | 83.295 | 83.295 | 0.000 | [0.000, 0.000] |
| 负起点 | 79.537 | 83.295 | 3.758 | [2.505, 5.190] |
| 均匀初始化 | 79.398 | 78.911 | -0.487 | [-0.862, -0.177] |
| 局部混合初始化 | 83.295 | 83.295 | 0.000 | [0.000, 0.000] |
| 30步 | 83.295 | 83.295 | 0.000 | [0.000, 0.000] |
| 120步 | 83.295 | 83.295 | 0.000 | [0.000, 0.000] |
| K=4 | 81.176 | 81.176 | 0.000 | [0.000, 0.000] |
| H=0 | 70.970 | 70.970 | 0.000 | [0.000, 0.000] |
| H=16 | 83.352 | 83.352 | 0.000 | [0.000, 0.000] |

负起点控制下，1D 为 79.537%，W 为 83.295%；这是两种负起点路径之间的差异，不能解读为超过验证选出的主配置（W 主配置为 83.295%）。均匀初值下，1D/W 分别为 79.398%/78.911%。这些正、负方向的差异都保留，支持“有限路径会变”的判断，不支持新增表达能力或主配置收益。

强度与形状控制（相同 lambda 和相同安全步长）：

| 共同 lambda=0.1/共同步长 | Acc % |
| --- | --- |
| one_d_shape_l0.1_shared | 83.295 |
| double_one_d_shape_l0.1_shared | 83.295 |
| structured_shape_l0.1_shared | 83.295 |
| half_structured_shape_l0.1_shared | 83.295 |

这些控制把“额外重叠项”“更大的惩罚幅度”和“较保守的步长”分开。初值/负起点/步数控制属于有限路径诊断，不能从中挑一个表现好的测试设置反过来修改主协议。已知调制下的初始化消融与估计调制下的消融也必须分别解释，不能将真实调制辅助的收益归给盲接收机。

搜索自身带来的配对变化为：

| 同一窗口求解器：K8−K1 | Acc Δ (百分点) | 95% CI | Hit Δ (百分点) |
| --- | --- | --- | --- |
| direct_K8 | 12.318 | [9.969, 14.715] | 39.167 |
| one_d_selected_K8 | 12.326 | [9.978, 14.723] | 39.250 |
| structured_selected_K8 | 12.326 | [9.978, 14.723] | 39.250 |

这部分同时把每轮调制候选预算从1增为8；它是所有三种窗口求解器都获得的预算因素，不能当作 W 惩罚的独有增益。

`matched_penalty_comparisons.json` 给出同 lambda、预算、初始化、步长、阶段和候选规则的配对比较；`search_budget_comparisons.json` 单列同一方法 K=8−K=1 的差异。没有把 search 或更强 penalty 的影响归为结构化 W 的额外表达力。

![Ablations](figures/matched_penalty_ablations.png)
![Overlap](figures/penalty_overlap_geometry.png)

## 7. 时间、内存与计算成本

设备为 Xeon Gold 5317 CPU，NumPy float64/complex128；本轮算法无需 GPU。主测试8个 worker、每个数值线程1个，其时间包含阶段诊断、不含压缩和写盘。另在全部吞吐任务完成后，用每 SNR 前10个验证种子、共60条，单进程单线程无轨迹测量，方法顺序按固定种子置换。该 n=60 pilot 的 P95 不是硬实时保证。

| 方法 | Mean ms | P50 ms | P95 ms | 独立分配峰均值 MiB | 窗口梯度 | 调制梯度 |
| --- | --- | --- | --- | --- | --- | --- |
| direct_K1 | 13.161 | 13.003 | 14.418 | 0.308 | 0.0 | 360.0 |
| one_d_selected_K1 | 24.586 | 24.399 | 25.130 | 0.338 | 180.0 | 360.0 |
| structured_selected_K1 | 48.467 | 47.386 | 53.119 | 0.339 | 180.0 | 360.0 |
| direct_K8 | 83.831 | 82.928 | 92.571 | 0.315 | 0.0 | 2880.0 |
| one_d_selected_K8 | 95.028 | 94.330 | 96.277 | 0.345 | 180.0 | 2880.0 |
| structured_selected_K8 | 118.372 | 117.294 | 124.658 | 0.345 | 180.0 | 2880.0 |

所有40种设置的串行 Mean/P50/P95、STCI、相关、PG、筛选及调制分项，以及每 SNR n=10 的结果都在 `serial_runtime_all_methods.csv`；原始数据为 `serial_benchmark/raw.jsonl`。

分配峰来自另一次独立 tracemalloc 测量（每主方法6条、覆盖六SNR），不混入时间样本。它覆盖 Python/NumPy 被追踪分配，不包含此前解释器/原生库 arenas；worker RSS 高水位另存，包含过去方法与运行库，不能解释为单次算法私有内存。显式数组工作区估计与实际分配峰也分开报告，归档收集器存储全部结果的内存不算单帧推理内存。

接收机只存 L 维 u、复相关向量和 O(N) box-sum workspace，无稠密 W、G、A 或复制滑窗 Y。图中 W 是从 u 构造的必要局部显示切片；每个真实 W 可由保存的 u 无损恢复。不能把参数 u 的22.5 KiB当成整个程序总内存。

![Time](figures/serial_primary_latency.png)

## 8. 固定样本图、统计范围及完整性

每 SNR 固定首个测试种子100000，全部六张 W/u 图均输出 PDF/EPS/PNG，没有挑成功例。热图显示 log10(max(W,1e-10))；阈值仅用于显示，保存的 u 未阈值化。PDF/EPS 曲线和文字为矢量，热图层栅格化。盲同步的 u 是最后一次搜索前分布，最终物理窗口由相同搜索规则给出，二者明确区分。

![Fixed W low](figures/implicit_W_snr-4.png)
![Fixed W high](figures/implicit_W_snr6.png)

准确率采用四向全局相位对齐。95% CI 为10000次配对 Bootstrap（seed1729）；每 SNR 重采样配对记录，汇总重采样200个种子簇，保持六 SNR 的相关性。自己的命中子集与双方共同命中子集分别估计；条件准确率的零命中 Bootstrap 重采样不定义，CI 仅取有定义的重采样，计数见 `conditional_bootstrap_validity.json`。区间逐项覆盖，不是同时显著性保证；本轮不进行从大量消融中挑出显著赢家的推断。

独立核验结果：`{'passed': True, 'old_artifacts_hashed': 10872, 'protected_original_files': 120, 'fresh_matched_test_records': 1200, 'oracle_outputs': 1200, 'window_outputs_checked': 67200, 'complete_blind_outputs_bitwise_replayed': 48000, 'fixed_stage_descent_entries': 1144800, 'pooled_paired_accuracy_intervals_recomputed': True, 'core_code_and_validation_lock_intact': True, 'no_default_or_manuscript_changes': True, 'test_and_validation_seeds_disjoint': True}`。核验逐记录重放全部40个盲同步配置，并检查保存的最终 u/m；全部窗口结果、硬读出、目标、PPM惩罚和阶段下降均另行检查。旧实验完整清单与原120个保护文件逐字节哈希一致；默认代码、checkpoint、旧图和稿件均保持原样。

初版派生惩罚对照表将 Direct K8 的空 penalty 配置误按默认 lambda=0.1 匹配到1D参考。最终版改为 Direct 自引用；原始逐样本输出、主 W−1D 对照、全部精度数字均未改变。初版派生 JSON/CSV/报告的完整字节保存在 `derived_attempt0/`，修订没有覆盖或重跑实验。

## 9. 论文取舍与未解决问题

建议：**保留结构化凸包等价关系、误差界/闭式解作为理论澄清或补充材料；不把当前 W-EXPP-II 增列为正文的独立性能主线。** 它没有扩大假设空间，固定调制子问题又有直接全局解；主比较与全部冻结消融需要共同解释，不能凭某个 SNR、初值或计算预算的局部优势进行主张。

目前仍需解决的是未知调制下的窗口/序列联合评分、初始化与正则化目标之间的相互作用。不能把本轮负面结果外推为所有 W 目标都无效；不同 fractional gain-profiled 目标、先验或信号模型需要新的理论和独立验证，本轮没有尝试。

范围限于原单脉冲、正实模拟 gain、零脉内多普勒和复高斯噪声；未验证多径、杂波、实测、硬件非理想或其他 N/M。最终测试虽为全新种子，信号生成器与已有研究相同，并非外部数据集。所有消融的 CI 均是描述性的，不能用来测试集调参。

## 10. 复现与完整交付

- [实现与逐阶段命令](../../research/w_expp_v2/README.md)，[完整理论](../../research/w_expp_v2/THEORY.md)，[协议](../../research/w_expp_v2/protocol.json)。
- `validation_inputs.npz`/`test_inputs.npz`：实际匹配数组；同名 JSON 是全部种子、真实时延和 sample SHA-256。
- `oracle_*`：所有逐样本 JSONL、调制连续解与置信区间。
- `window_*`：所有配置/条件逐样本 JSONL、每阶段压缩 JSONL、完整最终 u 和 m。
- `blind_*`：所有候选与增益分数、完整阶段轨迹、最终 u 和 m；没有只保留胜出案例。
- 本目录所有 CSV：完整 SNR/方法/目标/资源；`figures/manifest.json`：图字节与SHA-256。
- `verification.json`、`validation_lock.json`：独立核验及测试前代码/参数锁。

原理论依据为 Junbin Liu, Ya Liu, Wing-Kin Ma, Mingjie Shao, Anthony Man-Cho So 的 EXPP Part I/II 作者原稿。[Part I](https://www1.se.cuhk.edu.hk/~manchoso/papers/expp_pt1-TSP.pdf)、[Part II](https://www1.se.cuhk.edu.hk/~manchoso/papers/expp_pt2-TSP.pdf)。本报告推导的新域结论有独立证明，不声称来自原文的雷达定理。

工具归因：SymPy、scientific-critical-thinking、statistical-analysis 的过程指导引用 Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, Aubrey M. Brueckner (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*, [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065)，当前v2元数据于2026-11-13核对。这是软件过程归因，不是理论或实验效果证据。
