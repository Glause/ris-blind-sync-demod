# TAES final review — Phase 1–5 完成报告

分支 `refactor/taes-paper-and-cleanup`，起点 `856170c`。Phase 1 审计首先独立
提交为 **90d337a**，之后才开始实验。参数、实现和六个新 checkpoint 在
**6fcc4ee** 锁定，之后才生成最终测试记录。没有依据测试结果换参数、训练
seed、评分、K/H 或模型。`main` 和独立 W 分支没有修改，PR #1 保持 Draft。

## 主要结论

1. **时延 EXPP 可被精确门控相关峰替代。** 固定调制时的正 gamma 单纯形
   目标有闭式最大相关顶点；新测试中 direct/raw 与历史迭代/raw 在两个增益
   条件下逐记录最终结果一致。主算法不再计算该60步时延迭代，也不宣称其
   独立全局优化收益。EXPP-I 继续用于调制凸包松弛。
2. **最终评分的主要收益来自一致的二次变化先验，不是归一化本身。** 当前
   候选模板能量接近319.5–320，raw/profile/hard-refit 的完整输出相同；加入
   完整记录 profiled 残差及 alpha=6 先验后有明确改善。候选专属 EXPP 系数
   不混进最终排序。
3. **保留多个候选有直接证据。** 第一轮 Top1/Top4/Top8 召回为
   39.33%/75.50%/89.25%；相同候选拟合下 raw 与新评分选择真时延的比例为
   74.00%/80.50%。第三轮未命中生成/筛选/排名分解从34/111/159变为17/93/93。
4. **块先验有收益，但与评分发生明显交互。** Oracle sample/block 为
   94.15%/91.86%，但blind/raw块控制达90.44%、Hit88.50%、MAE0.335，超过
   sample/raw82.51%和主sample/reg87.26%；随机相位block/raw为90.42%。固定
   reg评分下block则降为84.10%/83.63%。主方法的samplewise资格在测试前已
   固定，保留它是为了不提供已知周期/边界，而不是因为块信息无益。全部四格
  对照和配对区间已保留，不能概括为更强先验永远有利或无利。正实条件
  block/raw 对 sample/raw 为+7.93点，[6.61,9.23]；对主sample/reg为+3.18点，
  [2.06,4.31]。block/reg 对block/raw为-6.33点，[-7.18,-5.50]。
5. **CNN 正实条件的收益跨三个训练初始化稳定，但随机相位必须单独处理。**
   固定同一 record split 的正实训练三模型为91.33%、91.68%、91.30%，均值
   91.44%、训练SD0.21点。随机复相位下同一训练家族只有74.05%平均准确率；
   预先定义并用独立相位验证选择的增强家族达到90.16%、SD0.26点。

## 数据与确认结果

验证：120000–120049，六SNR共300记录、50种子簇。测试：130000–130199，
每SNR200记录，共1200记录、200种子簇；SNR全部为-4/-2/0/2/4/6 dB。
正实/随机常相位条件使用相同距离、RIS状态和噪声，只旋转干净脉冲。
原训练20000–22399、旧测试9999–10198与新验证/测试分开。旧测试仅作历史诊断。

| 条件/方法 | Delay MAE | Hit % | Mod Acc % | 条件 Acc % |
|---|---:|---:|---:|---:|
| 正实/冻结参考 |1.199|74.67|82.51|97.17|
| 正实/direct+regularized |0.724|83.08|87.26|96.92|
| 随机相位/冻结参考 |1.052|75.42|83.63|97.31|
| 随机相位/direct+regularized |0.687|85.08|88.17|96.69|

正实条件主数学方法对参考的准确率差为 **+4.75个百分点，95% CI
[3.55,5.94]**；随机相位为 **+4.54，[3.17,5.88]**。正实CNN三训练均值为
**91.44%，固定三网络的记录簇CI [90.63,92.20]%**；相对新数学方法的平均
配对收益 **+4.18，[3.46,4.94]**。训练SD与记录CI分别计算，未把三网络的
输出当成3倍独立记录，也未声称这是集成预测器。

正实训练CNN在随机相位下三次结果为72.74%、72.68%、76.72%，平均74.05%、
SD2.31点；相位增强为90.14%、90.44%、89.92%，平均90.16%、SD0.26点，
固定网络记录区间[89.38,90.95]%。所有初始化及两种家族在两种条件下均保留。
6dB正实条件中，数学准确率99.70%、Hit100%；CNN均值99.58%、Hit99.83%。
没有事后SNR开关隐藏这项损失。

Bootstrap 10000次、seed1729；每SNR按记录配对，汇总按种子簇保留六SNR
相关性。条件准确率按各自命中子集计算，另报共同命中集；零命中重采样不
伪造为零。多项诊断区间为逐项描述性覆盖，不据此事后挑赢家。

## 阶段交付与复现入口

- [Phase 1 全部实现审计](IMPLEMENTATION_AUDIT.md)、[54个显示公式清单](EQUATION_INVENTORY.md)、[原始指纹](FROZEN_REFERENCE.json)。
- [预定义协议](EXPERIMENT_PROTOCOL.json)、[测试前锁](../../results/taes_final_review/validation_lock.json)、[验证决策](VALIDATION_DECISION.md)。
- [全部逐SNR指标和CI](../../results/taes_final_review/all_metrics.csv)、[完整不确定性JSON](../../results/taes_final_review/uncertainty.json)。
- [全部轮次候选召回、原始误差及失败分解](../../results/taes_final_review/candidate_recall.csv)。
- [评分—结构交互的全部匹配对照](../../results/taes_final_review/score_structure_interaction.json)、
  [初步解读纠正记录](INTERPRETATION_CORRECTION.md)。初版仅比较reg评分而
  过度概括块控制无益；最终版已补全raw/reg×sample/block四格，不改任何实验。
- 原始 JSONL、候选分数/范数/增益、每轮轨迹、最终连续序列及实际输入数组：
  `results/taes_final_review/validation/`、`test/`；CNN逐样本及连续解在
  `cnn_validation/`、`cnn_test/`。压缩轨迹是普通 gzip JSONL。
- 训练特征、固定划分、视图中心、裁剪标签、每epoch日志、六个checkpoint及
  选择记录：`cnn_datasets/`、`cnn_training/`。每个家族三个初始化、相同记录ID。
- [训练seed原始结果](../../results/taes_final_review/training_seed_variability.json)、
  [均值/训练SD/固定网络记录CI](../../results/taes_final_review/cnn_seed_mean_statistics.json)、
  [三网络均值的配对CI](../../results/taes_final_review/cnn_seed_mean_paired.json)。
- [独立数学/发布实现核验](../../results/taes_final_review/verification.json)：
  57600份最终序列检查、4800次发布/冻结实现逐位重放。
- [最终QA](../../results/taes_final_review/final_qa.json)：另核验4800份Oracle序列、
  全部实际测试输入、官方类/样式、两个保护分支、双语数字和全部表格单元。

复现命令和新的独立输出入口见 [COMMANDS.md](COMMANDS.md)。裸 Python
`solve_joint` 和 `A2_FINAL_PRESET` 保留历史行为；新论文方法显式使用
`TAES_FINAL_PRESET`，CLI默认 `--preset confirmed`，历史CLI加
`--preset historical`。这是兼容性区分，不是更换历史实验结果。

## 运行时间

CPU串行pilot每条件60条固定验证记录，单逻辑CPU、单BLAS/PyTorch线程，
Xeon Gold5317 3.00GHz，模型加载/合成/写盘不计时。正实条件均值/P50/P95：

| 方法 | Mean ms | P50 ms | P95 ms |
|---|---:|---:|---:|
| 冻结参考 |133.22|129.81|171.31|
| direct/raw |121.79|118.63|159.64|
| 确认方法 |122.29|118.76|160.77|
| CNN正实家族seed0完整扩展 |126.52|123.15|164.74|

原始时间、每SNR分布与配对均值区间在 `latency/`。这些区间是case/种子簇
的描述性区间，不是主机抖动、硬实时或训练seed时间不确定性。吞吐任务的
8-worker观测时间另存于每条实验记录，不伪装成独占设备延迟。CNN精度评估
采用GPU推理，表中的延迟是单线程CPU路径；未声称GPU端到端加速。

## 文献、双语稿和编译

新增讨论4项参考，活动正文共6项，全部被实际引用：COA、HoTRCG、EXPP-I/II、
经典chirp匹配滤波、NC-DCFT盲参数估计。[文献审计](LITERATURE_AUDIT.md)
记录已读全文版本、注册元数据、真实DOI与题名差异。特别是Zhang当前出版
题名为 *Uninformed Parameter Estimation...*（2025卷期），接受稿题名为
*Blind Parameter Estimation...*（2024在线）；EXPP-II的正确DOI为3458015。
没有把COA的平方差分误写为L1TV，也没有把他人的实测验证当作本文证据。

英文 [pc_drlu_draft.tex](https://github.com/Glause/ris-blind-sync-demod/blob/7af7096/manuscript/IEEE_TAES_regular_template_latex/pc_drlu_draft.tex)
与[中文稿](../../manuscript/中文论文.md)已同步。旧稿完整字节另存在
`frozen_manuscript/`，历史实验数据/checkpoint未覆盖。最终
[PDF](https://github.com/Glause/ris-blind-sync-demod/blob/7af7096/manuscript/IEEE_TAES_regular_template_latex/pc_drlu_draft.pdf)为 **13页**，
未调整官方页边距、字号或行距来凑页。Algorithm1/2、Proposition/Proof、
TikZ框架和QPSK凸包已检查；6项引用全部解析，无未定义引用、overfull、
underfull或缺字形。3组新实验图为PDF/EPS矢量图及300dpi PNG，另更新两幅
TikZ独立矢量输出。活动图清单与哈希保留。

编译使用原 IEEEtaes.cls/bst 和已有Tectonic缓存。算法包一条Latin-1版权
注释导致UTF-8输入提示，已仅在临时编译搜索路径转换注释编码；全部非注释
字节相同，官方模板文件未修改。原类内部自称IEEEphot的历史提示保留记录。

## 已解决的执行问题与仍需注意的边界

- 初次pytest只因报告目录的相对导入收集失败，修正为绝对导入后测试通过。
- CUDA严格确定性不支持自适应最大池化反向；80点到16bin恰等于kernel5/stride5
  的不重叠最大池化。已验证前向/梯度及相等值tie一致，只在训练时用等价实现，
  不改默认网络结构或权重键。失败尝试及六个正常训练日志均保留。
- 初次表格片段行尾格式、首次编译未复制图、最终QA的正则/路径检查问题均
  已修复。尝试日志保留，未改原始精度或协议以掩盖错误。
- COA可读全文是仓库完整作者稿，作者/页数与最终出版元数据不同；正文区别
  限定所读版本，不声称核对了不可用的最终出版排版全文。
- 作者单位、邮箱、资助以及期刊生产日期/卷号/DOI仍为原稿占位信息，未擅自
  根据旧论文推测填写。提供的类内部命名提示不能靠改官方类文件消除。
- Poppler提取的少数数学字体符号使用控制码，页图中正常显示；位置检查只
  过滤XML传输不允许的控制字符，不修改PDF或数学内容。数学仍应以源码及
  页图核对，而不能要求普通文本提取完整还原所有数学符号。
- 只有原合成单脉冲、理想状态、零脉内多普勒和常增益；未验证多径、杂波、
  CFO、相位噪声、非理想RIS或实测。三次训练初始化不是无限训练总体保证。

过程工具引用：citation-management/paper-lookup 的程序指导来自 Kassis,
Agarwal, He, Patel, Brueckner (2026), *Scientific Agent Skills: A Library of
Procedural Knowledge for Research Agents*, [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065)。
2026-11-13核对当前v2；这是过程归因，不是本方法理论或效果证据，未加入TAES
正文参考文献以凑数。
