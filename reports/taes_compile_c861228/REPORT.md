# TAES 编译与完整性验收报告

基线：`c861228`；分支：`refactor/taes-paper-and-cleanup`；日期：2026-11-17。

**编译成功，完整性验收未通过。** 新 PDF 为 **17 页**。Table IV 越界并覆盖右栏正文，多幅图片的轴标/图例缩放过小，单记录 CNN 家族归属有误。按作者指示仅记录问题，未修改任何 TeX、数学模型、算法、数据、图像或结论。

最新 PDF：[pc_drlu_draft.pdf](https://github.com/Glause/ris-blind-sync-demod/blob/e143618/manuscript/IEEE_TAES_regular_template_latex/pc_drlu_draft.pdf)。大小573537字节；SHA见[机器核验结果](verification.json)。

## 1. 编译流程和日志

使用现有IEEEtaes.cls和IEEEtaes.bst，Tectonic0.17.0内置TeX/BibTeX0.99d，实际完成 **TeX → BibTeX → TeX → TeX → PDF**。命令与工具链SHA见[toolchain.json](toolchain.json)。

- [完整编译控制台](compile_console.txt)、[最终LaTeX日志](latex_engine.log)、[BibTeX日志](bibtex.log)。
- [实际生成的参考文献](compiled_bibliography.bbl)、[编译标签](compiled_labels.aux)、[PDF提取文本](pdf_text.txt)。
- 首次调用缺少subfig搜索路径，第二次缺少Courier字体，均属于本机工具链依赖问题，保留两次失败日志。复用前轮subfig/caption3及algorithm.sty注释编码兼容层，并将缺失字体下载到TeX缓存后成功编译。没有修改仓库模板或正文。外部同名IEEEtaes.cls与仓库版本逐字节一致。
- 最终轮：无编译错误、未定义citation/ref、重复label、缺字符或要求再次运行的提示；存在1处Overfull位置及3处Underfull位置。Overfull对应下文Table IV；Underfull为实验正文及两条参考文献的行内疏松。
- 原类文件自身声明为IEEEphot，故保留类名提示；卷期、DOI、单位和邮箱占位符亦未代填。这些是既有模板/投稿元数据状态，不是本轮改动。

## 2. 必须由作者处理的问题

| 优先级 | 位置 | 核验发现 |
|---|---|---|
| 阻断排版验收 | `sections/07_experiments.tex:147–159`，PDF第13页，Table IV | 单栏七列表格Overfull **63.25871pt**。最右表头、数据及横线穿过栏间距，覆盖右栏CNN正文。见[第13页截图](https://github.com/Glause/ris-blind-sync-demod/blob/13f8f74d6f3db81fbb160882b6ba0213c85ec276/reports/taes_compile_c861228/layout_page13.png)。 |
| 重要可读性 | `07_experiments.tex:87–88,118–139,163–164,209–219`，PDF第12、14–16页 | 已有多panel图又以约半个textwidth并排缩放，部分字词的PDF包围框高度小于4pt，图例/轴标在正常阅读尺寸下过小。Fig.3–6、7、9及单栏Fig.10尤其明显；不能将成功载入PDF等同于达到发表可读性。 |
| 重要内容归属 | `07_experiments.tex:215`，PDF第14页正文；Fig.10在第16页 | 正文称单记录结果来自“phase-augmented CNN”。但冻结生成代码`research/taes_baseline_redesign/campaign_driver.py:33`明确选择`family=='positive_real'`、`training_seed==0`。实际图对应positive-only家族。该例delay不变、accuracy94.375%的数字一致，但模型家族名称不一致；未替换checkpoint或重跑实验。 |
| 引用完整性 | Fig.3–9的七个总图label | 路径、编号和caption都正常，但正文没有对这些总图执行显式ref；仅Fig.10有正文图号引用。Fig.3的两个子图label也未引用，后者本身不一定必须。具体label清单见verification.json。 |
| 图注遗留 | `07_experiments.tex:35`，Table I | 图注写“CNN entries are means ...”，但该表只有Proposed、GA、MF、STCI-only、STCI+LS，CNN列在Table V。不是数值错误，而是图注与内容不对应。 |
| 统计表述范围需澄清 | `07_experiments.tex:83` | “The complete-scan comparison is descriptive; it was not included in the eight ...”若泛指整张Table II，会与该表AM-DP的预定主要检验冲突；不在八项中的应是Full-delay EXPP-I对照。第28、59行和结果JSON确实包含Proposed–AM-DP主要检验。未自行改写此句。 |
| 浮动/参考文献断点 | PDF第14–17页；主文件第49–50行强制参考文献断点附近 | Fig.4–10明显后移，部分实验图已排在Conclusion正文附近/之后，并插入参考文献页。[1]在第15页底开始，期刊/卷页续到第16页左栏图后；[5]又跨第16页两栏。第17页[11]–[35]两栏大致平衡，没有空白整栏。不是引用丢失，但参考文献起始及图文顺序仍需排版审查。 |

没有擅自修复上述问题，也没有通过缩字或修改参考文献内容迁就版面。

## 3. 表格和图片逐项检查

| 项目 | 页码 | 结果 |
|---|---:|---|
| Table I，全量主结果 |12|使用table*，内容位于跨双栏宽度内，无裁切；每条件n=1200、200簇。|
| Table II，匹配扫描主结果 |12|使用table*，无越界；全部方法均限制为相同n=468、78簇。没有将Proposed/GA的全量数值混入。|
| Table III，评分消融 |13|单栏内，无Overfull。|
| Table IV，候选召回 |13|**越界并重叠正文，验收不通过。**|
| Table V，CNN |15|跨双栏内，无越界；训练seed SD与信号记录CI角色分开。|
| Algorithm 1、2 |8、9|正常编号，未见截断、越界或跨页拆断。|
| Proposition 1及Proof |6|正常排版，未见被图表遮挡。|
| Fig.1、2 |4、5|框架图及QPSK凸包正常。|
| Fig.3、4、5、6 |12、14、14、14|总图号连续，子图分别a–b、a–b、a–d、a–b；小字问题见上。|
| Fig.7、8、9、10 |15、15、16、16|编号及子图正常；Fig.10完整显示四方法行，但单栏缩放后文字很小。|

Section VII的 **17/17个includegraphics文件均存在并成功嵌入**，全部是冻结campaign的现成PDF，没有生成新数据或修改图片。相对路径、源行、SHA清单在verification.json。没有缺失图片占位框。PDF所有字体均嵌入。

[全文逐页缩略图](https://github.com/Glause/ris-blind-sync-demod/blob/13f8f74d6f3db81fbb160882b6ba0213c85ec276/reports/taes_compile_c861228/layout_overview.png)、[主表页](https://github.com/Glause/ris-blind-sync-demod/blob/13f8f74d6f3db81fbb160882b6ba0213c85ec276/reports/taes_compile_c861228/layout_page12.png)、[越界页](https://github.com/Glause/ris-blind-sync-demod/blob/13f8f74d6f3db81fbb160882b6ba0213c85ec276/reports/taes_compile_c861228/layout_page13.png)、[末两页之一](https://github.com/Glause/ris-blind-sync-demod/blob/13f8f74d6f3db81fbb160882b6ba0213c85ec276/reports/taes_compile_c861228/layout_page16.png)、[最后一页](https://github.com/Glause/ris-blind-sync-demod/blob/13f8f74d6f3db81fbb160882b6ba0213c85ec276/reports/taes_compile_c861228/layout_page17.png)保留为视觉证据。除上述问题外，未见空白整页、正文截断或公式被图表覆盖；末页下方仍有正常留白，未为压页数调整文字。

## 4. 数值及结论一致性

下表核对冻结JSON的三位小数与正文显示的两位小数。**全部一致**，不因显示精度不同而修改原始数值。

| 结果 | 冻结结果（%） | 稿件显示（%） |
|---|---:|---:|
| Proposed，正实Accuracy |88.264|88.26|
| Proposed，随机相位Accuracy |87.442|87.44|
| GA，正实Accuracy |65.043|65.04|
| GA，随机相位Accuracy |64.789|64.79|
| Full-delay EXPP-I，正实匹配子集Hit |85.684|85.68|
| Full-delay EXPP-I，随机相位匹配子集Hit |85.684|85.68|
| Phase-augmented CNN，随机相位Accuracy |90.599|90.60|
| Positive-only CNN，随机相位Accuracy |70.082|70.08|

五张实验表的全部数值行均按各列显示精度逐一对照JSON通过，包括MAE、hit、accuracy、样本数、候选召回/失败计数、CNN训练seed SD。配对GA/AM-DP差值及95%区间与primary_tests.json显示精度一致。Abstract、Introduction贡献描述、Experiments和Conclusion的总体实验范围、主要Accuracy及性能—计算折中相符；未发现新的数字冲突。单记录CNN家族及统计范围措辞问题单独列于第2节，不能用总体数字一致掩盖。

比较样本规模分开处理：Table I每条件1200、Table II每条件468，Table V使用全量CNN结果；固定窗口NLP36条单独诊断，未混成盲同步主表。200独立跨SNR seed簇、78扫描子集簇、三个训练初始化和五个优化器seed不被当作相同的独立样本数量。

解释边界提示：Full-delay EXPP-I按硬判决精确增益的共同离散目标跨窗口选解，Proposed保留连续正则评分，两者不仅扫描范围不同。因此第59行对“稍高hit”的扫描范围解释不能被推广为隔离搜索空间因素的因果消融；这里记录该边界，不更改作者结论。

## 5. 引用、公式和遗留内容

- 35个citation keys全部解析，参考文献编号[1]–[35]连续，BibTeX无错误/警告。没有双重方括号的`In [[x]]`输出。
- 公式显示至(54)，公式交叉引用均解析；Algorithm 1/2、Proposition 1、Table I–V、Fig.1–10编号正常。无重复label或未定义ref。未显式调用的图号见第2节，不属于未定义引用。
- 活跃英文主文件、所有input章节及图源中，无`130000`/`130199`旧测试范围；新实验明确1001000–1001199。历史研究结果未删除或改写。
- 无Oracle Block-Structure Control、Blockwise主算法或“固定16个调制段/每段20采样点作为一般模型先验”的残留。主模型仍为长度M的samplewise序列。
- 真实窗口Oracle明确属于诊断，不作严格准确率上界；trust-constr明确是固定窗口控制；GA验证覆盖有限及局部非收敛等限制在正文/Conclusion保留。

## 6. 变更保护及交付状态

相对c861228，唯一改变的原有跟踪文件是最新编译PDF；新增内容仅为本报告、日志、检查脚本/JSON和排版证据。所有作者TeX修改、官方模板、数学推导、算法、仿真器、实验JSON、checkpoint及图片SHA保持不变，详见[protection.json](protection.json)。

main保持`507ef8cc4d6d120b2a55dcd11d68b470d5237c4a`；W分支保持原ref，未修改或合并PR。最终交付仅用于作者审查，**不能将本次编译成功表述为版面和完整性全部通过**。
