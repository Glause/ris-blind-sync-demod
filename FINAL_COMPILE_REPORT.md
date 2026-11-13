# TAES 最终编译与一致性检查

日期：2026-11-13。检查基线：`b78aea4c9ea06c65850bf96db6ab9ab6858e6ef5`；分支：`refactor/taes-paper-and-cleanup`。

## 结论与交付范围

最新英文稿编译成功，最终 PDF **13 页，215,417 字节**。未发现未定义引用、重复标签、缺字、公式越界、图表裁切或编译错误。中英文主模型、实验设置及 Blockwise 的额外先验控制身份一致；三张实验表的 **90 个数值项**与现有结果文件及中文表格一致。

本次只提交重新编译的 `manuscript/IEEE_TAES_regular_template_latex/pc_drlu_draft.pdf` 和本报告。**没有修改任何论文源文件、数学推导、算法、实验数据、checkpoint、官方 IEEE 模板或参考文献样式**。发现的措辞和投稿信息问题仅记录，未自行修订。没有重新训练或运行实验，也没有生成新的实验曲线。

PDF SHA-256：`a4a1b82dd25f63fe71f071c2054189759d765392d821feea4ab043852a92bd82`。

## 编译与引用检查

使用现有 `IEEEtaes.cls`、`IEEEtaes.bst` 和 Tectonic 0.17.0，执行 TeX → BibTeX → TeX → PDF。所有中间产物写入独立临时目录，避免覆盖仓库内的历史辅助文件。

工作目录：`manuscript/IEEE_TAES_regular_template_latex/`。

```sh
XDG_CACHE_HOME=/tmp/ris-tex-cache /tmp/ris-tectonic/tectonic -C \
  -b http://127.0.0.1:18763/tex.tar \
  -Z search-path=/tmp/ris-tex-check \
  --keep-logs --keep-intermediates \
  --outdir /tmp/taes-final-compile-b78aea4 pc_drlu_draft.tex
```

这是本机已有离线缓存工具链；上述 bundle 服务、缓存和临时目录不是仓库随附依赖。沿用的临时 `algorithm.sty` 覆盖只将第三方宏包的 Latin-1 注释转为 UTF-8，非注释内容不变；来源和哈希已记录于 `reports/taes_final_review/toolchain_comment_encoding.json`。未修改官方类文件或样式文件。

检查实际参与编译的 13 个 TeX 文件，而非目录内未引用的历史生成片段：

- 56 个编号公式、69 个标签、34 处 `ref/eqref`：标签唯一且全部解析；公式编号连续至 (56)。
- 6 个被引用文献键与 BibTeX 数据库及本轮生成的 bibliography 一致，无未定义引用；PDF 第 13 页正常显示 [1]–[6]。本次未重新进行文献原文审计。
- 无 Overfull/Underfull、Missing character、undefined reference/citation 或 BibTeX 错误。
- 仍有原有类身份提示：请求 `IEEEtaes`，提供的类声明自身为 `IEEEphot`。编译完成；遵照要求保留该官方文件，未为消除提示而修改模板。
- 所有 PDF 字体均嵌入；`pdfimages -list` 无栅格图像，当前插图以矢量形式进入 PDF。

## 逐页排版检查

已将 13 页逐页渲染并目视检查，同时用 PDF 文本坐标检查页面边界：未发现裁切、重叠或越出页面的文字。页面尺寸为 594 × 774 pt，保留现有模板版式。

| 对象 | PDF 页码 | 结果 |
| --- | --- | --- |
| Figure 1 整体框架 TikZ 图 | 3 | 双栏宽度，连线、箭头和反馈路径可辨，无重叠 |
| Figure 2 QPSK 凸包 | 4 | 菱形、四个顶点、实虚轴及松弛点清晰 |
| Proposition 1 / Proof | 4–5 | 命题及证明正常；证明自然跨页，未截断 |
| Algorithm 1 | 7 | 29 行完整位于右栏，缩进及循环结束标记正常 |
| Algorithm 2 | 8 | 7 行完整位于左栏，输入、输出及公式正常 |
| Figure 3 / Table I / Figure 4 / Table II | 11 | 图例、误差线、坐标轴、表头及数值均可辨 |
| Table III | 12 | 跨栏表格完整，训练 seed 标准差标识正常 |
| Figure 5 | 13 | 两面板完整，见下文图例用语问题 |
| References | 13 | 六条完整，无缺项或溢出 |

图 5 浮动到第 13 页上方；结论末段及参考文献随后排版。末页右栏有留白，但没有孤立空白页。总页数 13 页，接近此前约 12 页的目标；未为压缩页数调整模板、字号、间距或删改人工内容。

## 中英文模型与实验一致性

| 核对项 | 英文位置 | 中文位置 | 结论 |
| --- | --- | --- | --- |
| 不知道切换次数、保持时长和边界 | `sections/01_introduction.tex:2`；`sections/02_physical_model.tex:19` | `manuscript/中文论文.md:77` | 一致 |
| 任意长度 M 的 samplewise 字母表序列；二次变化是软正则 | `sections/03_joint_formulation_relaxation.tex:22` | 中文稿联合建模段（约 216 行） | 一致，不是固定分段约束 |
| 16 个生成块、每块 20 个采样点仅为合成设置 | `sections/02_physical_model.tex:19`；`sections/07_experiments.tex:3` | 中文稿 77、732 行 | 一致；相邻生成块可抽中同一状态，不等于恰有 16 个不同状态段 |
| Blockwise 额外获得块数、保持长度和对齐 | `sections/07_experiments.tex:7` 及 Section VII-E（第 10 页） | 中文稿 736、763–780 行 | 明确为 Oracle control，不是主算法 |
| 泛化证据范围 | `sections/07_experiments.tex:86`；结论 | 中文稿 780、807、811 行 | 未声称验证其他保持时长、未知切换模式、时变相位或实测条件 |

对参与编译的全文及中文稿搜索 `16`、`20`、block/块、保持、边界等表述，**未发现将 16×20 继续写成一般物理模型或主算法硬约束的残留**。Oracle 控制中的 16 维参数与 20 次重复是其已披露的额外信息。CNN 自适应池化的 16 个 bin 是网络结构，不是 RIS 块数假设。16 个受控实验组合也不是信号块数。

主模型、凸包、增益消去、二次变化先验、调制梯度与同伦、时延门控及 Oracle 结构公式的中英文定义未发现相互矛盾。未改动或重新证明数学内容。正文中的 EXPP Part II 是相关理论文献引用，不包含独立 W-EXPP-II 窗口研究；STCI 的积分窗符号 W 也不代表该研究方法。

数值检查直接读取已有 `results/taes_final_review/paper_data.json`、`uncertainty.json`、`candidate_recall.csv`，不调用会重写论文或结果的生成脚本：

- Table I：两种方法各三轮的 36 项召回/选择数值；
- Table II：四种结构/评分组合的 12 项数值；
- Table III：六个 SNR 的 42 项数值（含 CNN 训练 seed 标准差）。

以上 90 项均与对应中文表格及原结果按显示精度一致。另核对摘要、正文和中文稿的关键汇总：数学准确率 87.26% 对参考 82.51%，配对差 4.75 点及区间 [3.55, 5.94]；CNN 91.44%、训练 SD 0.21 点；Block/raw 90.44%；随机相位数学 88.17%、相位增强 CNN 90.16%；6 dB 下数学 99.70% 对 CNN 99.58%。未发现人工修改引入数值不一致。这里检查的是现有结果与稿件一致性，并非重新运行所得的独立实验复现。

## 发现但未修改的问题

1. **一般 M 与当前门宽数值的表述混用。** 英文 `sections/04_mathematical_solver.tex:43`（PDF 第 5 页，式 (29) 前）直接写 `G=⌊M/2⌋=160`；中文稿 412 行相同，577 行 Algorithm 1 步骤固定写“半宽 G=160”，英文 Algorithm 1 则以 G 为输入。160 仅在当前 M=320 时成立。不是 16×20 分块假设，但一般模型与实验配置的边界仍可更清楚；建议人工决定是否将“160”明确限定为当前实验值。
2. **Oracle 块先验的图例仍可能被误读。** PDF 第 13 页 Figure 5 左图图例使用 `Blind block/raw`、`Blind block/reg`；英文 `sections/07_experiments.tex:82–83`（PDF 第 11 页 Table II）和中文稿 777–778 行用 `Block/raw`、`Block/reg`。正文和图表说明已明确额外先验；这里的 blind 可以指未知时延，但图例单独阅读时没有强调 Oracle 块结构信息。建议人工决定统一为能同时说明“已知块先验、未知时延”的标签。未重新生成图片或改动标签。
3. **投稿元数据仍为占位符。** `pc_drlu_draft.tex:16–21,26–29` 的卷期、月份、DOI、单位、收稿日期、邮箱和资助信息尚未填实；PDF 第 1 页及页脚可见。出版方后填字段与作者提交前需填字段应分别处理，本次没有代填。
4. **官方类身份提示仍存在。** 见编译检查；遵照“不修改官方 IEEE 模板”要求原样保留。

上述问题不阻止编译，但本报告不将当前稿件判定为无需人工处理即可正式投稿。没有因发现问题而改写本轮人工修订。

## 文件与分支保护

编译及检查前记录了全部 650 个已跟踪文件的 SHA-256，完成检查、复制 PDF 前逐一复核全部不变。随后仅更新 PDF 并新增本报告。人工修改的六个英文/中文源文件与 `b78aea4` 保持字节一致。

- `main` 保持 `507ef8cc4d6d120b2a55dcd11d68b470d5237c4a`。
- 独立研究分支 `research/expp-i-ii-window-search` 保持 `0612f65cf9d427eb2423a5380885fd014702b46e`。
- PR #1 检查时为 Open、Draft、未合并；本次只向当前 TAES 分支提交交付文件，不修改 PR 状态或正文。
- 临时审计记录位于 `/tmp/taes-final-compile-b78aea4/`，含编译日志、辅助文件、原文件哈希、检查脚本、`checks.json`、PDF 文本及 13 页渲染图；它们是本机临时诊断材料，不是本次提交中的永久归档。
