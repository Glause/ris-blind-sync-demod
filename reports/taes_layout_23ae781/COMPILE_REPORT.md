# 编译与第二轮版式检查

## 编译结果

基于`23ae781`完成TeX → BibTeX → TeX → TeX → xdvipdfmx，最终**24页**、594×774 PDF points。使用现有IEEEtaes.cls/IEEEtaes.bst、Tectonic0.17.0、BibTeX0.99d。前轮验证的外部subfig/caption3和algorithm.sty注释编码兼容层保持原状，未修改官方模板。命令及工具SHA见[toolchain.json](toolchain.json)。

PDF SHA256：`1949ef777e8b64ee3af1b3875832915df51c80bf69bed1399ec05d9da8195916`。

最终没有Overfull hbox/vbox、Float too large、图片缺失、未定义引用、重复标签或缺字符。保留3处既有Underfull来源（实验统计段及两条参考文献），以及类文件内部自称IEEEphot的既有提示。所有字体嵌入，见[fonts.txt](fonts.txt)。

## 初始问题与本轮最小修复

原样编译23ae781得到22页：Table IV已无越界，但Fig.9整体高于版心**84.73755pt**，并且Fig.9–11排到参考文献之后，Fig.9下部接近页脚。保留[原样编译日志](initial_compile_console.txt)。

只修改实验章节中的浮动组织：

1. Fig.9两张图均保持`.98\textwidth`，分为两个figure*，第二个使用`\ContinuedFloat`，仍显示Fig.9(a)/(b)，第二页caption加continued。总图label只保留一次，后续图号保持10、11，没有重置或重复label。
2. 在实验章节末添加`\clearpage`，将全部实验图排完后再进入Conclusion与参考文献。

所有17个includegraphics的文件、选项、尺寸和顺序与23ae781逐项一致。没有缩回半栏，没有修改图像或图像生成程序。

在临时目录试排过参考文献自动balance，得到25页并新增1.03448pt Overfull vbox，未采用；只保留最后一个人工断点的试排会拆开[12]，也未采用。主文件参考文献断点保持作者版本，见[自动平衡试排日志](balance_trial_console.txt)、[单断点试排日志](ref24_trial_console.txt)。

## Table IV专项验收：通过

- 最终第13页右栏，表头、数据、横线都在单栏内，没有覆盖相邻正文。
- 对现有表格进行临时TeX盒宽探测：**表宽201.1506pt，单栏宽240.0pt**，余量38.8494pt；测量不写入论文源文件，日志见[dimension_audit.log](dimension_audit.log)。
- `\small`的实际名义字号为**8pt**，不是scriptsize/tiny，也没有resizebox缩字；内容正常可辨。tabcolsep仍为作者的3.5pt。
- Local、Top-8、Selected及G/S/R计数逐项与既有JSON一致。

截图：[第13页](https://github.com/Glause/ris-blind-sync-demod/blob/13f8f74d6f3db81fbb160882b6ba0213c85ec276/reports/taes_layout_23ae781/pages/page-13.png)。两张主表和Table III在第12页、CNN表在第14页，均未发现越界。

## Fig.3–11逐图检查

| 图号 | 最终页码 | 布局、caption及可读性 |
|---|---:|---|
|3|13|两个增益条件上下排列，每张`.98\textwidth`；子图(a)/(b)，引用正确。轴标比前轮清楚，长图例仍偏小。|
|4|14|惩罚两条件通栏纵排；(a)/(b)，引用、caption正确；小图例保留可读性意见。|
|5|15|Candidate-count独立总图；两条件上下排；与Fig.6的label和引用分开。|
|6|16|Search-radius独立总图；(a)/(b)，没有与Fig.5混号。|
|7|17|Outer-rounds两条件纵排；(a)/(b)，字号较前轮放大但小图例仍存在。|
|8|18|Recall两条件纵排，原图内部Round1/3并排；轴线、数字和图例可辨，无裁切。|
|9|19、20|同号续图，(a)正实/(b)随机相位；保持全宽，全部图像和caption在页面内，未压到页脚。|
|10|21|预算三联图在上、coverage/memory在下；(a)/(b)正确；上图的原始小图例仍偏小。|
|11|22|`.88\textwidth`四行相位/窗口图完整；硬判决、错误点、真实/估计窗口及delay数值可辨。caption明确positive-only；原图内仍为一般Proposed+CNN标签，没有改图源。|

**可读性保留意见：**原三联PDF宽约717bp，绘图程序使用8pt轴字和6pt图例。在当前`.98\textwidth`下缩放约0.67，轴字约5.4pt、部分图例约4.0pt；比前轮半栏翻倍，但仍小于常规正文/图注。此为按原始字号与几何缩放的估算，不是TeX字体测量。Fig.3–7及Fig.10(a)最明显。单记录图的轴字约6.7pt、部分图例约5pt，较前轮明显改善，但全记录横轴上的±1采样偏移主要仍靠数值标题辨认。受“不修改图像源文件”的边界限制，本轮不更换字体、不重绘图例，不把这些项宣称为无保留通过。

## 逐页与整体顺序

| 页码 | 主要内容与检查 |
|---|---|
|1–3|标题/Abstract/Introduction/Related Work，无新浮动或裁切。|
|4–6|框架、物理模型、QPSK凸包、Proposition/Proof及求解器开头，未改动。|
|7–9|数学求解器、Algorithm1/2、CNN及分析，编号正常、未拆断算法。|
|10–11|复杂度、实验设置与主要比较正文，公式编号到(54)。|
|12|Table I–III及消融正文，未越出双栏/单栏。|
|13|Fig.3、Table IV和CNN正文，已消除表格重叠。|
|14|Fig.4、Table V和CNN/优化器正文，无重叠。|
|15|Fig.5及实验最后正文，无裁切。|
|16–18|Fig.6–8图版页，保留原通栏尺寸。|
|19–20|Fig.9两页同号续图，页高溢出已消除。|
|21–22|Fig.10、11，均早于Conclusion。|
|23|Conclusion及参考文献[1]–[10]，无图片插入。|
|24|参考文献[11]–[35]，左右栏大致均衡，无空白整栏。|

没有空白整页、缺失子图、图片越界或图文覆盖。**仍有版式代价**：第16–22页多为独立图版，第23页左栏下方留白较大；24页版本不应被称为已经紧凑的最终投稿版。若需进一步压缩篇幅/放大原图小图例，需要作者另行决定图像设计与正文/图像分配，本轮没有越界修改。

全部截图为144dpi，见[逐页索引](PAGES.md)、[全文缩略图](https://github.com/Glause/ris-blind-sync-demod/blob/13f8f74d6f3db81fbb160882b6ba0213c85ec276/reports/taes_layout_23ae781/layout_overview.png)。
