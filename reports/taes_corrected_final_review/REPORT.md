# TAES 文献修正后的最终编译与版面检查

日期：2026-11-14。基线：`fa77e21e9a2ab18d17149fcca99fd44fbdabfabd`；分支：`refactor/taes-paper-and-cleanup`。

## 最终结果

最终英文 PDF **15 页，405,994 字节**；完整执行 TeX → BibTeX → 多轮 TeX → PDF。最终保留 **35 篇参考文献**，编号 [1]–[35] 连续，全部 citation key 正常解析，无增删文献、重复 key 或未定义引用。

PDF：`manuscript/IEEE_TAES_regular_template_latex/pc_drlu_draft.pdf`。SHA-256：`dbe8ae6195f68cd061d61df5fbad4bb091673ffc2d4f7f15d92cb66fc0401f23`。

本轮仅修改主 TeX 中的参考文献分栏控制、重新生成 PDF，并新增本目录检查材料。**references.bib、Introduction、Section II–VIII、中文稿、中文学位论文扩展稿、数学、算法、图片、模型参数、checkpoint 和实验数据均保持 fa77e21 的字节内容。**未通过修改参考文献内容来迁就排版。

## 末两页的分栏

直接在文献前调用 `\balance` 的初始版本为 16 页，并在输出例程中出现约 1.03 pt 的 Overfull vbox；第 14 页提前结束，末页条目稀少。将平衡调用延后到末页后仍有同类输出警告。因此最终使用模板原生 `\IEEEtriggeratref` / `\IEEEtriggercmd`，在 [11] 前开始最后一页，在 [24] 前开始右栏，未修改官方类文件或参考文献样式。

最终主 TeX 中的排版控制为：

```tex
% Keep whole reference items at the final page and column breaks.
\IEEEtriggeratref{11}
\IEEEtriggercmd{\newpage\IEEEtriggeratref{24}\IEEEtriggercmd{\newpage}}
```

| 页码 | 左栏 | 右栏 | 检查结果 |
| --- | --- | --- | --- |
| 14 | 图 6、实验限制末段与完整 Conclusion；页顶保留跨栏 Table II | References 标题及 [1]–[10] | [1] 不再单占一栏，两栏都有充分内容，无明显空白栏 |
| 15 | [11]–[23] | [24]–[35] | 两栏均衡，无跨页或跨栏拆开的文献条目 |

第 15 页两栏正文底端分别约为 574.50 pt、594.42 pt，差 **19.93 pt（约两行）**。末页保留正常的文末留白，但没有孤立条目页或空白栏；不改变纸张、页边距、模板字号或文献文字。

## 编号、大小写与元数据

- 35 个 key 与上一轮引言参考文献集合完全一致；`.bib`、正文引用、`.bbl`、`.aux` 及实际 PDF 条目标签全部对应。35 条编号连续，无重复或未定义项。四处 `In [x], ...` 的引用仍无双重方括号。
- **RIS、EM、OFDM、RFID、MIMO、Wi-Fi、LFM、BPSK、QPSK、EXPP** 均在最终 PDF 中保持要求的大小写；还以不区分大小写的匹配方式排查了错误大小写变体，未发现。Part I / Part II 的保护也正常生效。
- 30 个 DOI 源字段逐项对应前一轮已经核验的出版记录，修正后的 Oerder–Meyr DOI 为 **10.1109/26.1476**；旧错误 DOI 不再出现。其余 5 条为书籍，没有为凑 DOI 而添加记录或更换版本。

| 修正项 | 源数据核验 | 实际 PDF / 官方样式输出 |
| --- | --- | --- |
| [25] Oerder–Meyr DOI | `10.1109/26.1476` 与目标题名、1988、36(5):605–612 匹配 | 官方 bst 不打印该条仅有的 doi 字段；PDF 没有旧错误 DOI，也不能声称已完整显示新 DOI |
| [2] Sergei Tretyakov | 作者字段拼写正确 | 七位作者按样式缩略为 Di Renzo et al.；不能从 PDF 看到所有作者全名 |
| [9] Dong In Kim | 已列入第六位作者 | PDF 明确显示 **D. I. Kim** |
| [34] Johnathan Corgan | 完整给名已正确 | PDF 按姓名缩写规则显示 **J. Corgan** |
| [7] 文章编号 1197240 | 源字段为 1197240，与 Frontiers 记录匹配 | PDF 正确输出数值 **1197240**，现有 bst 的前缀为 `p.`，未伪称其已经输出 `Art. no.` |

逐条当前字段、文献编号及对照来源见 `metadata_checks.json`。本轮沿用 `reports/taes_reference_review/metadata_audit.json` 中本日已经直接核验的 Crossref、出版社和作者记录，复核 fa77e21 的修正及当前编译输出，未把“能解析 DOI”等同于“文章身份匹配”。原核验的完整证据及初始字母/书籍 DOI 等范围限制仍见上一轮报告。

现用官方样式的 DOI、作者缩写和文章号前缀是上述输出限制；本次没有更换或修改 bst，也没有为强行显示所有元数据而扩充文献内容。

## Conclusion 与正文保护

已检查 `sections/08_conclusion.tex` 及 PDF 第 14 页：**不再出现 Oracle Block-Structure Control、oracle/blockwise 或块结构控制讨论**。Conclusion 保留用户本轮关于高 SNR CNN 损失及随机复增益相位敏感性的修订；未进一步润色。

54 个编号公式、80 个源标签、35 处 ref/eqref 均正常解析。Algorithm 1/2 保持原内容及编号。Section II–VII 的全部源文件、已有图像和实验文件与 fa77e21 的 SHA-256 一致。

## 编译记录与剩余提示

使用 Tectonic 0.17.0、BibTeX 0.99d、现有 IEEEtaes.cls/IEEEtaes.bst、前轮验证过的 subfig/caption3，以及既有 algorithm.sty 注释编码兼容层。在论文模板目录执行：

```sh
XDG_CACHE_HOME=/tmp/ris-tex-cache /tmp/ris-tectonic/tectonic -C \
  -b http://127.0.0.1:18763/tex.tar \
  -Z search-path=/tmp/ris-tex-check \
  -Z search-path=/tmp/taes-layout-fbe592c/tex-deps \
  --keep-logs --keep-intermediates --outdir /tmp/taes-final-fa77e21 pc_drlu_draft.tex
```

本机缓存及临时宏包目录不是仓库自带依赖；来源与哈希沿用前轮工具链记录。完整编译控制台、BibTeX 日志、生成的 `.bbl` 和压缩后的最终 TeX 日志保存在本目录。

- 无编译错误、Overfull、balance 输出警告、缺字、未定义引用或越出页面的文字；BibTeX 无警告。字体嵌入，插图仍为矢量。
- 保留 **3 处 Underfull hbox**：引言第 40–41 行、生成 `.bbl` 第 57–58 行（[6]）、第 98–99 行（[13]）。均为松散断行提示，不是缺字或裁切；没有为消除提示修改正文、题名或作者内容。
- 保留官方类内部自报 IEEEphot 的已有身份提示，以及投稿元数据占位符。本轮不修改官方模板。
- 对全部 709 个基线文件进行哈希检查；最终仅主 TeX 的分栏控制和论文 PDF 两个既有文件改变，**其余 707 个文件字节不变**。结构化检查结果见 `verification.json`。

main 保持 `507ef8cc4d6d120b2a55dcd11d68b470d5237c4a`，独立 W 研究分支保持 `0612f65cf9d427eb2423a5380885fd014702b46e`。PR #1 保持 Open、Draft、未合并。历史报告、源目录辅助文件及原有实验记录未覆盖。

解析与核验工具沿用 [citation-management SKILL.md](/home/gzh/.agents/skills/citation-management/SKILL.md)；工具来源文献及方法已记于 `reports/taes_reference_review/REPORT.md`，未加入论文的 35 条参考文献。临时渲染与布局检查文件位于 `/tmp/taes-final-fa77e21/`。
