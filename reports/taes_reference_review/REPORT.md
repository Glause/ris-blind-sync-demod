# TAES 文献与论文完整性检查

日期：2026-11-14；基线：`65a2f23ec5c7496360929d6cf390e99c3fbe7a63`；分支：`refactor/taes-paper-and-cleanup`。

## 结论

英文稿已完整运行 TeX → BibTeX → 多轮 TeX → PDF，最新 PDF **16 页、406,403 字节**。论文最终参考文献数量为 **35 篇**，全部在引言引用；不是新增 35 篇再加旧稿 6 篇。编号 [1]–[35] 连续，无重复条目、未定义 key 或未使用条目，四处 `In [x], ...` 均无双重方括号。

**编译成功不等于书目完全正确。** 本次确认 1 处 DOI 指向错误文章、3 处作者信息不一致、1 处文章编号缺失，并发现标题缩写大小写及原有分栏断点问题。具体如下。依照本轮保留内容的要求，**没有修改任何英文源文件、references.bib、中文稿或中文学位论文扩展稿，也没有改数学、算法、实验数据及结论**；仅交付新 PDF 与本目录报告/核验材料。

PDF SHA-256：`311e1dc67c907377f18b97402e4b5f072572bfa003bbe9e8287645652d1035ff`。

## 已确认的书目问题：仅报告，未修改

位置均相对于 `manuscript/IEEE_TAES_regular_template_latex/`。

| 编号 / key | 具体位置 | 核验结果 |
| --- | --- | --- |
| [25] `oerder1988digital` | `references.bib:237–241` | **DOI 错配**：`10.1109/26.2750` 对应 Y.-C. Wang、L. B. Milstein 的 *Rejection of multiple narrow-band interference in both BPSK and QPSK DS spread-spectrum systems*，36(2):195–204；所列 Oerder–Meyr 题名及 36(5):605–612 应对应 **10.1109/26.1476**。注册 DOI 能解析并不意味着它指向正确文献。 |
| [9] `huynh2018ambient` | `references.bib:138–142` | **漏列第六作者 Dong In Kim**。Crossref 与作者 arXiv 版本均列六位；当前 BibTeX 只有五位。 |
| [2] `diRenzo2020smart` | `references.bib:90` | BibTeX 拼作 **Sergei Tretiakov**，出版记录为 **Sergei Tretyakov**；属于出版姓名拼写不一致，不据此认定为不同研究者。 |
| [34] `oshea2016radio` | `references.bib:263` 的 author 字段 | BibTeX 给名为 **John Corgan**，出版元数据与作者 arXiv 版本为 **Johnathan Corgan**。应以出版署名为依据核对；本次不代改。 |
| [7] `haider2023risisac` | `references.bib:124–128` | **缺文章编号 1197240**。Frontiers 官方页明确列出该定位号；当前 PDF 只有卷 3 和年份，定位信息不完整。 |

证据来源：[当前错误 DOI 的注册记录](https://api.crossref.org/works/10.1109/26.2750)、[Oerder–Meyr 正确记录](https://api.crossref.org/works/10.1109/26.1476)、[Huynh 出版记录](https://api.crossref.org/works/10.1109/COMST.2018.2841964)及[作者版本](https://arxiv.org/abs/1712.04804)、[Di Renzo 出版记录](https://api.crossref.org/works/10.1109/JSAC.2020.3007211)、[O'Shea 出版记录](https://api.crossref.org/works/10.1007/978-3-319-44188-7_16)及[作者版本](https://arxiv.org/abs/1602.04105)、[Frontiers 官方页](https://www.frontiersin.org/journals/signal-processing/articles/10.3389/frsip.2023.1197240/full)。

## 逐条核验与格式提示

`reference_audit.csv` 按最终编号逐条列出 35 篇的作者、题名、刊会/出版社、年份、卷、期、页码或文章号、DOI 检查状态及来源。`metadata_audit.json` 同时保留原 BibTeX 字段、出版记录字段、逐字段判断和说明；`publisher_metadata.json` 为精简出版记录目录。

| 编号 | Key | 核验摘要 |
| --- | --- | --- |
| 1 | basar2019wireless | 作者、题名、IEEE Access 7:116753–116773、2019、DOI 匹配；连续卷无期号。 |
| 2 | diRenzo2020smart | 2020、38(11):2450–2525、题名及 DOI 匹配；作者拼写见上。 |
| 3 | wuZhang2019joint | 作者、题名、2019、18(11):5394–5409、DOI 匹配。 |
| 4 | huang2019energy | 作者、题名、2019、18(8):4157–4170、DOI 匹配。 |
| 5 | wu2020towards | 作者、题名、2020、58(1):106–112、DOI 匹配。 |
| 6 | bidabadi2025survey | 作者、题名、2025、卷 257、文章号 110963、DOI 匹配；PDF 的 p.110963 应作为文章号格式问题处理。 |
| 7 | haider2023risisac | 题名、2023、卷 3、DOI 匹配；缺文章号。全名相同，但出版社将 Asif Haider 作复合姓，当前 BibTeX 姓名分段建议核对。 |
| 8 | liu2013ambient | 六位作者、合并 title+subtitle 后的题名、SIGCOMM 2013、39–50、DOI 匹配。 |
| 9 | huynh2018ambient | 题名、2018、20(4):2889–2922、DOI 匹配；漏作者。期刊名 and/官方 & 属于名称规范差异。 |
| 10 | wang2016ambient | 作者、题名、2016、64(11):4836–4846、DOI 匹配。 |
| 11 | yang2018modulation | 作者、题名、2018、66(3):1219–1233、DOI 匹配。 |
| 12 | long2020symbiotic | 作者、题名、2020、7(2):1350–1363、DOI 匹配。 |
| 13 | boyer2014backscatter | 作者、题名主体、2014、62(3):770–785、DOI 匹配；元数据题名前的 Invited Paper 是类别标记。 |
| 14 | kellogg2014wifibackscatter | 作者、合并副题后的题名、SIGCOMM 2014、607–618、DOI 匹配；Aaron N. 的中间首字母在 Crossref 中省略。 |
| 15 | bharadia2015backfi | 作者、主副题、SIGCOMM 2015、283–296、DOI 匹配；会议长名称与常规简称可对应。 |
| 16 | klauder1960chirp | 四位作者首字母、题名、1960、39(4):745–808、DOI 匹配；电子上线日期 2013 不是原出版年。 |
| 17 | levanon2004radarsignals | 作者、书名、Wiley、2004 年匹配；官方电子书 DOI 10.1002/0471663085 可选。 |
| 18 | richards2014radar | McGraw-Hill 官方页确认 Mark A. Richards、第 2 版、2014 年、书名及出版社；未确认本版独立 DOI。 |
| 19 | roberton2003chirped | 作者首字母、题名、卷 1、611–614、DOI 匹配；2003 由正式会议名确认，Crossref 缺有效 issued 日期。 |
| 20 | sturm2011waveform | 作者、题名、2011、99(7):1236–1259、DOI 匹配。 |
| 21 | zhang2025ncdcft | 作者、题名、2025、61(1):135–150、DOI 匹配。 |
| 22 | proakis2008digital | 官方课程页确认两位作者及第 5 版，ISBN 馆藏记录确认 2008 年；未确认本版 DOI。 |
| 23 | gardner1986timing | 出版记录 F. Gardner、题名、1986、34(5):423–429、DOI 匹配；Floyd M. 的全名扩展未由该条元数据独立证实。 |
| 24 | mueller1976timing | 出版记录 K. Mueller/M. Muller、题名、1976、24(5):516–531、DOI 匹配；Kurt H./Markus 的全名扩展未独立证实。 |
| 25 | oerder1988digital | 所列题名、作者首字母、1988、36(5):605–612 对应正确目标文章；DOI 错配见上。 |
| 26 | nasir2016timing | 作者、题名、2016、卷 2016、文章号 180、DOI 匹配；期 1 未列，PDF 的 p.180 应与文章号区分。 |
| 27 | boyd2004convex | 作者官网和 Crossref 确认作者、书名、Cambridge、2004；DOI 10.1017/CBO9780511804441 可选。 |
| 28 | boyd2011admm | 五位作者、题名、2011、3(1):1–122、DOI 匹配。 |
| 29 | liu2024exppI | 五位作者、题名、2024、72:4541–4556、DOI 匹配；连续卷无期号。 |
| 30 | liu2024exppII | 五位作者完整姓名、题名、2024、72:4557–4572、DOI 匹配；元数据对 Anthony Man-Cho So 的姓分段不同，不机械照抄。 |
| 31 | xu2025coa | 作者、题名、2025、73(8):5993–6007、DOI 匹配。 |
| 32 | guo2025hmo | 作者、题名、2025、25(15):28585–28596、DOI 匹配；初次查询 429 后重试成功。 |
| 33 | absil2008optimization | 作者官方书页确认三位作者、题名、Princeton、2008、ISBN；电子版 DOI 10.1515/9781400830244 可选。 |
| 34 | oshea2016radio | 题名、2016、213–226、父书 Engineering Applications of Neural Networks、DOI 匹配；作者给名不一致见上。 |
| 35 | oshea2017deepwireless | 作者、题名、2017、3(4):563–575、DOI 匹配。 |

范围与限制：30 个已填 DOI 均能取得注册记录，但只有 29 个指向所列文章；另外 5 条是书籍，DOI 不是必填字段。书籍卷、期及整书页码不适用，不作为缺项。只提供首字母的出版记录不能独立证实完整给名。书籍信息除 Crossref 外，交叉核对了 [Wiley](https://www.wiley.com/en-us/Radar+Signals-p-9780471473787)、[McGraw-Hill/AccessEngineering](https://www.accessengineeringlibrary.com/content/book/9780071798327)、[Proakis 官方课程页](https://highered.mheducation.com/sites/0072957166/information_center_view0/)及 [ISBN 馆藏记录](https://openlibrary.org/api/books?bibkeys=ISBN:9780072957167&format=json&jscmd=data)、[Boyd 作者页](https://web.stanford.edu/~boyd/cvxbook/)、[Absil 作者页](https://sites.uclouvain.be/absil/amsbook/)。

格式检查的其他发现：

- 35 个条目均符合当前 BibTeX 解析及必填字段要求；citation-management 验证器报 0 错误、0 重复、5 条推荐字段提示（Haider 定位号、四本书 ISBN）。没有把推荐 ISBN 缺失等同于错误。
- 多个题名中的专用缩写未加大小写保护，官方样式实际生成 `em/ris`、`Ris-aided`、`ofdm`、`rfid/mimo`、`rf-powered`、`lfm`、`bpsk/qpsk`，以及 `Backfi/Wifi`、`part i/ii`。涉及 [6]、[7]、[11]、[13]–[15]、[21]、[23]、[29]–[30]。这是输出格式问题，未为修复它修改 BibTeX。
- [6]、[26] 使用数字文章编号，不能把 110963 或 180 当成真实单页页码；[7] 的定位号则完全缺失。后续如修订应采用当前样式可正确渲染的文章号表示。
- 现用 IEEE 样式不为每个只含 doi 字段的条目统一打印 DOI；本次 DOI 核查针对源条目及外部元数据，不把“PDF 没显示 DOI”当成注册失败。
- 标准搜索工具出现连接失败；核验改用直接 Crossref API、出版社/作者页面和必要的馆藏记录。出版社访问挑战页/403 未被当成 DOI 无效；详细字段来源已保存。本次不声称逐篇重新审读 35 篇全文。

## Citation 与逻辑衔接检查

1. 所有 35 个 key 在引言、数据库、生成的 `.bbl`、`.aux` 中对应，实际 PDF 中 [1]–[35] 各出现一次作为参考文献条目标签。重复引用同一 key 是正常正文引用，不是重复文献。
2. `sections/01_introduction.tex:22,25,28` 的四处被动叙述正常生成 **In [31]、In [32]、In [21]、In [26]**。源文没有 `[\cite{...}]`，PDF 没有双重方括号。
3. 背景“RIS/backscatter → 数据调制 LFM → 时延与离散序列耦合 → 松弛优化 → 残差学习”的动机链与实际接收机一致；没有把背景中的 ADMM 写成本接收机算法。
4. 五项贡献依次对应 Section II 的全记录模型、Section III/VI 的固定增益极点条件及收敛限制、Section IV/Algorithm 1 的候选搜索、Section V/Algorithm 2 的有界 CNN 修正、Section VII 的匹配验证/候选诊断/单记录/时间/不确定性。引言没有把固定增益的全局极点结论扩展成联合有限迭代全局收敛保证。
5. 组织段的 II–VII 引用与实际标题逐项一致；VIII Conclusion 正常存在，组织段未单独提到它，不构成错误交叉引用。known LFM、未知整数 delay/复增益/samplewise 四态序列、软二次变化、CNN 只改窗口等定义与 Method 一致。
6. **文献支撑提示**：引言第 13 行关于雷达神经网络的 waveform recognition、target processing、interference-related tasks 概述未紧接对应雷达文献；附近 [34]、[35] 直接讨论无线调制识别/物理层学习。它不是 Method 的逻辑矛盾，但该具体雷达应用句的引用支撑仍可加强。本轮未补文献或改写。

## 编译与版面记录

使用原 IEEEtaes.cls/IEEEtaes.bst、Tectonic 0.17.0（BibTeX 0.99d）及前轮已验证的 subfig/caption3 宏包，在论文模板目录执行：

```sh
XDG_CACHE_HOME=/tmp/ris-tex-cache /tmp/ris-tectonic/tectonic -C \
  -b http://127.0.0.1:18763/tex.tar \
  -Z search-path=/tmp/ris-tex-check \
  -Z search-path=/tmp/taes-layout-fbe592c/tex-deps \
  --keep-logs --keep-intermediates --outdir /tmp/taes-references-65a2f23 pc_drlu_draft.tex
```

工具链使用本机缓存及既有第三方 algorithm.sty 注释编码兼容层，不修改官方模板。完整编译控制台、BibTeX 日志、生成的 bibliography 和本轮校验结果均保存在本目录。缓存及上述临时路径不是仓库自带依赖。

- 最终 16 页；54 个编号公式、80 个源标签、35 处 ref/eqref 全部解析。Algorithm 1/2 位于第 8/9 页，主要实验图 3/4/5/6 位于第 12/12/13/14 页。
- BibTeX 无警告或错误；无未定义引用、缺字、Overfull、越界文字。字体嵌入，图片保持矢量。引言、参考文献页已目视检查。
- 最终 TeX 日志有 **两处 Underfull hbox**：引言第 40–41 行（贡献列表末项），及生成 `.bbl` 第 57–58 行（[6]）；为松散断行提示，非编译失败，按要求未改写来消除。
- 原类文件自报 IEEEphot 的身份提示和投稿元数据占位符继续保留。
- **原有分栏断点已不适合当前文献规模**：`pc_drlu_draft.tex:48` 的 `\IEEEtriggeratref{2}` 把 [2] 强制推到下一页，第 14 页右栏只排参考文献 [1]，留下大块空白；[32] 在第 15/16 页之间续排，第 16 页有较多留白。本轮只检查并输出原样 PDF，没有自行调整断点、浮动参数或末页平衡。这是待后续授权处理的排版问题，不影响引用编号解析。

## 文件保护与工具来源

编译和审计结束、复制 PDF 前，全部 **698 个基线已跟踪文件 SHA-256 均保持不变**。之后只更新论文 PDF，新增本目录审计文件；英文 Introduction、Section II–VIII、references.bib、两个中文 Markdown 稿、数学、算法、数据和 checkpoint 均不变。中文学位论文扩展稿本轮仅作字节保护检查，未声称重新审阅其全部学术内容。

main 保持 `507ef8cc4d6d120b2a55dcd11d68b470d5237c4a`；独立 W 研究分支保持 `0612f65cf9d427eb2423a5380885fd014702b46e`；PR #1 保持 Open、Draft、未合并。历史报告及源目录辅助文件不覆盖；本轮 bibliography 中间产物单独存档，PDF 来自本轮完整编译。

核验方法采用本机 [citation-management SKILL.md](/home/gzh/.agents/skills/citation-management/SKILL.md) 的解析和必填字段检查，并进行了独立出版记录身份比较。工具来源另列于本报告：T. Kassis、V. Agarwal、Y. He、D. Patel、A. M. Brueckner，*Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*，2026，[arXiv:2609.00065](https://arxiv.org/abs/2609.00065)，作者及题名已按当前 arXiv 记录核实。**此工具来源未加入论文参考文献，论文数量仍为 35。**
