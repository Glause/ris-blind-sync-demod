# TAES 最终生成与编译检查

日期：2026-11-13。基线：`97cbd44ae61b18549da310afe7bbde71cd6cc37f`；分支：`refactor/taes-paper-and-cleanup`。

## 生成结果

已依据本次更新后的 `reports/taes_final_review/figures.py`，仅执行其 Figure 5 绘图代码及共用保存设置，在独立临时目录生成 `final_structure_phase_controls`，同步 PDF、EPS、PNG 到论文 figures 目录。未运行实验、训练或数据生成。

- 图例已核实为 `Oracle block/raw`、`Oracle block/reg`、`Samplewise/reg`。生成的图和最终论文 PDF 都不含 `Blind block` 或旧的 `Blind sample/reg`。
- PDF/EPS 为矢量输出；EPS 经 Ghostscript 解析通过。PNG 为 2139 × 745，约 300 dpi。
- 原始结果、历史 results 目录内图片及其清单保留不动。本次生成使用相同结果数组和绘图数值代码，只采用更新后的图例。

| 交付图像 | SHA-256 |
| --- | --- |
| PDF | `048a631aa7b2a253b409db1f07dcaa4866979279b4e4259d43e4e7605941c1e9` |
| EPS | `b6971deda98705fda7c7c4d7b5c8bf6b3729c8f51955da0267f47a16c73eec23` |
| PNG | `2abac95e5b013b328e2be1bfef777439b3100ec71491d6b7128a70197513c3ad` |

## 中英文同步检查

- 一般门宽定义一致：英文 `sections/04_mathematical_solver.tex:43` 和中文稿 412 行均为 `G=⌊M/2⌋`；中文 Algorithm 1 的 577 行改为变量 G。
- 英文实验设置 `sections/07_experiments.tex:7` 明确 `G=160`。中文实验部分 732 行保留 M=320，可由一般定义推出 G=160，但 736 行的预算列表未再次显式列出 G；数值一致，无需改动。
- 中英文均采用逐采样点调制向量；16 个生成块、每块 20 个采样点位于实验设置中。Blockwise 在两稿均为利用生成器块结构的 Oracle 对照。未发现将该对照变为主模型的修改。
- 三张实验表共 90 项数值，与已有结果文件及对应中文表格按显示精度一致；未改任何实验数字或结论。

## 编译与排版检查

使用 Tectonic 0.17.0、原有 IEEEtaes.cls/IEEEtaes.bst，在临时目录执行 TeX → BibTeX → TeX → PDF。沿用本机既有第三方 algorithm.sty 注释编码兼容层，官方 IEEE 文件未修改；其来源见 `reports/taes_final_review/toolchain_comment_encoding.json`。

工作目录为 `manuscript/IEEE_TAES_regular_template_latex/`，实际编译命令：

```sh
XDG_CACHE_HOME=/tmp/ris-tex-cache /tmp/ris-tectonic/tectonic -C \
  -b http://127.0.0.1:18763/tex.tar -Z search-path=/tmp/ris-tex-check \
  --keep-logs --keep-intermediates --outdir /tmp/taes-final-compile-97cbd44 pc_drlu_draft.tex
```

以上工具、bundle 服务及缓存为本机临时环境，非仓库自带依赖。

最终 PDF：**13 页，213,391 字节**。SHA-256：`81f0770897a243d2898676099819a5e33a3442bf373bc54c77a51b8521db7cba`。

- 实际编译的 13 个 TeX 文件中，56 个公式编号、69 个标签、34 处 ref/eqref 和 6 条参考文献均正常；无重复标签、未定义引用、缺字或 Overfull/Underfull。
- Algorithm 1、2 分别在第 7、8 页，完整无截断；Proposition 1 及 Proof 在第 4 页正常。
- 框架图及 QPSK 凸包在第 3、4 页；Figure 3/4 和 Table I/II 在第 11 页；Table III 与更新后的 Figure 5 在第 12 页。逐页渲染检查未见裁切、重叠或文字越出页面；字体均嵌入，插图无栅格嵌入。
- **保留的排版现象**：参考文献 [2] 的 DOI 在第 12/13 页之间续行，末页留白较多；不是未定义引用，未为此调整文字或模板。
- 原有提示仍存在：提供的 IEEEtaes 类内部声明为 IEEEphot。卷期、DOI、单位、邮箱等投稿元数据仍有占位符；本轮未代填或修改。

## 变更保护

相对 97cbd44，仅提交 Figure 5 三种格式、重新编译的论文 PDF 和本报告。其余已跟踪文件经 SHA-256 复核不变，包括中英文人工修订、绘图源文件、算法、数学推导、模型参数、数据、checkpoint 和官方模板。

main 保持 `507ef8cc4d6d120b2a55dcd11d68b470d5237c4a`；独立 W 研究分支保持 `0612f65cf9d427eb2423a5380885fd014702b46e`。不修改或合并 PR #1。

临时日志、检查脚本、哈希快照及逐页渲染位于 `/tmp/taes-final-compile-97cbd44/`，不作为永久归档；本报告更新上一轮报告，历史版本保留于 Git。
