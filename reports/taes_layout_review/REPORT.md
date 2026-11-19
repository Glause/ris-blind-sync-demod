# TAES 独立子图生成与编译检查

日期：2026-11-14；基线：`fbe592c559a62b3efdebe202b95076e1825c5853`；分支：`refactor/taes-paper-and-cleanup`。

## 结果

完整 PDF **13 页，390,390 字节**。SHA-256：`555750b80f97681f483e7d96cfadad02f50833c848a378b0d8f7b1ffbe72b997`。

保留用户的独立图像及 LaTeX 子图设计，没有退回 Matplotlib 多 panel 拼图，也没有改写正文、图注、数学、算法或实验结论。所有图均已同步到 `manuscript/IEEE_TAES_regular_template_latex/figures/`：

- `final_confirmation_delay_mae`、`final_confirmation_hit`、`final_confirmation_accuracy`；
- `final_candidate_recall_round1`、`final_candidate_recall_round3`；
- `single_record_frozen_phase/window`、`single_record_math_phase/window`、`single_record_cnn_phase/window`（六个独立文件组）；
- 按更新后脚本生成的 `final_structure_phase_controls`，现为独立随机相位图。

共 **12 组、36 个 PDF/EPS/PNG 文件**；PDF/EPS 为矢量图，12 个 EPS 均经 Ghostscript 解析通过，PNG 均约 300 dpi。完整文件名、哈希与像素尺寸见 `verification.json`。历史多 panel 图与 results 目录中的实验记录、图片和清单均未覆盖。

## 必要的排版处理

1. **保留 subfig。** 初次编译失败仅因本机缺少 `subfig.sty`；补齐与现有内核匹配的 TeX Live 2022 宏包后，`\usepackage[caption=false,font=footnotesize]{subfig}` 正常工作，未发现 IEEE 类或 caption 冲突。未替换子图实现或修改官方 IEEE 文件。
2. **只补偿三列性能图的缩放字号。** 原导出字体经 `.315\textwidth` 缩放后文字很小；保持 3.45×2.45 英寸画布、曲线、坐标数据、图例内容和三列布局，只将三张性能图的导出字号/轴字号设为 11、图例设为 10。其余图保持原字号。绘图程序去除 rcParams 设置后的 AST 与基线完全相同，数值处理未变。
3. **末页使用模板原生分栏断点。** 直接调用通用 `balance` 曾引入输出警告和 1.5 pt 竖向溢出，因此最终不使用该调用；在主 TeX 的参考文献前加入 `\IEEEtriggeratref{2}`。保留图文顺序，参考文献 [2] 起进入右栏，消除原来的整栏空白。末页仍有正常的结尾留白；没有调整模板尺寸、间距、字号或强行压缩页数。

| 对象 | 总图号及子图号 | PDF 页码 |
| --- | --- | ---: |
| 整体框架、QPSK 凸包 | Figure 1、2 | 3、4 |
| 三张性能图 | Figure 3(a–c) | 10 |
| 两张候选召回图 | Figure 4(a–b) | 11 |
| 六张单记录图 | Figure 5(a–f) | 12 |
| 随机复增益相位 | Figure 6 | 13 |
| 召回表、SNR 结果表 | Table I、II | 11 |
| Algorithm 1、2 | 保持原编号 | 7、8 |

逐页检查了所有 13 页，重点检查修改后第 10–13 页：子图编号按组重新从 (a) 开始；总图编号、caption 和引用正确；曲线、坐标、窗口插图及错误点可辨，无裁切或重叠。实验图分布在第 10–13 页，没有集中到附后的纯图页；第 11 页保留两张表及召回图，并有正文衔接。未改动用户设置的 figure/figure* 布局及浮动参数。

## 生成与编译复现

实际执行更新后 `figures.main()` 与 `qualitative.main()`，使用新的临时输出目录，避免其默认输出路径覆盖历史结果或选样报告。等价的生成步骤（在仓库根目录）为：

```python
from pathlib import Path
from tempfile import mkdtemp
from reports.taes_final_review import figures, qualitative
import shutil

root = Path.cwd()
stage = Path(mkdtemp(prefix="taes-layout-"))
performance = stage / "performance"
performance.mkdir()
for name in ("uncertainty.json", "cnn_seed_mean_statistics.json", "candidate_recall.csv"):
    (performance / name).symlink_to(root / "results/taes_final_review" / name)
figures.OUT = performance
figures.main()
qualitative.AUDIT = stage / "selection"
qualitative.FIGURES = stage / "qualitative"
qualitative.main()
for folder in (performance / "figures", qualitative.FIGURES):
    for path in folder.iterdir():
        if path.suffix in (".pdf", ".eps", ".png"):
            shutil.copyfile(path, root / "manuscript/IEEE_TAES_regular_template_latex/figures" / path.name)
```

使用已有 Python 环境并设置 `PYTHONPATH=.:src`。上述流程没有调用训练、求解或信号生成。单记录仍为 **seed 130117、−2 dB、训练初始化 0**；三方法误差 +4/+1/0，准确率 30.625%/76.250%/88.125%。与上一轮选样报告除图像哈希外全部字段一致。

编译在论文模板目录执行：

```sh
XDG_CACHE_HOME=/tmp/ris-tex-cache /tmp/ris-tectonic/tectonic -C \
  -b http://127.0.0.1:18763/tex.tar \
  -Z search-path=/tmp/ris-tex-check \
  -Z search-path=/tmp/taes-layout-fbe592c/tex-deps \
  --keep-logs --keep-intermediates --outdir /tmp/taes-layout-fbe592c pc_drlu_draft.tex
```

临时宏包取自 `https://ftp.tu-chemnitz.de/pub/tug/historic/systems/texlive/2022/tlnet-final/archive/` 的 `subfig.tar.xz`、`caption.tar.xz`，解压 `tex/latex/subfig`、`tex/latex/caption` 后加入搜索路径。使用 subfig 1.3、caption3 2.3b，来源和哈希见 `verification.json`。其余工具链沿用既有缓存及第三方 algorithm.sty 的注释编码兼容层；这些本机路径与缓存不是仓库自带依赖。

## 检查与变更保护

- 54 个编号公式、80 个源标签、35 处 ref/eqref、6 条参考文献全部解析；11 个子图标签分别映射为 3a–c、4a–b、5a–f。
- 无 Overfull/Underfull、未定义引用、缺字、浮动体过大或宏包冲突提示；字体全部嵌入，论文 PDF 无栅格图像嵌入。仅保留原有 IEEEtaes 类内部声明为 IEEEphot 的提示。
- 当前基线两张实验表共 **78 个数值项**与现有结果及中文稿按显示精度一致；未恢复人工删去的 Oracle 结构控制小节或表格。
- 相对 fbe592c，全部章节、中文稿、qualitative.py、算法、数据、checkpoint 和官方模板字节不变；已有 661 个文件中仅 6 个交付/排版相关文件更新，其余 655 个不变。新增内容为独立图像及本目录审计文件。
- main 保持 `507ef8cc4d6d120b2a55dcd11d68b470d5237c4a`；W 研究分支保持 `0612f65cf9d427eb2423a5380885fd014702b46e`。PR #1 保持 Open、Draft、未合并。

本轮源数据和图像哈希见 `generation.json`，编译及完整性结果见 `verification.json`。临时日志、宏包和逐页渲染位于 `/tmp/taes-layout-fbe592c/`；历史报告不覆盖。原有投稿元数据占位符保留，不在本轮处理范围。
