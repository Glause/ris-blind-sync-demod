# 论文结果

当前论文采用 [Potts/Viterbi 复验](potts_confirmation/README.md)。[figures/](figures/) 是论文图件的独立导出，提供矢量 PDF、EPS 和 300 dpi PNG。LaTeX 源文件负责子图编号和图注。

[原 EXPP-I 表格与汇总](tables/) 和 [出图输入](figure_inputs/) 保留供历史复现。下文的锁定队列 4f604720fec2 与 EXPP-I 出图命令对应原版论文。当前稿件的生成命令见 Potts/Viterbi 复验说明。

## 本地归档与复算

原始观测、逐窗轨迹、冻结运行结果和旧实验均保存在本地忽略目录 \`archive/results/\`，内部仍按原实验目录组织。归档内的历史说明和脚本命令使用归档前的路径，阅读时把被移动的输入路径 \`results/…\` 对应到 \`archive/results/…\`。需要原样执行旧流程时，可在单独的复现目录恢复原目录结构。

在项目根目录运行以下命令，可从锁定的结果重绘英文稿 Fig. 3–7，更新本目录中的 PDF、EPS、PNG 以及稿件使用的子图和图注。若已安装 Times New Roman，可省略 `--font-dir`。

```sh
PYTHONPATH=.:src python reports/taes_manuscript_consolidation/presentation.py --experiments-only --font-dir "/path/to/Times New Roman"
```

[逐窗复核脚本](../reports/taes_revision_20261119/check_frozen_results.py)和完整扫描汇总脚本会自动读取本机归档中的输入。

全量实验的 2400 个独立运行包和后验验证的单个归档包以 `.tar.xz` 形式留存，已按原始 SHA-256 清单去除解包副本。逐窗复核、主结果聚合和完整扫描汇总均可直接读取压缩包。复跑需要原始目录结构的历史脚本时，应按归档内的 `REPRODUCE.md` 解压所需数据。

另一台机器可从[清理前的 Git 快照](https://github.com/Glause/ris-blind-sync-demod/tree/7e29d3a872bceac33949317ef32bf660a18a34b4/results)取回当时已跟踪的实验文件和压缩包。逐窗复核还需要本机归档里保留的补充扫描轨迹。

脉压汇总用冻结观测和已保存的判决序列计算。可在本地归档可用时运行 [pulse_compression.py](../reports/taes_manuscript_consolidation/pulse_compression.py) 复算，再用论文出图脚本重建图件。单记录图沿用预设的验证实例，缺少的四种基线输出在该记录上补算。
