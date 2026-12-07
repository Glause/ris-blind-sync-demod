# 当前论文结果

- [tables/](tables/) 保存全量扫描和配对统计的汇总、候选召回与 CNN 诊断、补齐扫描的逐记录指标以及保持时长补充实验。新增脉压数据见[跨 SNR 汇总](tables/pulse_compression_summary.csv)和[验证记录逐算法统计](tables/validation_compression.json)。
- [figures/](figures/) 保存当前英文稿实际引用的 18 个独立图件，包括整合接收机主线与 CNN 支路的图 1、图 5 的七组逐算法子图，以及两张跨 SNR 脉压诊断。每张图提供同名 PDF、300 dpi PNG 和 EPS。实验图的 PDF 和 EPS 均使用矢量曲线和嵌入的 Times New Roman 字体。
- [figure_inputs/](figure_inputs/) 保存重建论文表图需要的小型输入，包括锁定配置、验证实例和 CNN 输出。

完整测试队列是 4f604720fec2，包含 200 个独立种子、6 个 SNR 和 2 种常增益条件。补充保持时长试验另用 100 个种子。详见[完整扫描结果](../reports/taes_manuscript_consolidation/FULL_200_RESULTS.md)及[中文扩展稿](../manuscript/中文学位论文扩展稿.md)。

[layer2_locked/](layer2_locked/) 保存 Potts/Viterbi 的逐记录结果和汇总，适用范围见[方法说明](../docs/claude-method-review.md)。

## 本地归档与复算

原始观测、逐窗轨迹、冻结运行结果和旧实验通过本地忽略路径 `archive/results/` 读取。该路径可用软链接指向项目外的本地归档，内部仍按原实验目录组织。归档内的历史说明和脚本命令使用归档前的路径，阅读时把被移动的输入路径 `results/…` 对应到 `archive/results/…`。需要原样执行旧流程时，可在单独的复现目录恢复原目录结构。

在项目根目录运行以下命令，可从锁定的结果重绘英文稿 Fig. 3–7，更新本目录中的 PDF、EPS、PNG 以及稿件使用的子图和图注。若已安装 Times New Roman，可省略 `--font-dir`。

```sh
PYTHONPATH=.:src python reports/taes_manuscript_consolidation/presentation.py --experiments-only --font-dir "/path/to/Times New Roman"
```

[逐窗复核脚本](../reports/taes_revision_20261119/check_frozen_results.py)和完整扫描汇总脚本会自动读取本机归档中的输入。

全量实验的 2400 个独立运行包和后验验证的单个归档包以 `.tar.xz` 形式留存，已按原始 SHA-256 清单去除解包副本。逐窗复核、主结果聚合和完整扫描汇总均可直接读取压缩包。复跑需要原始目录结构的历史脚本时，应按归档内的 `REPRODUCE.md` 解压所需数据。

另一台机器可从[清理前的 Git 快照](https://github.com/Glause/ris-blind-sync-demod/tree/7e29d3a872bceac33949317ef32bf660a18a34b4/results)取回当时已跟踪的实验文件和压缩包。逐窗复核还需要本机归档里保留的补充扫描轨迹。

脉压汇总用冻结观测和已保存的判决序列计算。可在本地归档可用时运行 [pulse_compression.py](../reports/taes_manuscript_consolidation/pulse_compression.py) 复算，再用论文出图脚本重建图件。单记录图沿用预设的验证实例，缺少的四种基线输出在该记录上补算。
