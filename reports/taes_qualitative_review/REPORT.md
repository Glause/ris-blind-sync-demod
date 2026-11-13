# TAES 单记录定性分析交付

日期：2026-11-13；基线：`7f13c9042a800345c90e55ebdd3f004c75e3004d`；分支：`refactor/taes-paper-and-cleanup`。

## 记录与选择依据

已检查旧 `single_record_success_failure`、`single_record_harm`、对应脚本及 `cases.json/cases.signals.npz`。旧 success/failure 为 −4 dB、seed 10001/9999，旧 harm 为 −2 dB、seed 10106，分别记录旧 math/CNN 误差 +1/0、−1/−3、0/−1。这些记录未保存当前 Confirmed math 的对应输出，CNN 也属于历史训练版本。因此保留旧图与 trace 原样，改为直接读取新确认集已归档的信号和三方法输出，不重新求解或生成数据。

对正实增益确认集中 −4、−2、0 dB 的全部 **600 条**记录进行比较，固定使用 CNN 训练初始化 **0**（最低编号，不按准确率选网络）。展示条件仅为 Frozen 时延不准，且 math 相对 Frozen 或 CNN 相对 math 的绝对时延误差有所减少；共 **292 条**符合。没有额外要求准确率逐级上升。

在该条件组内，用三方法的绝对时延误差和调制准确率组成六维向量，取到逐维中位数的 IQR 标准化 L1 距离最小者；IQR 下限依次为 1/1/1 个采样点及 0.3125/0.3125/0.3125 个百分点，避免零尺度，平局按 SNR、seed 排序。该规则用于选择定性说明，**不是预注册实验参数，也不估计总体成功率**。完整 600 条候选值保存在 `candidate_records.csv`，条件组分位数、前十名、选择距离和文件哈希保存在 `selection.json`。

条件组中位数为误差 [4,1,0]、准确率 [34.375,76.250,86.875]%。选中记录的标准化距离为 0.311992，既不最大化性能差，也不要求零判决错误。

具体记录：**seed 130117，SNR −2 dB，positive-real gain，归档索引 317**。真实时延 k₀=1419；索引为零基，窗口为 [k,k+320)。

| 方法 | 估计 delay | 有符号误差 | 调制准确率 | 错误采样点数 |
| --- | ---: | ---: | ---: | ---: |
| Frozen reference | 1423 | +4 | 30.625% | 222/320 |
| Confirmed math | 1420 | +1 | 76.250% | 76/320 |
| CNN corrected | 1419 | 0 | 88.125% | 38/320 |

输入 SHA-256：`dfb0009ea32eae04cfecb5d075d425c0c9d4178eeca27c3ba052a363620d00b9`，由所存 y、x、truth 字节验证。CNN checkpoint SHA-256：`46e099d4e76b4cc5ec140737eed9c948d8976261989d13e3ce39228c65020c90`。只读取既有预测，不载入 checkpoint 推理或训练。

## 图像与正文

- 新图：`manuscript/IEEE_TAES_regular_template_latex/figures/final_single_record_comparison.{pdf,eps,png}`。三行两列，完整 320 个相位判决和完整 3200 点接收幅度，无抽样、平滑或时间平移；窗口起点插图使 1–4 点偏移可辨。
- 仅按既有准确率定义消除每种方法的一个公共 QPSK 旋转；相位状态为 q=0,1,2,3，m=j^q。图中所有错误样本用叉号标记，三行使用同一 truth 和接收信号。
- 英文新增 `sections/07_experiments.tex` 的 **Single-Record Qualitative Comparison**，位于 Candidate Recall 小节之后、Oracle Control 之前，编译为 **Section VII-E，第 10 页**；主图为 **Figure 5，第 12 页**，标签 `fig:single_record_comparison`。原控制图顺延为 Figure 6，第 13 页。
- 中文稿新增 **第 VII 节 D 小节“单记录定性对照”**、同一图片及对应图注，后续小节标题顺延。其余已有内容未改写。
- **未增加第二张 failure/harm 图或 Appendix**：旧 harm 属于历史方法及低 SNR，不能直接承担新确认方法的高 SNR 对照；新增第二张会增加主文篇幅，且高 SNR 的非统一收益已有统计表和说明。没有为补图重跑或搜寻新极端案例。

## 复现与质量检查

生成脚本为 `reports/taes_final_review/qualitative.py`。在仓库根目录执行：

```sh
PYTHONPATH=.:src /home/gzh/miniconda3/envs/radardiffusion/bin/python -m reports.taes_final_review.qualitative
```

脚本仅读取现有 JSONL/NPZ，输出三种格式和本目录选样审计文件。硬判决、公共旋转、错误数和准确率均重新从**保存的连续解**计算，并与归档逐记录指标断言一致。全部源文件和新图哈希见 `selection.json`。EPS 经 Ghostscript 解析通过；PDF/EPS 为矢量输出，PNG 为 **2182×1744、约 300 dpi**。名义图宽 7.16 英寸，正文按双栏宽度的 98% 放置，已检查实际缩放后的曲线、坐标、图例和起点插图。

使用原 IEEE 类和参考文献样式及 Tectonic 0.17.0 编译，命令在论文模板目录执行：

```sh
XDG_CACHE_HOME=/tmp/ris-tex-cache /tmp/ris-tectonic/tectonic -C \
  -b http://127.0.0.1:18763/tex.tar -Z search-path=/tmp/ris-tex-check \
  --keep-logs --keep-intermediates --outdir /tmp/taes-qualitative-7f13c90 pc_drlu_draft.tex
```

沿用本机现有缓存和第三方 algorithm.sty 的注释编码兼容层（来源已见 `reports/taes_final_review/toolchain_comment_encoding.json`），未改官方模板。最终论文 **13 页，316,515 字节**；PDF SHA-256：`5ac964bfa55f3e8a55abb1435024a3acbdae25ea5a61d71063486ba6ee1b9edb`。

- 56 个编号公式、70 个标签、35 处 ref/eqref、6 条参考文献全部解析，无重复标签、未定义引用、缺字、Overfull/Underfull；Algorithm 1/2 仍在第 7/8 页。
- 90 项已有统计表数字与结果及中文稿按显示精度一致；未为定性图修改任何统计数字或实验结论。
- 新 Figure 5 及全部受影响的第 10–13 页已逐页渲染检查；文字和图形未越出页面，无单独两行的新增末页；所有字体嵌入，PDF 插图无栅格嵌入。
- 原有模板类身份提示（IEEEtaes 自报 IEEEphot）及投稿元数据占位符保留，不属于本轮处理范围。
- 现有 653 个已跟踪文件中仅英文实验小节、中文稿和论文 PDF 改动；其余 **650 个文件字节不变**。删去新增英文块后与基线完全一致；中文仅新增块和标题字母顺延。验证结果见 `verification.json`。

main 保持 `507ef8cc4d6d120b2a55dcd11d68b470d5237c4a`；独立 W 分支保持 `0612f65cf9d427eb2423a5380885fd014702b46e`。不合并 PR #1。临时编译日志和渲染图位于 `/tmp/taes-qualitative-7f13c90/`；历史检查报告不覆盖，本报告记录本轮结果。
