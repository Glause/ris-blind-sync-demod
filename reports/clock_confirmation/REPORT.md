# 固定时钟模型独立验证

[运行前锁定的任务、主指标和源码摘要](protocol.json) · [逐记录结果](records.jsonl) · [配对统计](summary.json)

主算法为 Symbol-Clock Marginal Likelihood（SCML，码元时钟边缘似然）。锁定数据中的字段名为 `Clock`。主比较为 SCML 相对 Potts 的精确起点命中率差。两者、Markov 共用 STCI 前 64 个候选及相同的四态路径。EXPP-I 采用原定版的门控和局部搜索。STCI 与 MF 分别用短时相干积分峰和裸 LFM 匹配峰选窗，随后四次幂消除公共相位并切片。英文稿第 V-B 节给出各接收器的计算步骤。模型参数在运行前锁定，包括 8–48 点的周期集合、8 点相位积分及 1e−6 的窗内目标误差容限。

| 测试 | 记录 | 设计 |
|---|---:|---|
| 主实验 | 1400 | 新种子 8410000–8410199，每个种子复用七档 SNR，均匀随机增益相位 |
| 异步边界 | 576 | 8420000–8420063，每个种子复用三个周期与三档低 SNR |
| 不规则间隔 | 192 | 主实验前 64 个种子，配对改变状态抽样的更新时间 |
| 采样率扩展 | 288 | 主实验前 32 个种子，新增 2B、6B 和 8B 三档，4B 直接复用主实验 |

合计 2456 条，主实验和异步实验共 264 个独立种子。按任务表逐行核对，无缺项或重复。既有示例 3000000 仅供图 1 和图 5 使用。8 个开发种子的全域剖面诊断单列，未并入正式统计。主表和 SNR 曲线使用按种子重采样的逐项百分位区间，主要差值采用同一套配对种子抽样，10000 次，随机种子 20261214。次要对照的区间未作多重比较校正。

| 主实验接收器 | 命中数 | 命中率 | 时延 MAE（点） |
|---|---:|---:|---:|
| SCML | 1347 | 96.21% | 0.096 |
| Potts | 1210 | 86.43% | 0.882 |
| Markov | 1249 | 89.21% | 0.658 |
| EXPP-I | 1026 | 73.29% | 1.190 |
| STCI | 418 | 29.86% | 1.799 |
| MF | 38 | 2.71% | 13.465 |

SCML 纠正 143 条 Potts 错选，同时损失 6 条命中，配对差为 +9.79 个百分点（95% 区间 8.36–11.21）。在 −6 dB，SCML 与 Potts 分别命中 157/200 和 58/200。全部主记录的真窗都在候选内。53 次 SCML 错选中，52 次仍然估对周期。

异步时钟下 SCML 命中 523/576，Potts 为 375/576，首段对齐模型为 148/576。不规则更新下 SCML 从配对固定组的 175/192 降至 147/192。Renewal 为 156/192，SCML 减 Renewal 的点态区间为 −10.94 至 +1.56 个百分点。结论适用于已包含单个回波的模拟记录，尚缺多回波与独立宽带时基验证。

## 复算

仓库根目录下使用支持项目依赖的 Python 环境。脚本会校验已有协议，已保存任务可续跑。若要从零复算，请在独立副本中保留 protocol.json 并使用空的记录输出路径。最后一步更新稿件的图和表。

~~~sh
export PYTHONPATH=.:src:sandbox/dev:reports/fusion_pilot:reports/pulse_peak_scan:reports/three_way_pilot:reports/delay_profile_pilot:research/potts_confirmation:reports/taes_manuscript_consolidation:reports/clock_confirmation
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -O3 -std=c++17 -Wall -Wextra reports/delay_profile_pilot/profile.cpp -o /tmp/ris_clock_formal
python reports/clock_confirmation/campaign_clock.py /tmp/ris_clock_formal 18
python reports/clock_confirmation/analyze_clock.py
python reports/clock_confirmation/render_clock.py
~~~

额外串行复算记录索引 0、6、699、1399、1400、1975、1976、2167、2168、2455（从零计），逐项与并行记录一致。摘要中保存协议和原始 JSONL 的 SHA-256。
