# 冻结结果与新数字核验

输入为 campaign `4f604720fec2` 的 2400 个数学接收机记录 JSON 和同键的 2400 个独立基线记录 JSON。键为传播增益条件、原始种子、SNR。聚合脚本逐文件检查键与锁定 ID，记录输入 SHA-256，并使用现有冻结分析函数处理指标、缺失返回和运行内权重。文件哈希可从 campaign 根目录用 `sha256sum -c` 核对。

| 比较范围 | 独立种子簇 | 观测数 | Proposed 调制准确率与 95% CI | Proposed 命中率与 95% CI | Proposed MAE 与 95% CI |
|---|---:|---:|---:|---:|---:|
| 完整队列 | 200 | 2400 | 87.85% [87.01, 88.65] | 83.21% [81.75, 84.63] | 0.680 [0.591, 0.775] |
| 匹配扫描 | 78 | 936 | 88.97% [87.87, 90.01] | 85.15% [82.91, 87.29] | 0.606 [0.484, 0.736] |

全队列和完整扫描匹配队列各簇均包含两个等权增益条件和六个 SNR。SNR 单点只使用同 SNR 的两个条件。使用 multinomial 簇权重进行 10000 次重采样，种子为 1729，从 bootstrap 分布取 2.5% 及 97.5% 分位数。先汇总每条观测内部的 GA 种子或 AM-DP 重复，再计算无条件指标。MAE 按原规则只在可行返回上计算。附录的 own-hit 和 common-hit 采用原条件筛选和运行计数。相位平均为新增描述性汇总，分相位八项对比继续使用已冻结的 Holm 校正。

脚本重算并核对了 **8990 组分相位数值字段**（点估计及区间数组），与冻结汇总的最大绝对差为 **0**。此外，逐组核对 own-hit、common-hit 与运行数分母，检查 51 个冻结代码文件和 6 个 checkpoint 的哈希均匹配。配对后第三轮的生成、筛选、评分失败数分别为 34、144、225，总和 403，与 2400 次观测中的 1997 次命中相符。

验证定性图直接读取两份锁定 NPZ。核得真值时延 1432，Proposed / GA / AM-DP / CNN 的估计时延为 1432 / 1433 / 1431 / 1432，调制准确率为 94.375% / 51.875% / 49.375% / 94.375%。每条序列只按冻结定义进行一次全局 QPSK 对齐。CNN 仍为 positive-only 初始化 0。checkpoint 路径及完整哈希见身份记录。

从仓库根目录运行（现有 campaign Python 环境，需 NumPy 和 Matplotlib 3.8+）：

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1
python -B reports/taes_manuscript_consolidation/aggregate.py
python -B reports/taes_manuscript_consolidation/presentation.py
```

这些命令仅读取冻结输入并生成派生报告、图及 LaTeX 表。若本地缺少独立基线 JSON，按冻结 campaign 的 `REPRODUCE.md` 从已有归档恢复。

数据与生成逻辑见 [paired_summary.json](paired_summary.json)、[frozen_inputs.sha256](frozen_inputs.sha256)、[qualitative_identity.json](qualitative_identity.json) 和 [aggregate.py](aggregate.py)。
