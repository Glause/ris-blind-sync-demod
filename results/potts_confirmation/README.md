# Potts/Viterbi 复验与论文版本

英文稿以 12 月 3 日的 ead126d 为结构和版式参照。当前接收机取自 a862200 的 Potts/Viterbi 实现。Fig. 5 在 LaTeX 中逐个排入六个接收机的相位状态和脉压曲线。

## 复验结论

- 主实验覆盖 200 个种子、7 个 SNR 和 2 种增益，共 2,800 条输入。16,800 条已有方法记录的准确率、命中和绝对时延误差与存档逐条一致。另复算了 9,500 条补充实验结果和 6,000 条保持时长／采样率扫描结果。
- 1,826 条主实验输入由仓库的原始 DP 内核复算，974 条由等价的编译型前驱递推核补齐。补齐核先与原核核对状态路径和目标值，并与 301 条重复复算的输入交叉核对。该核只用于验证，论文单独用原实现计时。
- 主表对每个种子先汇总其 14 种条件，再对种子簇重采样。存档中的准确率字段已是百分数。原表把跨 SNR 字典按 seed 覆盖，又给百分数乘了 100，这两处已修正。
- Fig. 5 的输入是确认队列第一条随机相位记录，seed 3000000，SNR −4 dB，真实起点 1428。各算法沿用各自估计位置和序列。所有脉压曲线采用同一个真值模板在真实时延处的参考值，横轴为线性相关的有效起点。
- 计时在同一逻辑 CPU 上以单线程串行完成，采用四个种子、三个 SNR 和两个增益条件，共 24 条配对记录。每条记录轮换执行顺序。准确率结论对应合成单脉冲观测。

[数值和代表记录摘要](taes_replay_summary.json)

## 接收机可用的信息

主方法使用接收记录、采样参考波形和四状态字母表。调制段长和切换位置仅用于生成数据或描述测试条件。STCI 的短积分长度由参考脉冲样本数决定，Viterbi 可在任意相邻采样点间切换。初始相位网格在所有条件下统一用权重 4，此后从当前拟合序列的跳变数更新权重。固定权重 4.3 等试跑属于另外的对照。仓库记录尚不足以核实网格初值 4 当初的选取依据。

## 重跑与出图

从项目根目录运行。实验逐条输出放在临时目录，既有存档用作核对依据。

~~~bash
replay_dir=$(mktemp -d)
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for block in main extra segments slicers timing; do
    python research/potts_confirmation/replay_taes.py "$block" "$replay_dir"
done
python research/potts_confirmation/render_taes.py "$replay_dir" --font-dir "/path/to/Times New Roman"
~~~

系统已安装 Times New Roman 时可省略 --font-dir。出图脚本校验逐条结果后写入论文表格、独立子图及数值摘要。

## 调制段长与统一初值对照

额外队列用 200 个随机相位种子（3300100–3300299）和 −6、−4、−2 dB。固定与不规则更新复用同一噪声、增益、起点和状态抽样序列。后者只改变状态更新的时间位置，保留平均更新间隔与脉冲长度。已知起点对照复用同一输入，用相同的第四幂相位补偿和最近状态判决初始化两种 DP。差值区间通过 5000 次配对种子重采样计算。

运行以下命令可重建 [对照数值](persistence_controls.json) 和论文表格。

~~~bash
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python research/potts_confirmation/persistence_controls.py
~~~

## 接收侧实测检查

[实测处理与复现命令](../../docs/MEASURED_DATA.md)。

## 低 SNR 定时失效分解

使用主队列随机相位下的 −6、−4、−2 dB，每个 SNR 200 条。逐记录核对原始命中、准确率和绝对时延误差，再统计初筛是否包含真实起点，并在失配记录上比较原始输出与真实起点窗内的解调准确率。

~~~bash
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1     python research/potts_confirmation/timing_diagnostics.py
~~~

[逐条件结果](timing_diagnostics.json)
