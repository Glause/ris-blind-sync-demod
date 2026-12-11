# 接收侧实测检查

窄带 CW 检查复现四态星座图，98.38% 是相对同帧量化参考的平均一致率。宽带程序在 2-bit LFM 上估计时延和四态相位，并比较未调制参考、原始宽带回波与去调制后回波的脉压。包络配准程序使用其余宽带组估计两次采集的时间偏移。配准值只用于作图，距离轴仍以未调制记录的采集起点为基准。

~~~bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
data_dir=/data/2T-1/实测
output_dir=$(mktemp -d)
python -m ris_blind_sync.measurements.checks "$data_dir" "$output_dir"
python -m ris_blind_sync.measurements.registration "$data_dir" > "$output_dir/registration.json"
registration_samples=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["offset_samples"])' "$output_dir/registration.json")
python -m ris_blind_sync.measurements.wideband "$data_dir" "$output_dir" \
    --prescreen phase-invariant --budgets 8 --plot-budget 8 \
    --registration-offset "$registration_samples"
~~~

宽带程序也可用 `--prescreen stci --budgets 64 128 176 192` 重跑原预筛与候选预算对照。`--check-state-gain` 用相邻半脉冲估计的状态增益复算残余峰。两种出图入口均可用 `--font-dir` 指定 Times New Roman 字体目录。
