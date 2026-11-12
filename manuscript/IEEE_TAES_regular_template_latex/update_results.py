"""Synchronize paper numbers with the frozen evaluation and training artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVALUATION = ROOT / "results/reproduction_20261112/evaluation.json"
TRAINING = ROOT / "checkpoints/cnn_record_split_seed0_training/summary.json"


def main():
    if (HERE / "sections/07_experiments.tex").exists():
        from update_extension_results import main as update_extension
        return update_extension()
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data, training = json.loads(EVALUATION.read_text()), json.loads(TRAINING.read_text())
    assert data["samples_per_snr"] == 200
    assert data["seed_start"] == 9999 and data["seed_end"] == 10198
    assert data["checkpoint_sha256"] == training["checkpoint_sha256"]
    assert training["train_records"] == 2040 and training["validation_records"] == 360
    assert len(data["records"]) == 1200
    assert len({(r["snr"], r["seed"]) for r in data["records"]}) == 1200
    def metric(snr, method, key):
        return data["per_snr"][str(snr)][method][key]
    def interval(row, digits=2):
        return f"{row['mean_difference']:+.{digits}f} [{row['ci95'][0]:+.{digits}f}, {row['ci95'][1]:+.{digits}f}]"
    def metrics(row):
        return f"{row['delay_mae']:.3f} & {row['hit_rate_percent']:.1f} & {row['modulation_accuracy_percent']:.2f} & {row['conditional_accuracy_percent']:.2f}"
    best = training["history"][training["best_epoch"] - 1]
    abstract = "Under the single-pulse synthetic model, the mathematical solver obtains "
    abstract += ", ".join(f"{metric(s, 'math', 'modulation_accuracy_percent'):.2f}\\%" for s in (-4, -2, 0))
    abstract += " modulation accuracy at -4, -2, and 0 dB, respectively; the CNN-assisted pipeline obtains "
    abstract += ", ".join(f"{metric(s, 'cnn', 'modulation_accuracy_percent'):.2f}\\%" for s in (-4, -2, 0)) + ", respectively.\n"

    table = r'''\begin{table*}[t]
\centering\small
\caption{Matched test results: 200 records per SNR. MAE is in samples; other metrics are percentages. Conditional accuracy uses each method's exact-delay subset.}
\label{tab:results}
\begin{tabular}{crrrrrrrr}\toprule
& \multicolumn{4}{c}{Mathematical solver} & \multicolumn{4}{c}{With CNN}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
SNR (dB) & MAE & Hit & Accuracy & Conditional & MAE & Hit & Accuracy & Conditional\\\midrule
'''
    for snr in data["snrs"]:
        summary = data["per_snr"][str(snr)]
        table += f"{snr} & {metrics(summary['math'])} & {metrics(summary['cnn'])}\\\\\n"
    table += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    table += r'''\begin{table*}[t]
\centering\footnotesize
\caption{Paired differences (CNN minus mathematical), with pointwise 95\% percentile Bootstrap intervals. Accuracy and hit differences are in percentage points; MAE differences are in samples.}
\label{tab:paired}
\begin{tabular}{crrrr}\toprule
SNR (dB) & Delay MAE & Hit rate & Modulation accuracy & Conditional accuracy\\\midrule
'''
    for snr in data["snrs"]:
        differences = data["per_snr"][str(snr)]["paired_difference"]
        table += str(snr) + " & " + " & ".join(interval(differences[key], 3 if key in ('delay_mae', 'conditional_accuracy_percent') else 2) for key in (
            "delay_mae", "hit_rate_percent", "modulation_accuracy_percent", "conditional_accuracy_percent")) + "\\\\\n"
    table += "\\midrule\nPooled & " + " & ".join(interval(data["pooled"]["paired_difference"][key], 3 if key in ('delay_mae', 'conditional_accuracy_percent') else 2) for key in (
        "delay_mae", "hit_rate_percent", "modulation_accuracy_percent", "conditional_accuracy_percent")) + "\\\\\n"
    table += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    pooled = data["pooled"]
    result_text = (
        f"Across all 1200 records, mean modulation accuracy is {pooled['math']['modulation_accuracy_percent']:.2f}\\% "
        f"for the mathematical solver and {pooled['cnn']['modulation_accuracy_percent']:.2f}\\% with CNN correction. "
        f"The paired mean difference is {interval(pooled['paired_difference']['modulation_accuracy_percent'])} "
        "percentage points. Its interval resamples the 200 independent seed clusters, retaining all six SNRs within each cluster. "
        "The same records and seed clusters are used for both methods.\n\n"
        f"At -4 dB, conditional modulation accuracy is {metric(-4, 'math', 'conditional_accuracy_percent'):.2f}\\% "
        f"over {data['per_snr']['-4']['math']['n_exact_delay']} exact-delay records for the mathematical solver, "
        f"and {metric(-4, 'cnn', 'conditional_accuracy_percent'):.2f}\\% "
        f"over {data['per_snr']['-4']['cnn']['n_exact_delay']} exact-delay records for the CNN-assisted method. "
        "These conditional means describe different selected subsets and should not be interpreted as a direct causal effect on demodulation. "
        f"The pooled conditional difference is {interval(pooled['paired_difference']['conditional_accuracy_percent'])} percentage points. "
        f"On the {pooled['common_exact_delay']['n']} records where both methods have exact delay, "
        f"both achieve {pooled['common_exact_delay']['math_accuracy_percent']:.2f}\\% accuracy. "
        "The correction therefore changes synchronization and the composition of the conditional subset, while leaving aligned-window demodulation unchanged when the delay is unchanged.\n")
    training_text = (
        f"The CNN uses 2400 original records, with 600 at each training SNR of -4, -2, 0, and 2 dB. "
        f"An 85/15 record-level split gives 2040 training and 360 validation records, expanded to 4080 and 720 views. "
        f"Training uses Adam with learning rate $10^{{-3}}$, batch size 64, random seed 0, and 15 epochs. "
        f"The first epoch attaining the highest validation view accuracy is selected (epoch {training['best_epoch']}). "
        f"Its validation view accuracy is {100*best['validation_accuracy']:.2f}\\%, "
        f"with offset MAE {best['validation_offset_mae']:.3f} samples. "
        f"Validation accuracy on final-estimate-centred views is {100*best['validation_math_center_accuracy']:.2f}\\%; "
        f"this measures the clipped 17-class offset target rather than end-to-end test delay accuracy. "
        f"There are {training['clipped_training_views']} views with residuals outside the correction range; "
        "they remain in the dataset with clipped labels. Checkpoint selection uses only validation records.\n")
    sections = {HERE / "sections/generated_abstract_results.tex": abstract,
                HERE / "sections/generated_training.tex": training_text,
                HERE / "sections/generated_tables.tex": table,
                HERE / "sections/generated_result_text.tex": result_text}
    chinese_path = ROOT / "manuscript/中文论文.md"
    chinese = chinese_path.read_text()
    before, after = chinese.split("## 6. 实验结果", 1)
    _, after = after.split("## 7. 讨论", 1)
    body = '''## 6. 实验结果

### 6.1 设置与复现协议

实验采用单脉冲合成模型，脉宽 8 μs、带宽 10 MHz、采样率 40 MHz，M=320、N=3200；距离在 [5,6) km 均匀采样，噪声为单位方差圆对称复高斯噪声，增益为 $10^{\\mathrm{SNR}/20}$，脉内多普勒为零。名义 1 MHz 调制配置将脉冲划分为 16 段，每段 20 个采样点，各段独立选择四相状态。

测试固定使用 -4、-2、0、2、4、6 dB，每个 SNR 200 条记录，种子为 9999–10198。数学与 CNN 方法处理完全相同的接收记录。训练使用独立种子 20000–22399。没有按测试结果选择种子、样本或模型。

'''
    body += (f"CNN 在 -4、-2、0、2 dB 各使用 600 条原始记录，按记录划分为 2040 条训练、360 条验证，再扩展为 4080、720 个视图。固定训练种子 0，训练 15 个 epoch，Adam 学习率 0.001、批大小 64。按验证视图准确率首次取最大值选择第 {training['best_epoch']} 个 epoch；验证准确率 {100*best['validation_accuracy']:.2f}%，偏移 MAE {best['validation_offset_mae']:.3f} 个采样点，最终数学中心视图验证准确率 {100*best['validation_math_center_accuracy']:.2f}%。这评价裁剪后的 17 类偏移标签，并非端到端时延命中率。残差超出修正范围的 {training['clipped_training_views']} 个视图保留并裁剪标签。\n\n")
    body += '''### 6.2 匹配测试结果

Delay MAE 单位为采样点，其余指标单位为 %；条件准确率在各方法自身时延完全正确的记录上计算。

| SNR | 数学 MAE | 数学 Hit | 数学调制准确率 | 数学条件准确率 | CNN MAE | CNN Hit | CNN 调制准确率 | CNN 条件准确率 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
    for snr in data["snrs"]:
        summary = data["per_snr"][str(snr)]
        body += f"| {snr} | " + " | ".join(metrics(summary[m]).replace(" & ", " | ") for m in ("math", "cnn")) + " |\n"
    body += '''
### 6.3 配对不确定性

固定 Bootstrap 种子 1729，重复 10000 次。各 SNR 内按匹配记录配对重采样；汇总时按 200 个种子簇重采样，保留同一种子跨六个 SNR 的相关性。下表为 CNN 减去数学方法的均值差及逐项 95% 百分位区间，非同时覆盖区间。条件均值在每次重采样内分别重新计算各方法的命中分母。

| SNR | MAE 差 | Hit 差 (百分点) | 调制准确率差 (百分点) | 条件准确率差 (百分点) |
|---:|---|---|---|---|
'''
    for name in [*map(str, data["snrs"]), "Pooled"]:
        summary = pooled if name == "Pooled" else data["per_snr"][name]
        body += f"| {name} | " + " | ".join(interval(summary["paired_difference"][key], 3 if key in ('delay_mae', 'conditional_accuracy_percent') else 2) for key in (
            "delay_mae", "hit_rate_percent", "modulation_accuracy_percent", "conditional_accuracy_percent")) + " |\n"
    body += (f"\n1200 条测试记录的平均调制准确率为 {pooled['math']['modulation_accuracy_percent']:.2f}%（数学）和 {pooled['cnn']['modulation_accuracy_percent']:.2f}%（CNN）。-4 dB 下条件准确率分别来自 {data['per_snr']['-4']['math']['n_exact_delay']}、{data['per_snr']['-4']['cnn']['n_exact_delay']} 条命中记录。两个条件子集不同，条件准确率之差不等价于对解调器的因果改善。汇总条件准确率差为 {interval(pooled['paired_difference']['conditional_accuracy_percent'])} 个百分点；两种方法同时命中的 {pooled['common_exact_delay']['n']} 条记录上准确率均为 {pooled['common_exact_delay']['math_accuracy_percent']:.2f}%。\n\n本次仅报告上述两种方法的完整重跑结果。历史 40 条基线表及参数消融尚未在当前代码上复现，因此不作为本稿的实验结论。结果仅支持当前单脉冲合成模型。\n\n")
    sections[chinese_path] = before + body + "## 7. 讨论" + after
    chinese_abstract = (
        "在当前单脉冲合成信号模型下，数学求解器在 -4、-2、0 dB 的调制准确率分别为 "
        + "、".join(f"{metric(s, 'math', 'modulation_accuracy_percent'):.2f}%" for s in (-4, -2, 0))
        + "，加入 CNN 后分别达到 "
        + "、".join(f"{metric(s, 'cnn', 'modulation_accuracy_percent'):.2f}%" for s in (-4, -2, 0))
        + "。实验表明")
    sections[chinese_path] = re.sub(
        r"在当前单脉冲合成信号模型下，数学求解器在.*?实验表明",
        chinese_abstract, sections[chinese_path], count=1)
    manifest = {"evaluation_sha256": hashlib.sha256(EVALUATION.read_bytes()).hexdigest(),
                "training_summary_sha256": hashlib.sha256(TRAINING.read_bytes()).hexdigest(),
                "checkpoint_sha256": data["checkpoint_sha256"],
                "generated_files": {str(path.relative_to(ROOT)): hashlib.sha256(text.encode()).hexdigest() for path, text in sections.items()}}
    sections[HERE / "results_manifest.json"] = json.dumps(manifest, indent=2) + "\n"
    for path, text in sections.items():
        if args.check:
            if path.read_text() != text:
                raise SystemExit(f"Stale manuscript results: {path}")
        else:
            path.write_text(text)
    print("Manuscript numbers verified." if args.check else "Manuscript numbers updated.")


if __name__ == "__main__":
    main()
