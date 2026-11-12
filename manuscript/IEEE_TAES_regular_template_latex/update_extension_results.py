"""Populate both manuscripts from the measured baseline/ablation/timing JSONs."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/'results/taes_extension_20261112'


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--check',action='store_true'); args=parser.parse_args()
    datasets={name:json.loads((DATA/f'{name}.json').read_text()) for name in ('baselines','ablation','cnn_centres','timing','cases')}
    baseline,ablation,centres,timing,cases=[datasets[k] for k in ('baselines','ablation','cnn_centres','timing','cases')]
    metric_keys=['delay_mae','hit_rate_percent','modulation_accuracy_percent','conditional_accuracy_percent']
    def vals(s):
        return [f"{s[key]:.{precision}f}" if s[key] is not None else '--' for key,precision in zip(metric_keys,[3,1,2,2])]
    def table(headers,rows,caption,label,spec):
        return ('\\begin{table}[t]\n\\centering\\footnotesize\n\\caption{'+caption+'}\n\\label{'+label+'}\n'
          +'\\begin{tabular}{'+spec+'}\\toprule\n'+' & '.join(headers)+r'\\\midrule'+'\n'
          +'\n'.join(' & '.join(row)+r'\\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    labels={'unmodulated_mf':'Unmodulated MF','stci_only':'STCI-only','stci_ls':'STCI + LS','v3':'V3','v3_cnn':'V3 + CNN','oracle':'Oracle window'}
    rows=[[labels[k],*vals(baseline['pooled'][k]['cnn'])] for k in labels]
    tables=table(['Method','MAE','Hit','Acc.','Cond.'],rows,
      r'Equal-SNR pooled baseline results over 1200 matched records. MAE is in samples; all accuracy and hit metrics are percentages. MF and STCI-only include the common direct phase slicer. Oracle is diagnostic.',
      'tab:baseline','lrrrr')
    ablation_labels={'v3':'V3 reference','no_delay_extreme':r'No delay $\gamma$','no_modulation_penalty':r'No modulation $\lambda$','fixed_modulation_penalty':r'Fixed $\lambda$ (initial)','top_k_1':r'$K=1$','top_k_4':r'$K=4$','top_k_17':r'$K=17$','radius_2':r'$H=2$','radius_4':r'$H=4$','radius_16':r'$H=16$'}
    ablation_rows=[[ablation_labels[k],*vals(ablation['pooled'][k]['cnn'])] for k in ablation_labels]
    tables+=table(['Variant','MAE','Hit','Acc.','Cond.'],ablation_rows,
      r'Prespecified mathematical ablations, pooled over the same 1200 records. The reference remains $K=8,H=8$; other rows change one factor only.',
      'tab:ablation','lrrrr')
    centre_rows=[['None','--',*vals(centres['pooled']['v3']['cnn'])]]
    for mode,label in [('raw','Raw'),('mathematical','Math'),('mixture','Mixture')]:
        for inference,title in [('mathematical','Math'),('raw','Raw')]:
            centre_rows.append([label,title,*vals(centres['pooled'][f'{mode}_to_{inference}']['cnn'])])
    tables+=table(['Training','Centre','MAE','Hit','Acc.','Cond.'],centre_rows,
      r'CNN centre-factor comparison: fixed training budget, common record split and validation criterion. Primary comparisons use the mathematical inference centre; raw-centre inference is a separate factor.',
      'tab:centres','llrrrr')
    stage_labels={'window_matrix':'Window representation','stci':'STCI','expp':'Delay EXPP (3 calls)','candidate_screening':'Candidate screening','ls_expp_i':'Candidate LS-EXPP-I','cnn_feature':'CNN feature','cnn_inference':'CNN forward/readout','corrected_demodulation':'Corrected-window LS','other_overhead':'Other overhead','mathematical_e2e':'V3 end to end','cnn_e2e':'V3 + CNN end to end'}
    timing_rows=[[label,*[f"{timing['pooled'][key][stat]:.3f}" for stat in ('mean_ms','p50_ms','p95_ms')]] for key,label in stage_labels.items()]
    tables+=table(['Stage','Mean','P50','P95'],timing_rows,
      r'Serial single-thread CPU latency in milliseconds over all 1200 records. Components are accumulated across the three outer searches; end-to-end rows are totals, not extra components.',
      'tab:runtime','lrrr')
    original=r'''\begin{table*}[t]
\centering\small
\caption{Matched test results: 200 records per SNR. MAE is in samples; other metrics are percentages. Conditional accuracy uses each method's exact-delay subset.}
\label{tab:results}
\begin{tabular}{crrrrrrrr}\toprule
& \multicolumn{4}{c}{Mathematical solver} & \multicolumn{4}{c}{With CNN}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
SNR (dB) & MAE & Hit & Accuracy & Conditional & MAE & Hit & Accuracy & Conditional\\\midrule
'''
    for snr in baseline['snrs']:
        original+=str(snr)+' & '+' & '.join(vals(baseline['per_snr'][str(snr)][method]['cnn'])[j]
            for method in ('v3','v3_cnn') for j in range(4))+r'\\'+'\n'
    original+='\\bottomrule\n\\end{tabular}\n\\end{table*}\n'
    pooled=baseline['pooled']['v3_cnn']; delta=pooled['paired_difference']['modulation_accuracy_percent']
    no_pen=ablation['pooled']['no_modulation_penalty']['cnn']['modulation_accuracy_percent']
    fixed=ablation['pooled']['fixed_modulation_penalty']['cnn']['modulation_accuracy_percent']
    raw_inference=centres['pooled']['mixture_to_raw']['cnn']
    gpu=timing['gpu_supplement']
    template=r'''\section{Experimental Results}\label{sec:experiments}
\subsection{Matched Data and Prespecified Comparisons}
We use the single-pulse model~\eqref{eq:full_observation}, with $T_p=8~\mu$s, $B=10$ MHz, $f_s=40$ MHz, $M=320$, and $N=3200$. Range is uniform on $[5,6)$ km, mapped to integer delay. The nominal 1-MHz setting yields 16 independent four-state blocks of 20 samples. Noise has unit complex variance, gain is $10^{\mathrm{SNR}/20}$ with zero simulated gain phase, and intra-pulse Doppler is zero. Thus, the experiments do not test arbitrary channel phases or propagation impairments.

Each SNR in $\{-4,-2,0,2,4,6\}$ dB has 200 records, with seeds 9999--10198. Every method consumes the same saved arrays. The seeds are reused across SNRs and are disjoint from training seeds 20000--22399. The additional comparisons were specified before executing the extension, on this previously observed test set. They are explanatory diagnostics, not a new untouched confirmatory test. No record is excluded, and no diagnostic result changes the reference configuration.

The reference uses $\alpha=6$, three search iterations, 60 EXPP updates, gate half-width $M/2$, $K=8$, $H=8$, and two modulation passes of 60 updates. Unmodulated matched filtering maximizes $|\bm y_k^H\bm x|^2$. STCI-only uses~\eqref{eq:stci_statistic}. To define their modulation metrics, both use fourth-power phase compensation and direct nearest-axis slicing without iterative refinement. STCI+LS applies the same LS-EXPP-I demodulator at the STCI window. V3 performs candidate search; V3+CNN adds the frozen residual corrector. The oracle supplies the true delay to the same finite modulation solver and is a diagnostic reference, not a realizable receiver or a strict mathematical accuracy bound.

\subsection{Metrics and Paired Uncertainty}
For record $i$, let $e_k^{(i)}=|\widehat k^{(i)}-k_0^{(i)}|$. We report
\begin{equation}
\operatorname{MAE}_k=\frac1T\sum_{i=1}^T e_k^{(i)},\qquad
\operatorname{Hit}_k=\frac{100}{T}\sum_i\mathbb I\{e_k^{(i)}=0\}.
\end{equation}
Modulation accuracy resolves the four-state global ambiguity:
\begin{equation}
\operatorname{Acc}_m=\frac{100}{T}\sum_i\max_{q\in\mathcal Q}
\frac1M\sum_{t=0}^{M-1}\mathbb I\{q\widehat m^{(i)}[t]=m^{(i)}[t]\}.
\label{eq:modulation_accuracy}
\end{equation}
This measures sample-level phase states, not decoded message bits. Conditional accuracy averages over each method's own exact-delay subset and is undefined for an empty subset. Its denominator is not shared across methods.

We use 10000 percentile Bootstrap replicates, seed 1729. Within an SNR, records are resampled jointly across methods; pooled intervals resample 200 seed clusters retaining all six SNRs. Conditional denominators are recomputed in each replicate. Intervals are pointwise; no simultaneous significance claim across the many diagnostics is made.

\subsection{Baseline and Frozen CNN Results}
\input{sections/generated_tables}
\input{sections/generated_extension_tables}
Table~\ref{tab:baseline} gives equal-SNR pooled metrics; Fig.~\ref{fig:baselines} gives all six SNRs. Unmodulated matched filtering has poor delay discrimination under phase modulation. STCI+LS improves phase recovery over direct slicing while leaving the STCI delay unchanged. Candidate refinement further improves hit rate, but its $-4$-dB MAE exceeds STCI's, so it does not dominate every metric at every SNR. The oracle separates synchronization losses from aligned-window demodulation limitations.

\begin{figure*}[t]
\centering\includegraphics[width=0.98\textwidth]{baseline_comparison}
\caption{All six matched baselines on 200 records per SNR. MF and STCI-only use direct phase slicing; the oracle is given the true window. Conditional curves use each method's own hits.}
\label{fig:baselines}
\end{figure*}

The frozen CNN has 2400 original training records: 600 at each of $-4,-2,0,2$ dB. A record-level split gives 2040 training and 360 validation records, or 4080 and 720 mixed-centre views. Adam uses learning rate $10^{-3}$, batch size 64, seed 0, and 15 epochs. The first maximum of validation view accuracy selects epoch 14, with 90.14\% accuracy and offset MAE 0.307 samples. Its tensors are exactly reproduced by the mixture-control run below.

The pooled modulation accuracy rises from 82.15\% to 89.84\%, a paired difference of @GAIN@ percentage points with 95\% interval @GAINCI@. Delay MAE decreases from 1.205 to 0.464 samples and hit rate rises from 73.08\% to 89.25\%. Conditional accuracy decreases from 97.37\% over 877 hits to 95.26\% over 1071 hits. These are different subsets; the 874 common exact-delay records have identical 97.38\% phase accuracy. The correction changes alignment rather than the aligned-window demodulator.

\subsection{Mathematical Ablations}
Table~\ref{tab:ablation} and Figs.~\ref{fig:penalty_centre}--\ref{fig:sensitivity} report the frozen comparisons. Removing the delay penalty sets $\gamma=0$ in both the gradient and step bound. Removing the modulation penalty sets $\lambda=0$ throughout. The fixed-penalty control computes $\lambda=2.5C_{g^{(0)}}-1$ once per candidate and holds it over both passes, whereas homotopy varies it over the prescribed path. All controls keep the same iteration budgets.

Removing the delay penalty leaves every final delay and quantized sequence unchanged on these 1200 records. Thus, the geometric extreme-point property does not establish an empirical need for positive $\gamma$ under this initialization and budget. More consequentially, removing the modulation penalty raises pooled accuracy to @NOPEN@\%, while the fixed penalty obtains @FIXED@\%. The strong-penalty vertex property concerns global minimizers for fixed gain; it does not guarantee that finite homotopy iterations produce a better estimator. These results limit, rather than support, a claim that extreme-point promotion is uniformly beneficial. The reference schedule remains unchanged.

The candidate counts are $K\in\{1,4,8,17\}$ at $H=8$; radii are $H\in\{2,4,8,16\}$ at $K=8$. At $H=2$, only five local windows exist, so the retained count is capped at five. Larger candidate sets do not uniformly improve accuracy: extra windows can also create competing fits. The $H=4$ result is reported without promoting it to a test-selected default.

\begin{figure*}[t]
\centering\includegraphics[width=0.98\textwidth]{penalty_and_centre_ablation}
\caption{Left: penalty ablations. The V3 and no-delay-penalty curves coincide. Right: centre-supervision controls with mathematical-estimate inference for all three models. All settings were fixed before the extension runs.}
\label{fig:penalty_centre}
\end{figure*}
\begin{figure*}[t]
\centering\includegraphics[width=0.98\textwidth]{candidate_sensitivity}
\caption{Candidate-count and search-radius diagnostics at representative SNRs. Complete four-metric results for every tested SNR are retained. No sweep outcome replaces the reference $K=8,H=8$.}
\label{fig:sensitivity}
\end{figure*}

\subsection{CNN Centre Controls}
Table~\ref{tab:centres} separates training supervision from inference centre. The raw centre is the 30-step EXPP estimate used in training; the mathematical centre is the final V3 estimate. Raw-only and math-only supervision each repeat the selected view twice per training record to match the mixture's 4080-view budget and optimizer-step count. All three models share the original record split, initialization seed, 15 epochs, and the same 720 mixed validation views for checkpoint selection. Their selected epochs are @EPOCHS@, with validation accuracies @VALS@, respectively.

With mathematical-centre inference, mixture supervision has the largest mean accuracy of these three fixed-budget runs. Changing the inference centre is a separate factor: the mixture model at the raw centre reaches @RAWACC@\% pooled accuracy and @RAWHIT@\% hit rate. This observation demonstrates centre sensitivity, but does not authorize switching the reference receiver after inspecting the test results. Only one training initialization is evaluated, so these comparisons do not quantify training-seed variability.

\subsection{Single-Record Diagnostics}
Fig.~\ref{fig:cases} traces the complete chain for fixed seeds 10001 and 9999 at $-4$ dB. These are outcome-conditioned illustrations fixed from the earlier evaluation, not random representative examples or tuning records. For seed 10001 the mathematical estimate is one sample late and the CNN restores the exact delay. For seed 9999 the mathematical error is $-1$ sample and the CNN increases its magnitude to $-3$. A separate retained diagnostic at seed 10106, $-2$ dB, moves an exact mathematical estimate one sample early. The CNN is therefore neither a guaranteed correction nor a substitute for monitoring synchronization errors.

\begin{figure*}[t]
\centering\includegraphics[width=0.98\textwidth]{single_record_success_failure}
\caption{Success and failure traces. (a) Received real component, with true support shaded. (b) Normalized STCI and its coarse peak (dashed). (c) Final EXPP distribution. (d) Fast and refined top-$K$ scores with a common normalization. Dotted vertical lines show true delay. (e,f) Real dechirped mathematical and CNN windows. (g) True and globally aligned recovered states, indexed $0,1,2,3$.}
\label{fig:cases}
\end{figure*}

\subsection{Runtime and Scope}
Table~\ref{tab:runtime} reports warm serial CPU timings over all 1200 records, pinned to one logical CPU on an Intel Xeon Gold 5317 at 3.00 GHz, with one NumPy BLAS and PyTorch thread. Twelve warmup records are excluded. Model loading, disk access, synthetic generation, Bootstrap analysis and plotting are outside inference. EXPP, screening and candidate LS timings sum all three outer searches. The unlisted control work is retained as other overhead; end-to-end timings are measured independently around the complete calls.

Candidate LS refinement contributes @LSSHARE@\% of the mathematical mean latency. V3 averages @MATHTIME@ ms and V3+CNN averages @CNNTIME@ ms, adding @OVERHEAD@ ms. Supplementary batch-one GPU timing uses an NVIDIA A30, 30 warmups and explicit CUDA synchronization over 1200 forwards. It includes host-to-device transfer and readout, with mean @GPUMEAN@ ms, P50 @GPUP50@ ms and P95 @GPUP95@ ms; CPU feature construction is excluded. This is a GPU CNN measurement, not GPU acceleration of the NumPy solver, and it does not imply an end-to-end speedup. Host load and launch overhead remain part of the observed latency.

All results concern one isolated synthetic pulse, a real positive simulated gain, zero intra-pulse Doppler and Gaussian noise. They do not verify multipath, clutter, oscillator errors, nonideal RIS states or measured data. The matched ablations expose limitations of the current penalty schedule and centre choice; additional untouched data and training initializations are needed before retuning or making broader robustness claims.
'''
    substitutions={
      'GAIN':f"{delta['mean_difference']:.2f}",'GAINCI':f"[{delta['ci95'][0]:.2f}, {delta['ci95'][1]:.2f}]",
      'NOPEN':f'{no_pen:.2f}','FIXED':f'{fixed:.2f}',
      'RAWACC':f"{raw_inference['modulation_accuracy_percent']:.2f}",'RAWHIT':f"{raw_inference['hit_rate_percent']:.2f}",
      'LSSHARE':f"{100*timing['pooled']['ls_expp_i']['mean_ms']/timing['pooled']['mathematical_e2e']['mean_ms']:.1f}",
      'MATHTIME':f"{timing['pooled']['mathematical_e2e']['mean_ms']:.3f}",'CNNTIME':f"{timing['pooled']['cnn_e2e']['mean_ms']:.3f}",
      'OVERHEAD':f"{timing['pooled']['cnn_e2e']['mean_ms']-timing['pooled']['mathematical_e2e']['mean_ms']:.3f}",
      'GPUMEAN':f"{gpu['mean_ms']:.3f}",'GPUP50':f"{gpu['p50_ms']:.3f}",'GPUP95':f"{gpu['p95_ms']:.3f}"}
    training=[json.loads((ROOT/f'checkpoints/centre_ablation_{mode}/summary.json').read_text()) for mode in ('raw','mathematical','mixture')]
    substitutions['EPOCHS']=', '.join(str(t['best_epoch']) for t in training)
    substitutions['VALS']=', '.join(f"{100*t['best_validation_accuracy']:.2f}\\%" for t in training)
    for name,value in substitutions.items(): template=template.replace(f'@{name}@',value)
    assert '@' not in template
    chinese_path=ROOT/'manuscript/中文论文.md'; chinese=chinese_path.read_text()
    prefix,tail=chinese.split('# VII. 实验结果',1); _,suffix=tail.split('# VIII. 结论',1)
    def md_table(headers,rs):
        return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(row)+' |' for row in rs)+'\n\n'
    cn=r'''# VII. 实验结果

## A. 固定数据与比较协议

仿真参数与英文稿一致：Tp=8 μs，B=10 MHz，fs=40 MHz，M=320，N=3200；距离在 [5,6) km 均匀分布；16 段独立四相状态、每段 20 点；单位方差圆对称复高斯噪声，增益为正实数 $10^{\mathrm{SNR}/20}$，零脉内多普勒。没有检验任意信道相位或传播失真。

每个 -4、-2、0、2、4、6 dB 使用相同的 200 个测试种子 9999–10198；所有方法处理完全相同的保存数组。扩展协议在新增运行前固定，但测试集此前已观察过，因此这些是解释性诊断，而不是全新的盲测确认集。没有排除样本，也不按扩展结果更换参考配置。

参考求解器固定 alpha=6、三次外循环、60 次 EXPP、门控半宽 M/2、K=8、H=8、两轮各 60 步调制更新。Unmodulated MF 最大化非调制匹配相关；STCI-only 使用 STCI 峰值。这两项均以四次方公共相位补偿后直接 QPSK 切片定义调制指标，不执行 LS 迭代。STCI+LS 使用相同 LS-EXPP-I；V3 使用候选搜索；V3+CNN 使用原冻结模型；Oracle 仅获知真实时延并运行相同有限步解调器，属于诊断参考，非可实现接收机或严格理论准确率上界。

## B. 指标与不确定性

四项指标为绝对时延误差均值、精确时延命中率、四种公共相位旋转取最大值后的采样级调制准确率，以及各方法自身精确命中子集上的条件准确率。条件子集为空时指标未定义。它不是消息比特误码率。

$$
\operatorname{MAE}_k=\frac1T\sum_i|\widehat k^{(i)}-k_0^{(i)}|,\qquad
\operatorname{Hit}_k=\frac{100}{T}\sum_i\mathbb I\{\widehat k^{(i)}=k_0^{(i)}\}.
$$

$$
\operatorname{Acc}_m=\frac{100}{T}\sum_i\max_{q\in\mathcal Q}\frac1M
\sum_{t=0}^{M-1}\mathbb I\{q\widehat m^{(i)}[t]=m^{(i)}[t]\}.
$$

Bootstrap 固定 10000 次、种子 1729；每个 SNR 内按记录配对重采样，汇总按 200 个种子簇保留跨六个 SNR 的相关性。每次重新计算条件分母。95% 区间逐项覆盖，不声称多重比较同时显著。

## C. 完整匹配基线

下表汇总六个 SNR 的 1200 条记录，MAE 为采样点，其余为百分数。各 SNR 的四指标与逐记录符号估计均已保留。

'''
    cn+=md_table(['方法','MAE','Hit','Acc.','Conditional'],rows)
    primary_rows=[]
    for snr in baseline['snrs']:
        for key in ('v3','v3_cnn'):
            primary_rows.append([str(snr),labels[key],*vals(baseline['per_snr'][str(snr)][key]['cnn'])])
    cn+=md_table(['SNR','方法','MAE','Hit','Acc.','Conditional'],primary_rows)
    cn+=(f"STCI+LS 相对直接切片改善调制恢复，但不改变时延。V3 在 -4 dB 的 MAE 仍高于 STCI，不能声称逐项支配。汇总 V3+CNN 调制准确率相对 V3 的配对差为 {substitutions['GAIN']} 个百分点，95% 区间 {substitutions['GAINCI']}。条件均值为 97.37%（877 条）和 95.26%（1071 条），子集不同；共同命中的 874 条记录均为 97.38%。\n\n")
    cn+='''## D. 数学求解器消融

去掉时延促进项时，在梯度与步长界中均令 gamma=0；去掉调制惩罚时全程 lambda=0。固定惩罚在每个候选的初始增益处计算 $\\lambda=2.5C_{g^{(0)}}-1$，并跨两轮更新保持不变。K 网格为 1、4、8、17（H=8）；H 网格为 2、4、8、16（K=8）。H=2 时只有五个窗口，有效 K 上限为五。迭代预算保持一致。

'''
    cn+=md_table(['消融','MAE','Hit','Acc.','Conditional'],ablation_rows)
    cn+=(f"删除时延促进项后，1200 条记录的最终时延与量化序列均未变化。删除调制惩罚后，汇总准确率升至 {no_pen:.2f}%，固定惩罚仅为 {fixed:.2f}%。固定增益下全局最小解的顶点性质，并不保证有限步同伦估计更准确。应限制‘极点惩罚必然有益’的结论。H=4 等诊断结果较好，也不据此替换 K=8、H=8 的参考设置。\n\n")
    cn+='''## E. CNN 中心监督与推理中心

三种模型均使用同一 2040/360 原始记录划分，训练种子 0、15 epochs、Adam 学习率 0.001、批大小 64。单中心训练将其视图重复两次，使三种模型均有 4080 个训练视图和相同优化步数；验证始终使用相同的 720 个混合视图，按验证准确率首次最大值选模型。测试中心作为独立因素，主比较固定在最终数学中心，另完整列出原始 EXPP 中心（30 次迭代）的结果。

'''
    cn+=f"Raw、Math、Mixture 选中轮次为 {substitutions['EPOCHS']}，验证准确率为 "+'、'.join(f"{100*t['best_validation_accuracy']:.2f}%" for t in training)+'。Mixture 重训权重与原模型逐张量完全相同。\n\n'
    cn+=md_table(['训练监督','推理中心','MAE','Hit','Acc.','Conditional'],centre_rows)
    cn+=(f"固定数学推理中心时，三种固定预算运行中 Mixture 平均准确率最高。Mixture 改用 Raw 推理中心可得到 {raw_inference['modulation_accuracy_percent']:.2f}% 准确率和 {raw_inference['hit_rate_percent']:.2f}% 命中率，但这仅说明中心敏感性，不能用已观察的测试集重新选择部署中心。仅运行一个训练种子，尚未量化训练初始化变异。\n\n")
    cn+='''## F. 固定单帧诊断

主图显示 -4 dB 的 seed 10001（修正成功）与 seed 9999（失败）：原始接收信号、STCI、最终 EXPP 分布、Top-K 快速与精细评分、数学窗口、CNN 窗口，以及真值和公共相位对齐后的四状态序列。10001 从晚 1 点修正到真值；9999 从早 1 点变为早 3 点。另保留 -2 dB seed 10106：数学方法本来精确，CNN 却变为早 1 点。案例从既有结果中按固定规则选择，是条件化示例，并非随机代表样本或调参依据。

## G. 运行时间与范围

CPU 计时使用 Intel Xeon Gold 5317 @ 3.00 GHz，绑定一个逻辑 CPU，NumPy BLAS 与 PyTorch 均为单线程。串行测量全部 1200 条记录，排除 12 次预热。EXPP、筛选和候选 LS 为三轮总和；端到端行是总计，不与分项再次求和。排除模型加载、磁盘、信号生成、Bootstrap 和制图，保留控制开销。

'''
    cn+=md_table(['阶段','Mean (ms)','P50 (ms)','P95 (ms)'],timing_rows)
    cn+=(f"候选 LS 占数学平均延迟 {substitutions['LSSHARE']}%。V3 与 CNN 增强平均为 {substitutions['MATHTIME']}、{substitutions['CNNTIME']} ms，增量 {substitutions['OVERHEAD']} ms。另以 NVIDIA A30、batch=1、30 次预热、1200 次显式同步测量 CNN：包含 H2D、前向和读出，不含 CPU 特征构造；均值/P50/P95 为 {substitutions['GPUMEAN']}/{substitutions['GPUP50']}/{substitutions['GPUP95']} ms。这不是整个 NumPy 求解器的 GPU 加速，也不声称端到端加速。主机负载与启动开销包含在实测延迟内。\n\n所有结论限于单脉冲合成模型，未验证多径、杂波、振荡器误差、非理想 RIS 或实测数据。消融揭示了当前惩罚和中心设置的局限；重新调参和扩大结论需要独立新数据及更多训练初始化。\n\n")
    outputs={HERE/'sections/07_experiments.tex':template,HERE/'sections/generated_extension_tables.tex':tables,
             HERE/'sections/generated_tables.tex':original,chinese_path:prefix+cn+'# VIII. 结论'+suffix}
    manifest={'inputs':{name:hashlib.sha256((DATA/f'{name}.json').read_bytes()).hexdigest() for name in datasets},
              'outputs':{str(path.relative_to(ROOT)):hashlib.sha256(text.encode()).hexdigest() for path,text in outputs.items()}}
    outputs[HERE/'extension_results_manifest.json']=json.dumps(manifest,indent=2)+'\n'
    outputs[HERE/'results_manifest.json']=json.dumps(manifest,indent=2)+'\n'
    for path,text in outputs.items():
        if args.check:
            if path.read_text()!=text: raise SystemExit(f'Stale measured results: {path}')
        else: path.write_text(text)
    print('Extension numbers verified.' if args.check else 'Extension numbers synchronized.')


if __name__=='__main__': main()
