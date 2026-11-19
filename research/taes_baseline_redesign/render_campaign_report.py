"""Display-only formatting of frozen analysis JSON. No estimators or tests."""
import argparse,json
from pathlib import Path


def ci(r,k):
    v=r[k];e=v['estimate'];bounds=v['CI95']
    if e is None:return 'undefined'
    return f"{e:.3f} [{bounds[0]:.3f}, {bounds[1]:.3f}]" if all(x is not None for x in bounds) else f'{e:.3f} [undefined CI]'


def table(rows,keys):
    cell=lambda x:str(x).replace('|','\\|').replace('\n',' ')
    return ['|'+'|'.join(keys)+'|','|'+'|'.join(['---']*len(keys))+'|']+['|'+'|'.join(cell(r.get(k,'')) for k in keys)+'|' for r in rows]


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);a=p.parse_args();root=Path(a.folder);out=root/'analysis'
    lock=json.loads((root/'locked_config.json').read_text());S=json.loads((out/'summary.json').read_text());M=json.loads((out/'matched_natural_scan_cohort.json').read_text());P=json.loads((out/'primary_tests.json').read_text())
    text=['# 完整 TAES 独立基线实验报告','',f"锁定 ID `{lock['lock_id']}`。本报告只格式化已冻结分析程序的输出，不重新计算估计量、区间、p值或配置选择。所有数字的机器可读来源保留。",'',
          '## 数据与比较角色','', '新测试集：200个record seed ×6 SNR ×2配对增益条件，2400条观测。信号独立簇为200，不是2400；五个优化器seed/三个训练初始化不增加独立信号数。',
          f"自然全扫描使用每SNR/相位{len(lock['natural_am_seeds'])}条锁定子集；固定窗口NLP使用每SNR/相位{len(lock['nlp_seeds'])}条。完整子集与共同预算的全量运行分别报告。",'',
          '## 全量盲同步主表：自然终止','', '区间为record-seed聚类bootstrap的逐项95%区间。Accuracy为采样相位状态准确率，允许一个公共QPSK旋转，不是解码bit准确率。']
    full=[];detailed=[];subset=[];oracle=[];abl=[];budget=[];status=[]
    methods=['Proposed','GA','MF','STCI-only','STCI+LS','CNN-mean:positive_real','CNN-mean:uniform_phase']
    for phase in lock['phases']:
        for method in methods:
            for snr in ['pooled']+lock['SNRs']:
                r=S[f'{phase}|{method}|natural|{snr}'];row=dict(phase=phase,method=method,SNR=snr,n=r['signal_observations'],clusters=r['record_seed_clusters'],Hit=ci(r,'Hit_percent'),Accuracy=ci(r,'Modulation_Accuracy'),MAE=ci(r,'Delay_MAE'),Own=ci(r,'Own_hit_accuracy'),Common=ci(r,'Common_hit_accuracy'),Common_n_runs=r['common_hit_denominator_runs'],Runtime_ms=f"{r['Runtime_mean_ms']:.2f}/{r['Runtime_P50_ms']:.2f}/{r['Runtime_P95_ms']:.2f}")
                (full if snr=='pooled' else detailed).append(row)
        for method in ['Proposed','GA','AM-DP','Full-delay EXPP-I']:
            for snr in ['pooled']+lock['SNRs']:
                r=M[f'{phase}|{method}|{snr}'];subset.append(dict(phase=phase,method=method,SNR=snr,n=r['signal_observations'],clusters=r['record_seed_clusters'],Hit=ci(r,'Hit_percent'),Accuracy=ci(r,'Modulation_Accuracy'),MAE=ci(r,'Delay_MAE'),coverage=r['mean_scan_coverage']))
        for snr in ['pooled']+lock['SNRs']:
            r=S[f'{phase}|Oracle|natural|{snr}'];oracle.append(dict(phase=phase,SNR=snr,n=r['signal_observations'],Accuracy=ci(r,'Modulation_Accuracy'),objective=r['mean_discrete_objective'],Runtime_ms=r['Runtime_mean_ms']))
        for method in lock['variants']:
            for snr in ['pooled']+lock['SNRs']:
                r=S[f'{phase}|{method}|natural|{snr}'];abl.append(dict(phase=phase,variant=method,SNR=snr,n=r['signal_observations'],Hit=ci(r,'Hit_percent'),Accuracy=ci(r,'Modulation_Accuracy'),MAE=ci(r,'Delay_MAE')))
        for method in ['GA','AM-DP','Full-delay EXPP-I']:
            for b in ['low','medium','high']:
                r=S[f'{phase}|{method}|{b}|pooled'];budget.append(dict(phase=phase,method=method,budget=b,allocated_ms=1000*lock['budgets'][b],actual_ms=f"{r['Runtime_mean_ms']:.2f}/{r['Runtime_P50_ms']:.2f}/{r['Runtime_P95_ms']:.2f}",Hit=ci(r,'Hit_percent'),Accuracy=ci(r,'Modulation_Accuracy'),coverage=r['mean_scan_coverage'],incomplete=r['incomplete_scans'],sampled_peak_MiB=r['sampled_peak_RSS_mean_MiB'],increment_MiB=r['sampled_increment_mean_MiB']))
        for key,r in S.items():
            if key.startswith(phase+'|') and key.endswith('|pooled'):status.append(dict(group=key,status_counts=r['status_counts'],n_runs=r['optimizer_or_network_runs'],feasible=r['feasible_runs']))
    keys=['phase','method','n','clusters','Hit','Accuracy','MAE','Own','Common','Common_n_runs','Runtime_ms']
    text+=table(full,keys)
    text+=['','## 匹配自然扫描子集','', '这里的Proposed/GA也限制为同一子集。不能把该表与上面的全量表混为相同样本量。自然扫描完成仅指全部合法时延被处理，不是联合全局最优。']+table([r for r in subset if r['SNR']=='pooled'],['phase','method','n','clusters','Hit','Accuracy','MAE','coverage'])
    text+=['','## 预定共同主要检验','', '差值均为Proposed减去baseline，单位百分点。8个pooled检验使用Holm；主比较GA为全量自然终止，AM-DP为锁定自然扫描子集。必须结合两个端点的方向、区间和多重校正，不以单个显著结果宣称统一优越。']+table(P,['phase','baseline','endpoint','n_clusters','Proposed_minus_baseline_pp','CI95','Bonferroni_family_CI','p_uncorrected','p_Holm','reject_FWER_0_05'])
    text+=['','## Oracle Window（独立诊断）','', '只提供真实时延，仍采用有限相位求解；不作为盲接收机或严格准确率上界。']+table(oracle,['phase','SNR','n','Accuracy','objective','Runtime_ms'])
    text+=['','## 预算与资源','', 'Runtime列为均值/P50/P95。预算为合作式时钟，实际超额/提前结束均保留。Proposed保持完整冻结程序，并不声称每条记录严格满足validation-median低档上限；其自然运行点和各rounds消融另列，不与截断baseline含糊混作相同硬时限。']+table(budget,['phase','method','budget','allocated_ms','actual_ms','Hit','Accuracy','coverage','incomplete','sampled_peak_MiB','increment_MiB'])
    text+=['','## 解释限制与审计','',
       '原始调参使用单个validation record seed跨12条件，独立验证簇有限；不把它称为充分覆盖所有波形的最优调参。锁定后旧validation补充审计为探索性，不更换测试配置，不把已观察测试集重新叫作未见。',
       'CNN均值是三个训练初始化的平均表现，不是ensemble推理器。记录区间固定这些网络；训练seed标准差单列，不把它混为record置信区间。六个旧checkpoint无重训、无SNR门控、无family switching。历史训练wall-clock未记录，明确不可用而非零。',
       '内存为10ms采样进程RSS，包含库和已加载模型；RSS增量也不是隔离分配器精确峰值，不能据此单独声称算法内存优势。初始化/参考λ路径准备计费；JIT及模型warmup记录在worker文件，解释器早期导入未重构。',
       '固定窗口trust-constr不进入盲同步主表；原始状态、阶段可行性和调用计数仍见summary/逐记录日志。120阶段尝试不等于120阶段都收敛，局部退出不作全局认证。',
       '所有预定变体、各优化器seed、预算退出、无可行输出和失败记录保留。准确率与目标优劣分别解释，不改变论文数值、图像或结论。',
       '完整结果索引：MAIN_RESULTS_CI.md、MATCHED_SCAN_CI.md、ABLATIONS_CI.md、CNN_STABILITY.md、candidate_recall_failure.json、failure_cases.csv、all_summary.csv、summary.json、primary_tests.json和figures/。']
    for name,records,fields in [('FINAL_REPORT.md',None,None),('MAIN_RESULTS_CI.md',detailed,['phase','method','SNR','n','clusters','Hit','Accuracy','MAE','Own','Common']),('MATCHED_SCAN_CI.md',subset,['phase','method','SNR','n','clusters','Hit','Accuracy','MAE','coverage']),('ABLATIONS_CI.md',abl,['phase','variant','SNR','n','Hit','Accuracy','MAE']),('RUN_STATUS.md',status,['group','n_runs','feasible','status_counts'])]:
        with (out/name).open('x') as f:f.write('\n'.join(text if records is None else table(records,fields))+'\n')
    stability=json.loads((out/'cnn_training_stability.json').read_text())
    with (out/'CNN_STABILITY.md').open('x') as f:f.write('\n'.join(table(stability,['phase','family','snr','training_seed_accuracies','mean_accuracy','training_seed_SD','n_training_initializations']))+'\n')


if __name__=='__main__':main()
