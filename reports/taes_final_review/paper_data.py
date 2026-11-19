"""Auditable paper-facing numbers, paired mean-network contrasts and tables."""
import csv,json
import numpy as np
from ris_blind_sync.evaluation.metrics import paired_bootstrap_difference
from .run import OUT,P,write

def main():
    summary=json.loads((OUT/'uncertainty.json').read_text());means=json.loads((OUT/'cnn_seed_mean_statistics.json').read_text())['conditions']
    paired={}
    for phase in P['phase_conditions']:
        paired[phase]={}
        for family in P['phase_conditions']:
            runs=[[json.loads(s) for s in (OUT/f'cnn_test/{phase}__{family}_init{i}.jsonl').read_text().splitlines()] for i in [0,1,2]]
            paired[phase][family]={}
            for snr in [None,*P['snrs']]:
                seeds=sorted({r['seed'] for r in runs[0] if snr is None or r['snr']==snr})
                delta=[np.mean([runs[j][i]['accuracy']-r['acc_math'] for j in range(3) for i,r in enumerate(runs[0]) if r['seed']==seed and (snr is None or r['snr']==snr)]) for seed in seeds]
                paired[phase][family]['pooled' if snr is None else str(snr)]=paired_bootstrap_difference(np.zeros(len(delta)),delta)
    write(OUT/'cnn_seed_mean_paired.json',paired)
    path=OUT/'paper_tables.tex'
    lines=[r'\begin{table*}[t]',r'\centering\caption{Fresh positive-real-gain confirmation: 200 records per SNR. CNN entries average three fixed training initializations; the $\pm$ value is their accuracy standard deviation in percentage points.}\label{tab:confirmation}',r'\begin{tabular}{rrrrrrr}\toprule',r'SNR & Math MAE & Math Hit (\%) & Math Acc (\%) & CNN MAE & CNN Hit (\%) & CNN Acc (\%) \\\midrule']
    for snr in P['snrs']:
        p=summary['positive_real']['samplewise__direct_argmax__regularized']['per_snr'][str(snr)]['candidate'];q=means['positive_real']['positive_real'][str(snr)]
        lines.append(f"{snr} & {p['delay_mae']:.3f} & {p['hit_rate_percent']:.2f} & {p['modulation_accuracy_percent']:.2f} & {q['delay_mae']['mean']:.3f} & {q['hit_rate_percent']['mean']:.2f} & ${q['modulation_accuracy_percent']['mean']:.2f}\\pm{q['modulation_accuracy_percent']['training_seed_std']:.2f}$" + r" \\")
    lines.extend([r'\bottomrule\end{tabular}',r'\end{table*}'])
    with path.open('x') as f:f.write('\n'.join(lines)+'\n')
    write(OUT/'paper_data.json',dict(method='samplewise__direct_argmax__regularized',mathematical=summary,cnn_mean=means,cnn_mean_paired=paired))

if __name__=='__main__':main()
