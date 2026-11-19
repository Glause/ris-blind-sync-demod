"""Standalone research figures; never writes into manuscript figures."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .campaign_support import SNRS


def plot_all(folder,lock,summary,matched,recall):
    out=Path(folder)/'analysis/figures';out.mkdir(exist_ok=False)
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'legend.frameon':False})
    def save(fig,name):
        fig.tight_layout()
        for ext in ['pdf','eps','png']:fig.savefig(out/f'{name}.{ext}',bbox_inches='tight')
        plt.close(fig)
    def curves(data,phase,methods,matched_flag=False):
        fig,axes=plt.subplots(1,3,figsize=(10,3))
        for method in methods:
            rs=[data[f'{phase}|{method}|{s}' if matched_flag else f'{phase}|{method}|natural|{s}'] for s in SNRS]
            for ax,metric in zip(axes,['Delay_MAE','Hit_percent','Modulation_Accuracy']):
                ax.plot(SNRS,[r[metric]['estimate'] for r in rs],marker='o',label=f"{method} (n={rs[0]['signal_observations']})")
                ax.set(xlabel='SNR (dB)',ylabel=metric);ax.grid(color='.9');ax.legend(fontsize=6)
        return fig
    for phase in lock['phases']:
        save(curves(summary,phase,['Proposed','GA','MF','STCI-only','STCI+LS','CNN-mean:positive_real','CNN-mean:uniform_phase']),f'full_cohort_{phase}')
        save(curves(matched,phase,['Proposed','GA','AM-DP','Full-delay EXPP-I'],True),f'matched_natural_scans_{phase}')
        for factor in ['delay','score','penalty','topK','radius','rounds']:
            methods=[m for m in lock['variants'] if m.startswith(factor+':')]
            save(curves(summary,phase,methods),f'ablation_{factor}_{phase}')
        fig,axes=plt.subplots(1,3,figsize=(10,3))
        for method in ['GA','AM-DP','Full-delay EXPP-I']:
            rs=[summary[f'{phase}|{method}|{b}|pooled'] for b in ['low','medium','high']]
            for ax,metric in zip(axes,['Modulation_Accuracy','Hit_percent','Runtime_mean_ms']):
                values=[r[metric]['estimate'] if isinstance(r[metric],dict) else r[metric] for r in rs]
                ax.plot([lock['budgets'][b]*1000 for b in ['low','medium','high']],values,'o-',label=method)
                ax.set(xlabel='Allocated wall-clock budget (ms)',ylabel=metric);ax.grid(color='.9');ax.legend(fontsize=6)
        save(fig,f'accuracy_budget_{phase}')
        fig,axes=plt.subplots(1,2,figsize=(7,3))
        for method in ['GA','AM-DP','Full-delay EXPP-I']:
            rs=[summary[f'{phase}|{method}|{b}|pooled'] for b in ['low','medium','high']]
            for ax,key in zip(axes,['mean_scan_coverage','sampled_increment_mean_MiB']):
                if all(r[key] is None for r in rs):continue
                ax.plot([1,3,10],[r[key] for r in rs],marker='o',label=method);ax.set(xlabel='Budget / validation median',ylabel=key);ax.legend(fontsize=6);ax.grid(color='.9')
        save(fig,f'coverage_memory_{phase}')
        fig,axes=plt.subplots(1,2,figsize=(7,3))
        for roundno,ax in zip([1,3],axes):
            rows=[next(r for r in recall if r['phase']==phase and r['snr']==s and r['round']==roundno) for s in SNRS]
            for key in ['true_in_local','top1','top4','top8','selected_hit']:ax.plot(SNRS,[r[key] for r in rows],'o-',label=key)
            ax.set(title=f'Round {roundno}',xlabel='SNR (dB)',ylabel='Recall / hit (%)');ax.legend(fontsize=6);ax.grid(color='.9')
        save(fig,f'recall_{phase}')
        fig,ax=plt.subplots(figsize=(4,3))
        for method in ['LS-EXPP-I fixed window','Trust-constr fixed window']:
            rows=[summary[f'{phase}|{method}|natural|{s}'] for s in SNRS]
            ax.plot(SNRS,[r['mean_discrete_objective'] for r in rows],'o-',label=method)
        ax.set(xlabel='SNR (dB)',ylabel='Common hard-decision full-record objective');ax.legend(fontsize=6);save(fig,f'fixed_window_control_{phase}')
    # Prespecified validation record. No test outcome enters case selection.
    with np.load(Path(folder)/'validation/qualitative_outputs.npz') as z:
        z={k:z[k] for k in z.files}
        with np.load(Path(folder)/'validation/qualitative_CNN.npz') as nn:z.update({k:nn[k] for k in nn.files})
        y=z['y'];truth=z['truth'];k0=int(z['k_true']);M=len(truth)
        from ris_blind_sync.solver.core import best_phase_acc
        fig,axes=plt.subplots(4,2,figsize=(7.16,8))
        for i,(key,label) in enumerate([('proposed','Proposed'),('GA','GA seed 0'),('AMDP','AM-DP seed 0'),('CNN','Proposed + CNN seed 0')]):
            accuracy,hard=best_phase_acc(z[key],truth);k=int(z[key+'_k'])
            state=lambda a:np.rint(np.angle(a)/(np.pi/2)).astype(int)%4
            axes[i,0].step(range(M),state(truth),where='post',color='k',label='True')
            axes[i,0].step(range(M),state(hard),where='post',ls='--',label='Recovered')
            wrong=abs(hard-truth)>1e-3;axes[i,0].scatter(np.flatnonzero(wrong),state(hard)[wrong],s=6,marker='x',color='r')
            axes[i,0].set(title=f'{label}: {accuracy:.3f}%',yticks=[0,1,2,3],xlabel='Pulse sample',ylabel='Phase state');axes[i,0].legend(fontsize=6)
            ax=axes[i,1];ax.plot(abs(y),color='.6',lw=.4)
            for kk,color,ls,title in [(k0,'k','-','True'),(k,'C1','--','Estimated')]:
                ax.axvline(kk,color=color,ls=ls,label=title);ax.axvline(kk+M,color=color,ls=ls)
            ax.set(title=f'{label}: k={k}, error={k-k0:+d}',xlabel='Full-record sample',ylabel='Magnitude');ax.legend(fontsize=6)
        save(fig,'validation_single_record_phase_window')
