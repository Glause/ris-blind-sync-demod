"""Vector plots of the actual frozen extension results and fixed-record traces."""
import hashlib
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ris_blind_sync.solver.core import best_phase_acc

DATA=ROOT/'results/taes_extension_20261112'
OUT=HERE/'figures'
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,
 'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,
 'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
COLORS=['#555555','#CC79A7','#009E73','#0072B2','#D55E00','#000000']
STYLES=['x:','v--','^-.','o-','s--','d:']


def main():
    datasets={name:json.loads((DATA/f'{name}.json').read_text()) for name in ('baselines','ablation','cnn_centres','cases')}
    snrs=datasets['baselines']['snrs']
    manifest={'inputs':{name:hashlib.sha256((DATA/f'{name}.json').read_bytes()).hexdigest() for name in datasets},'figures':{}}
    def values(dataset,method,key):
        return [dataset['per_snr'][str(snr)][method]['cnn'][key] for snr in snrs]
    def save(fig,name):
        fig.canvas.draw(); info={}
        for suffix in ('pdf','eps','png'):
            path=OUT/f'{name}.{suffix}'; fig.savefig(path,facecolor='white')
            info[suffix]=hashlib.sha256(path.read_bytes()).hexdigest()
        manifest['figures'][name]=info; plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(6.9,4.2),sharex=True,layout='constrained')
    methods=[('unmodulated_mf','Unmodulated MF'),('stci_only','STCI + direct slicing'),('stci_ls','STCI + LS'),('v3','V3 candidate search'),('v3_cnn','V3 + CNN'),('oracle','Oracle window')]
    for ax,key,label in zip(axes.flat,['delay_mae','hit_rate_percent','modulation_accuracy_percent','conditional_accuracy_percent'],['Delay MAE (samples)','Exact-delay hit rate (%)','Modulation accuracy (%)','Conditional accuracy (%)']):
        for color,style,(method,name) in zip(COLORS,STYLES,methods):
            ax.plot(snrs,values(datasets['baselines'],method,key),style,color=color,lw=1.1,ms=3,label=name)
        ax.set(ylabel=label,xticks=snrs); ax.grid(color='0.88',lw=.5)
        if key!='delay_mae': ax.set_ylim(20 if key.endswith('accuracy_percent') else 0,102)
    for ax in axes[-1]: ax.set_xlabel('SNR (dB)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
    save(fig,'baseline_comparison')

    fig,axes=plt.subplots(1,2,figsize=(6.9,2.5),layout='constrained')
    for color,style,key,label in zip(COLORS,STYLES,['v3','no_delay_extreme','no_modulation_penalty','fixed_modulation_penalty'],['V3 homotopy','No delay penalty','No modulation penalty','Fixed modulation penalty']):
        axes[0].plot(snrs,values(datasets['ablation'],key,'modulation_accuracy_percent'),style,color=color,lw=1.1,ms=3,label=label)
    axes[0].set(xlabel='SNR (dB)',ylabel='Modulation accuracy (%)',xticks=snrs)
    axes[0].legend(frameon=False,fontsize=6.5)
    for color,style,mode,label in zip(COLORS,STYLES,['raw','mathematical','mixture'],['Raw supervision','Math supervision','Mixture supervision']):
        axes[1].plot(snrs,values(datasets['cnn_centres'],f'{mode}_to_mathematical','modulation_accuracy_percent'),style,color=color,lw=1.1,ms=3,label=label)
    axes[1].set(xlabel='SNR (dB)',ylabel='Modulation accuracy (%)',xticks=snrs)
    axes[1].legend(frameon=False,fontsize=6.5)
    for ax in axes: ax.grid(color='0.88',lw=.5)
    save(fig,'penalty_and_centre_ablation')

    fig,axes=plt.subplots(1,2,figsize=(6.9,2.35),layout='constrained')
    for snr,color,style in zip([-4,0,6],COLORS,STYLES):
        axes[0].plot([1,4,8,17],[datasets['ablation']['per_snr'][str(snr)][name]['cnn']['modulation_accuracy_percent'] for name in ['top_k_1','top_k_4','v3','top_k_17']],style,color=color,lw=1.1,ms=3,label=f'{snr} dB')
        axes[1].plot([2,4,8,16],[datasets['ablation']['per_snr'][str(snr)][name]['cnn']['modulation_accuracy_percent'] for name in ['radius_2','radius_4','v3','radius_16']],style,color=color,lw=1.1,ms=3,label=f'{snr} dB')
    axes[0].set(xlabel='Retained candidates K',ylabel='Modulation accuracy (%)',xticks=[1,4,8,17])
    axes[1].set(xlabel='Search half-width H (samples)',ylabel='Modulation accuracy (%)',xticks=[2,4,8,16])
    for ax in axes: ax.grid(color='0.88',lw=.5); ax.legend(frameon=False)
    save(fig,'candidate_sensitivity')

    with np.load(DATA/'cases.signals.npz') as archive:
        arrays={key:archive[key] for key in archive.files}
    def draw_case(axes,case):
        name=case['name']; y,x,truth,mm,mc=[arrays[f'{name}_{key}'] for key in ('y','x','truth','m_math','m_cnn')]
        trace=case['trace']; step=trace['iterations'][-1]
        kt,km,kc=case['k_true'],case['k_math'],case['k_cnn']
        axes[0].plot(np.arange(len(y)),y.real,color='0.45',lw=.35)
        axes[0].axvspan(kt,kt+len(x),color='#CCECF4',zorder=0)
        axes[0].set(ylabel='(a) Re(y)',xlim=(0,len(y)))
        lo,hi=kt-24,kt+24
        indices=np.arange(lo,hi+1)
        stat=np.asarray(trace['stci_statistic']); axes[1].plot(indices,stat[indices]/stat.max(),color=COLORS[3],lw=1)
        axes[1].axvline(trace['coarse_delay'],color=COLORS[4],ls='--',lw=.9)
        axes[1].set(ylabel='(b) STCI',ylim=(0,1.08),xlim=(lo,hi))
        distribution=np.asarray(step['distribution'])
        axes[2].stem(indices,distribution[indices],linefmt='C0-',markerfmt='C0.',basefmt=' ')
        axes[2].set(ylabel='(c) EXPP',ylim=(0,1.08),xlim=(lo,hi))
        candidates=np.asarray(step['candidates']); fast=np.asarray(step['fast_scores']); refined=np.asarray(step['refined_scores']); scale=max(fast.max(),refined.max())
        axes[3].plot(candidates,fast/scale,'o-',color=COLORS[3],ms=2,lw=.8,label='Fast')
        axes[3].plot(step['selected'],refined/scale,'s',color=COLORS[4],ms=3,label='Refined top-K')
        axes[3].set(ylabel='(d) Score',xlim=(lo,hi)); axes[3].legend(frameon=False,fontsize=6,loc='lower left',ncol=2)
        for ax,k,label in [(axes[4],km,'(e) Math window'),(axes[5],kc,'(f) CNN window')]:
            ax.plot(np.arange(len(x)),(y[k:k+len(x)]*np.conj(x)).real,color=COLORS[3] if k==km else COLORS[4],lw=.5)
            ax.set(ylabel='(e) Re(z)' if ax is axes[4] else '(f) Re(z)',xlim=(0,len(x)))
            ax.text(.98,.88,f'{"Math" if ax is axes[4] else "CNN"}: k={k}, error={k-kt:+d}',transform=ax.transAxes,ha='right',va='top',fontsize=6.5,bbox={'facecolor':'white','edgecolor':'none','pad':.2})
        _,mm=best_phase_acc(mm,truth); _,mc=best_phase_acc(mc,truth)
        states=lambda m:np.round(np.angle(m)/(np.pi/2)).astype(int)%4
        for m,color,ls,label in [(truth,'0.15','-','True'),(mm,COLORS[3],'--','Math'),(mc,COLORS[4],':','CNN')]:
            axes[6].step(np.arange(len(x)),states(m),where='post',color=color,ls=ls,lw=.8,label=label)
        axes[6].set(ylabel='(g) State',xlabel='Sample within pulse',yticks=[0,1,2,3],ylim=(-.2,3.3),xlim=(0,len(x)))
        axes[6].legend(frameon=False,fontsize=6,loc='upper right',ncol=3)
        for ax in axes[1:4]: ax.axvline(kt,color='0.25',ls=':',lw=.8)
        for ax in axes: ax.tick_params(labelsize=6.5); ax.grid(color='0.91',lw=.4)
        for ax in axes[:6]: ax.tick_params(axis='x',labelsize=6)
        axes[0].set_title(f"{name.capitalize()}: seed {case['seed']}, {case['snr']} dB",fontsize=8)
    selected=datasets['cases']['cases'][:2]
    fig,axes=plt.subplots(7,2,figsize=(6.9,6.4),layout='constrained')
    for j,case in enumerate(selected): draw_case(axes[:,j],case)
    save(fig,'single_record_success_failure')
    fig,axes=plt.subplots(7,1,figsize=(3.45,6.4),layout='constrained')
    draw_case(axes,datasets['cases']['cases'][2]); save(fig,'single_record_harm')
    (OUT/'extension_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('saved',len(manifest['figures']),'extension vector figures')


if __name__=='__main__': main()
