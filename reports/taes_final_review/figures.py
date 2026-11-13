"""Fresh IEEE-width vector plots; no historical figures or results overwritten."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run import OUT,P,write,sha

def main():
    folder=OUT/'figures';folder.mkdir(exist_ok=False);summary=json.loads((OUT/'uncertainty.json').read_text());means=json.loads((OUT/'cnn_seed_mean_statistics.json').read_text())['conditions'];snrs=P['snrs'];manifest={}
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
    def save(fig,name):
        fig.tight_layout();manifest[name]={}
        for ext in ['pdf','eps','png']:
            p=folder/(name+'.'+ext);fig.savefig(p,bbox_inches='tight');manifest[name][ext]=sha(p)
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(7.16,2.45))
    for ax,key,label in zip(axes,['delay_mae','hit_rate_percent','modulation_accuracy_percent'],['Delay MAE (samples)','Exact-delay hit (%)','Modulation accuracy (%)']):
        for method,title,marker in [('samplewise__native_expp__raw','Frozen','s'),('samplewise__direct_argmax__regularized','Confirmed math','o')]:
            vals=[summary['positive_real'][method]['per_snr'][str(s)]['candidate'] for s in snrs];v=np.array([p[key] for p in vals]);ci=np.array([p['marginal_bootstrap'][key]['ci95'] for p in vals]).T
            ax.errorbar(snrs,v,yerr=[np.maximum(v-ci[0],0),np.maximum(ci[1]-v,0)],marker=marker,capsize=2,label=title,lw=1)
        vals=[means['positive_real']['positive_real'][str(s)][key] for s in snrs];v=np.array([p['mean'] for p in vals]);ci=np.array([p['fixed_network_record_ci95'] for p in vals]).T
        ax.errorbar(snrs,v,yerr=[np.maximum(v-ci[0],0),np.maximum(ci[1]-v,0)],marker='^',capsize=2,label='CNN mean (3 seeds)',lw=1)
        ax.set(xlabel='SNR (dB)',ylabel=label,xticks=snrs);ax.grid(color='.88');ax.legend(frameon=False)
    save(fig,'final_confirmation_metrics')
    rows=list(csv.DictReader((OUT/'candidate_recall.csv').open()));fig,axes=plt.subplots(1,2,figsize=(7.16,2.5))
    for ax,outer in zip(axes,[0,2]):
        method='samplewise__direct_argmax__regularized';sub={int(r['snr']):r for r in rows if r['phase']=='positive_real' and r['method']==method and int(r['outer'])==outer and r['snr']!='pooled'}
        for key,title in [('recall_top1_percent','Top-1 recall'),('recall_top4_percent','Top-4 recall'),('recall_top8_percent','Top-8 recall'),('selected_hit_percent','Refined hit')]:ax.plot(snrs,[float(sub[s][key]) for s in snrs],marker='o',label=title,lw=1)
        ax.set(title=f'Confirmed round {outer+1}',xlabel='SNR (dB)',ylabel='Recall / hit (%)',xticks=snrs);ax.grid(color='.88');ax.legend(frameon=False)
    save(fig,'final_candidate_recall')
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.5))
    for n,title in [('oracle_samplewise','Oracle samplewise'),('oracle_blockwise','Oracle known-block'),('blockwise__direct_argmax__raw','Oracle block/raw'),('blockwise__direct_argmax__regularized','Oracle block/reg'),('samplewise__direct_argmax__regularized','Blind sample/reg')]:axes[0].plot(snrs,[summary['positive_real'][n]['per_snr'][str(s)]['candidate']['modulation_accuracy_percent'] for s in snrs],marker='o',lw=1,label=title)
    axes[0].set(xlabel='SNR (dB)',ylabel='Modulation accuracy (%)',title='Structure control, positive gain',xticks=snrs)
    for family,title in [('positive_real','Positive-only training'),('uniform_phase','Phase-augmented training')]:axes[1].plot(snrs,[means['uniform_phase'][family][str(s)]['modulation_accuracy_percent']['mean'] for s in snrs],marker='o',label=title,lw=1)
    axes[1].plot(snrs,[summary['uniform_phase']['samplewise__direct_argmax__regularized']['per_snr'][str(s)]['candidate']['modulation_accuracy_percent'] for s in snrs],marker='s',label='Math, random phase',lw=1)
    axes[1].set(xlabel='SNR (dB)',ylabel='Modulation accuracy (%)',title='Random complex-gain phase',xticks=snrs)
    for ax in axes:ax.grid(color='.88');ax.legend(frameon=False)
    save(fig,'final_structure_phase_controls');write(folder/'manifest.json',manifest)
    print('generated three fresh PDF/EPS/PNG figure groups')

if __name__=='__main__':main()
