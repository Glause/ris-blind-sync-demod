"""Fresh IEEE-width vector plots; no historical figures or results overwritten."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .run import OUT,P,write,sha

def main():
    folder=OUT/'figures';folder.mkdir(exist_ok=True);summary=json.loads((OUT/'uncertainty.json').read_text());means=json.loads((OUT/'cnn_seed_mean_statistics.json').read_text())['conditions'];snrs=P['snrs'];manifest={}
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
    def save(fig,name):
        fig.tight_layout();manifest[name]={}
        for ext in ['pdf','eps','png']:
            p=folder/(name+'.'+ext);fig.savefig(p,bbox_inches='tight');manifest[name][ext]=sha(p)
        plt.close(fig)
    metric_specs=[
        ('delay_mae','Delay MAE (samples)','final_confirmation_delay_mae'),
        ('hit_rate_percent','Exact-delay hit (%)','final_confirmation_hit'),
        ('modulation_accuracy_percent','Modulation accuracy (%)','final_confirmation_accuracy')]
    # These standalone panels occupy one third of the final two-column width.
    # Compensate for LaTeX scaling without changing their data or arrangement.
    plt.rcParams.update({'font.size':11,'axes.labelsize':11,'legend.fontsize':10})
    for key,label,name in metric_specs:
        fig,ax=plt.subplots(figsize=(3.45,2.45))
        for method,title,marker in [('samplewise__native_expp__raw','Frozen','s'),('samplewise__direct_argmax__regularized','Confirmed math','o')]:
            vals=[summary['positive_real'][method]['per_snr'][str(s)]['candidate'] for s in snrs];v=np.array([p[key] for p in vals]);ci=np.array([p['marginal_bootstrap'][key]['ci95'] for p in vals]).T
            ax.errorbar(snrs,v,yerr=[np.maximum(v-ci[0],0),np.maximum(ci[1]-v,0)],marker=marker,capsize=2,label=title,lw=1)
        vals=[means['positive_real']['positive_real'][str(s)][key] for s in snrs];v=np.array([p['mean'] for p in vals]);ci=np.array([p['fixed_network_record_ci95'] for p in vals]).T
        ax.errorbar(snrs,v,yerr=[np.maximum(v-ci[0],0),np.maximum(ci[1]-v,0)],marker='^',capsize=2,label='CNN mean (3 seeds)',lw=1)
        ax.set(xlabel='SNR (dB)',ylabel=label,xticks=snrs);ax.grid(color='.88');ax.legend(frameon=False)
        save(fig,name)
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7})
    rows=list(csv.DictReader((OUT/'candidate_recall.csv').open()))
    for outer,name in [(0,'final_candidate_recall_round1'),(2,'final_candidate_recall_round3')]:
        fig,ax=plt.subplots(figsize=(3.45,2.5))
        method='samplewise__direct_argmax__regularized';sub={int(r['snr']):r for r in rows if r['phase']=='positive_real' and r['method']==method and int(r['outer'])==outer and r['snr']!='pooled'}
        for key,title in [('recall_top1_percent','Top-1 recall'),('recall_top4_percent','Top-4 recall'),('recall_top8_percent','Top-8 recall'),('selected_hit_percent','Refined hit')]:ax.plot(snrs,[float(sub[s][key]) for s in snrs],marker='o',label=title,lw=1)
        ax.set(title=f'Confirmed round {outer+1}',xlabel='SNR (dB)',ylabel='Recall / hit (%)',xticks=snrs);ax.grid(color='.88');ax.legend(frameon=False)
        save(fig,name)
    fig,ax=plt.subplots(1,1,figsize=(3.45,2.5))
    for family,title in [('positive_real','Positive-only training'),('uniform_phase','Phase-augmented training')]:ax.plot(snrs,[means['uniform_phase'][family][str(s)]['modulation_accuracy_percent']['mean'] for s in snrs],marker='o',label=title,lw=1)
    ax.plot(snrs,[summary['uniform_phase']['samplewise__direct_argmax__regularized']['per_snr'][str(s)]['candidate']['modulation_accuracy_percent'] for s in snrs],marker='s',label='Math, random phase',lw=1)
    ax.set(xlabel='SNR (dB)',ylabel='Modulation accuracy (%)',title='Random complex-gain phase',xticks=snrs)
    ax.grid(color='.88');ax.legend(frameon=False)
    save(fig,'final_structure_phase_controls');write(folder/'manifest.json',manifest)
    print('generated three fresh PDF/EPS/PNG figure groups')

if __name__=='__main__':main()
