"""Research figures from immutable outputs; never writes manuscript assets."""
import gzip,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from .runner import OUT,PROTOCOL,data

plt.rcParams.update({'font.family':'serif','font.size':9,'axes.labelsize':9,'legend.fontsize':7,
 'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':160,
 'axes.spines.top':False,'axes.spines.right':False})
COLORS=['#222222','#0072B2','#D55E00','#009E73','#CC79A7','#777777','#56B4E9','#E69F00']
STYLES=['o-','s--','^-.','d:','v-','x--','+-.','*:']


def first_stages(path,snr=-4,seed=9999):
    rows=[]
    with gzip.open(path,'rt') as stream:
        for line in stream:
            r=json.loads(line)
            if r['snr']==snr and r['seed']==seed: rows.append(r)
            elif rows: break
    return rows


def main():
    folder=OUT/'figures';folder.mkdir(exist_ok=False); manifest={}
    def save(fig,name):
        files={}
        for suffix in ['pdf','eps','png']:
            path=folder/f'{name}.{suffix}';fig.savefig(path,facecolor='white')
            files[suffix]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
        plt.close(fig);manifest[name]=files
    oracle=json.loads((OUT/'oracle_test/summary.json').read_text());snrs=[-4,-2,0,2,4,6]
    methods=[('legacy_current_120','Legacy current (120)'),('legacy_current_120_feasible','Feasible current (120)'),
       ('zero_budget100_inner25','Zero start (100, 25/stage)'),('negative_budget100_inner1','Negative start (100)'),
       ('none_budget100_inner1','No penalty (100)'),('zero_stages10_inner25','Zero, 10 stages (500)')]
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for color,style,(name,label) in zip(COLORS,STYLES,methods):
        y=[oracle['per_snr'][str(s)][name]['accuracy_percent']['mean'] for s in snrs]
        axes[0].plot(snrs,y,style,color=color,lw=1.2,ms=4,label=label)
    for color,style,(name,label) in zip(COLORS[1:],STYLES[1:],[methods[2],methods[3],methods[4],methods[5]]):
        r=[oracle['per_snr'][str(s)][name]['paired_accuracy_vs_legacy'] for s in snrs]
        y=np.array([v['mean_difference'] for v in r]); bounds=np.array([v['ci95'] for v in r])
        axes[1].errorbar(snrs,y,yerr=abs(bounds.T-y),fmt=style,color=color,ms=4,capsize=2,label=label)
    axes[0].set(ylabel='Oracle modulation accuracy (%)',xlabel='SNR (dB)',xticks=snrs)
    axes[1].set(ylabel='Paired difference vs legacy (points)',xlabel='SNR (dB)',xticks=snrs);axes[1].axhline(0,color='0.5',lw=.7)
    axes[0].legend(frameon=False,fontsize=7);axes[1].legend(frameon=False,fontsize=7)
    for ax in axes:ax.grid(color='0.88',lw=.5)
    save(fig,'oracle_accuracy_and_paired_intervals')
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for color,style,family in zip(COLORS,STYLES,['zero','negative','none','below','above']):
        inner=[1,5,10,25]; budget=[oracle['pooled'][f'{family}_budget100_inner{k}']['accuracy_percent']['mean'] for k in inner]
        stages=[oracle['pooled'][f'{family}_stages10_inner{k}' if k!=5 else f'{family}_budget100_inner5']['accuracy_percent']['mean'] for k in inner]
        axes[0].plot(inner,budget,style,color=color,label=family,ms=4)
        axes[1].plot(np.array(inner)*20,stages,style,color=color,label=family,ms=4)
    axes[0].set(xlabel='Inner steps at each penalty (total budget 100)',ylabel='Oracle accuracy (%)',xticks=[1,5,10,25])
    axes[1].set(xlabel='Gradient evaluations (10 stages per gain pass)',ylabel='Oracle accuracy (%)',xticks=[20,100,200,500])
    for ax in axes:ax.legend(frameon=False);ax.grid(color='0.88',lw=.5)
    save(fig,'stage_depth_and_budget')
    fig,axes=plt.subplots(3,2,figsize=(10,8),layout='constrained')
    plotted=[methods[0],methods[2],methods[3],methods[4]]
    for color,style,(name,label) in zip(COLORS,STYLES,plotted):
        rows=[r for r in first_stages(OUT/f'oracle_test/{name}.stages.jsonl.gz') if r.get('kind')=='penalty']
        x=[r['cumulative_gradient_evaluations'] for r in rows]
        series=[[r['lambda_threshold_ratio'] for r in rows],[r['norm_ratio'] for r in rows],
          [r['unpenalized_objective'] for r in rows],[r['qpsk_distance'] for r in rows],
          [abs(complex(r['gain_real'],r['gain_imag'])) for r in rows],[r['accuracy_percent'] for r in rows]]
        for ax,y in zip(axes.flat,series):ax.plot(x,y,style,color=color,lw=1,ms=2,label=label)
    for ax,label in zip(axes.flat,['Penalty / fixed-gain curvature','Normalized energy','Unpenalized objective','Distance to QPSK','Gain magnitude','Accuracy (%)']):
        ax.set(xlabel='Optimization gradient evaluations',ylabel=label);ax.grid(color='0.9',lw=.5)
    axes[0,0].axhline(1,color='0.5',lw=.8);axes[0,0].legend(frameon=False,fontsize=7)
    fig.suptitle('Fixed first test record: -4 dB, seed 9999; stages and gain passes change the objective',fontsize=10)
    save(fig,'oracle_continuation_trace')
    blind=json.loads((OUT/'blind_test/summary.json').read_text()); selected=[('v3_reference','Frozen V3'),('zero_selected','Zero selected'),('negative_selected','Negative selected'),('no_penalty_selected','No penalty selected')]
    def metric_plot(document,methods,title,name):
        fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True,layout='constrained')
        for ax,key,label in zip(axes.flat,['delay_mae','hit_rate_percent','modulation_accuracy_percent','conditional_accuracy_percent'],['Delay MAE (samples)','Exact-delay hits (%)','Modulation accuracy (%)','Own-hit conditional accuracy (%)']):
            for color,style,(method,lab) in zip(COLORS,STYLES,methods):
                values=[document['per_snr'][str(s)][method]['cnn'][key] for s in snrs]
                ax.plot(snrs,values,style,color=color,ms=4,lw=1.1,label=lab)
            ax.set(ylabel=label,xticks=snrs);ax.grid(color='0.88',lw=.5)
        for ax in axes[-1]:ax.set_xlabel('SNR (dB)')
        h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncol=min(4,len(methods)),frameon=False)
        save(fig,name)
    metric_plot(blind,selected,'','blind_expp_i_metrics')
    delay=json.loads((OUT/'delay_test/summary.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for color,style,family in zip(COLORS,STYLES,['native','positive','convex_negative','none','fixed','convex_negative_restricted']):
        rows=first_stages(OUT/f'delay_test/{family}_estimated.stages.jsonl.gz')
        x=[r['gradient_evaluations'] for r in rows]
        for ax,key in zip(axes,['norm_ratio','mass_outside_gate','k_est']):ax.plot(x,[r[key] for r in rows],style,color=color,ms=2,lw=1,label=family)
    for ax,label in zip(axes,['Squared simplex norm','Mass outside masked gate','Hard delay index']):ax.set(xlabel='Gradient evaluations',ylabel=label);ax.grid(color='0.88',lw=.5)
    axes[1].legend(frameon=False,fontsize=6.5)
    save(fig,'delay_convexification_and_gate')
    wsummary=json.loads((OUT/'window_test/summary.json').read_text())
    wmethods=[('v3_reference','V3 top-K'),('ONE_D_MATCHED','1-D matched'),('W_PPM','PPM'),('W_PPM_TV','PPM + TV'),('W_PPM_TV_ORDER','PPM + TV + order'),('W_ORIGINAL_MATCHED','Historical matched'),('W_ORIGINAL_NATIVE_PORT','Historical native port')]
    metric_plot(wsummary['primary'],wmethods,'','window_primary_metrics')
    metric_plot(wsummary['common_physical_decoder'],wmethods,'','window_common_physical_metrics')
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    keys=['W_PPM','W_PPM_TV','W_PPM_TV_ORDER','W_PPM_HARD','W_ORIGINAL_NATIVE_PORT','ONE_D_MATCHED']
    for ax,key,label in zip(axes,['ppm_penalty','support_runs','hard_adjacent_order_violations'],['PPM penalty','Hard support runs','Hard adjacent inversions']):
        vals=[wsummary['geometry_and_resources'][name][key]['mean'] for name in keys]
        ax.bar(np.arange(len(keys)),vals,color=COLORS[:len(keys)]);ax.set(xticks=np.arange(len(keys)),xticklabels=['PPM','TV','TV+O','Hard','Native','1-D'],ylabel=label)
        ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',color='0.9',lw=.4)
    save(fig,'window_structure_diagnostics')
    # Every representative is fixed in advance: first seed at each SNR, never selected by success.
    wanted=['ONE_D_MATCHED','W_PPM','W_PPM_TV','W_PPM_TV_ORDER','W_PPM_HARD','W_ORIGINAL_NATIVE_PORT']
    points={}
    for line in (OUT/'window_test/records.jsonl').open():
        r=json.loads(line)
        if r['seed']==9999:points[(r['method'],r['snr'])]=r
    for snr in snrs:
        fig,axes=plt.subplots(len(wanted),3,figsize=(14,12),layout='constrained')
        for i,name in enumerate(wanted):
            r=points[(name,snr)]; w=sparse.load_npz(OUT/f'window_test/matrices/{name}/snr{snr}_seed9999.npz').toarray()
            image=axes[i,0].imshow(np.log10(np.maximum(w,1e-8)),origin='lower',aspect='auto',interpolation='none',vmin=-8,vmax=0,cmap='viridis')
            axes[i,0].set(ylabel='Received index',title=f'{name}; h={r["ppm_penalty"]:.2g}')
            rows=w.argmax(0);axes[i,1].plot(np.arange(320),rows,'.',ms=1.5,color='#D55E00')
            axes[i,1].plot(np.arange(320),r['k_true']+np.arange(320),'-',lw=.7,color='0.2')
            axes[i,1].set(ylabel='Selected received index',title=f'runs={r["support_runs"]}, inversions={r["hard_adjacent_order_violations"]}')
            axes[i,2].plot(np.arange(3200),w.sum(1),lw=.7,color='#0072B2')
            axes[i,2].axvspan(r['k_true'],r['k_true']+320,color='#D8EDF3',zorder=0)
            axes[i,2].set(ylabel='Row sum',title=f'physical k={r["k_est"]}; true={r["k_true"]}')
        for ax,label in zip(axes[-1],['Pulse column','Pulse column','Received index']):ax.set_xlabel(label)
        fig.colorbar(image,ax=list(axes[:,0]),label='log10(max(W, 1e-8))',shrink=.7)
        fig.suptitle(f'Fixed first test seed 9999, SNR {snr} dB. Matrices retained losslessly; heatmaps are raster layers.',fontsize=10)
        save(fig,f'W_matrices_snr{snr}')
    # Small exact examples: PPM alone does not enforce radar structure.
    fig,axes=plt.subplots(1,3,figsize=(9,3),layout='constrained')
    for ax,rows,label in zip(axes,[[2,3,4],[0,3,6],[4,3,2]],['Legal window','Fragmented PPM','Permuted contiguous PPM']):
        w=np.zeros((7,3));w[rows,np.arange(3)]=1
        ax.pcolormesh(np.arange(4),np.arange(8),w,cmap='Blues',vmin=0,vmax=1,edgecolors='0.7',linewidth=.4)
        ax.set(xlabel='Pulse column',ylabel='Received row',title=label,xticks=[.5,1.5,2.5],xticklabels=[0,1,2])
    save(fig,'ppm_geometry_counterexamples')
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('saved',len(manifest),'research figure groups',flush=True)


if __name__=='__main__':main()
