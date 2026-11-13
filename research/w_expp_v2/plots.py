"""Actual-data figures, including every SNR's fixed-first-seed implicit W."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import OUT,P,data,sha,write_json


def main():
    folder=OUT/'figures';folder.mkdir(exist_ok=False);manifest={}
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
    def save(fig,name):
        fig.tight_layout()
        manifest[name]={}
        for ext in ['pdf','eps','png']:
            path=folder/f'{name}.{ext}';fig.savefig(path,bbox_inches='tight')
            manifest[name][ext]={'bytes':path.stat().st_size,'sha256':sha(path)}
        plt.close(fig)
    blind=json.loads((OUT/'blind_test/summary.json').read_text());snrs=P['snrs']
    for k in [1,8]:
        fig,axes=plt.subplots(1,3,figsize=(10.2,2.9))
        names=[(f'direct_K{k}','Direct'),(f'one_d_selected_K{k}','1D EXPP'),(f'structured_selected_K{k}','Structured W')]
        for axis,metric,label in zip(axes,['delay_mae','hit_rate_percent','modulation_accuracy_percent'],['Delay MAE (samples)','Exact-delay hit (%)','Modulation accuracy (%)']):
            for offset,(name,title) in enumerate(names):
                vals=[blind['per_snr'][str(s)][name]['metrics'][metric] for s in snrs]
                y=np.array([v['mean'] for v in vals]);ci=np.array([v['ci95'] for v in vals]).T
                axis.errorbar(np.array(snrs)+offset*.06,y,yerr=[np.maximum(0,y-ci[0]),np.maximum(0,ci[1]-y)],marker=['o','s','^'][offset],capsize=2,label=title,lw=1)
            axis.set(xlabel='SNR (dB)',ylabel=label,xticks=snrs);axis.grid(alpha=.25);axis.legend(frameon=False)
        fig.suptitle(f'Matched candidate budget K={k}; 200 fresh records per SNR',y=1.04)
        save(fig,f'blind_metrics_K{k}')
    window=json.loads((OUT/'window_test/summary.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.8))
    for ax,mode in zip(axes,['known','estimated']):
        for name,title in [('direct_K1','Direct'),('one_d_selected_K1','1D EXPP'),('structured_selected_K1','Structured W')]:
            alias=window['aliases'][name]
            ax.plot(snrs,[window[mode]['per_snr'][str(s)][alias]['metrics']['hit_rate_percent']['mean'] for s in snrs],marker='o',label=title)
        ax.set(title=f'{mode.capitalize()} modulation',xlabel='SNR (dB)',ylabel='Exact-delay hit (%)',xticks=snrs);ax.grid(alpha=.25);ax.legend(frameon=False)
    save(fig,'known_vs_estimated_window_location')
    d=np.arange(1,641);r=np.full(len(d),.5);p=1-np.minimum(d,320)/(2*320)
    fig,ax=plt.subplots(figsize=(5.2,2.7));ax.plot(d,r,label='r: half-mass mixture');ax.plot(d,p,label='h/M: half-mass mixture');ax.plot(d,2*r,label='2r',ls='--')
    ax.set(xlabel='Separation of the two starts (samples)',ylabel='Penalty',title='Equal concentration; different overlap');ax.grid(alpha=.25);ax.legend(frameon=False)
    save(fig,'penalty_overlap_geometry')
    matched=json.loads((OUT/'matched_penalty_comparisons.json').read_text())
    names=[n for n in blind['configs'] if n.startswith('structured') and matched['pooled'][n]['reference']!=n]
    fig,ax=plt.subplots(figsize=(8.3,max(3.,len(names)*.25)))
    y=np.arange(len(names));points=[matched['pooled'][n]['paired']['modulation_accuracy_percent'] for n in names]
    means=np.array([p['delta'] for p in points]);ci=np.array([p['ci95'] for p in points]).T
    ax.errorbar(means,y,xerr=[np.maximum(0,means-ci[0]),np.maximum(0,ci[1]-means)],fmt='o',capsize=2)
    ax.axvline(0,color='black',lw=.8);ax.set(yticks=y,yticklabels=names,xlabel='Accuracy difference vs matched 1D (percentage points)',title='All prespecified matched structured-penalty contrasts')
    ax.grid(axis='x',alpha=.2);save(fig,'matched_penalty_ablations')
    # Matrix creation is exclusively for a small, necessary visualization crop.
    # All receiver optimization and all saved iterates remain in u, never N*M.
    cases=data('test');first=[(i,c) for i,c in enumerate(cases) if c['seed']==P['test_seed_start']]
    with np.load(OUT/'blind_test/structured_selected_K8.iterates.npz') as z:all_u=z['u']
    rows=[json.loads(s) for s in (OUT/'blind_test/structured_selected_K8.jsonl').read_text().splitlines()]
    for i,c in first:
        u=all_u[i];m=len(c['x']);peak=int(u.argmax());n=len(c['y'])
        lo=max(0,peak-30);hi=min(n,peak+m+30);rr=np.arange(lo,hi)[:,None];cc=np.arange(m)[None,:]
        index=rr-cc;crop=np.zeros(index.shape);valid=(index>=0)&(index<len(u));crop[valid]=u[index[valid]]
        fig,axes=plt.subplots(1,2,figsize=(8.2,3.1),gridspec_kw={'width_ratios':[1.4,1]})
        axes[0].plot(u,lw=.8);axes[0].axvline(c['k_true'],color='black',ls='--',label='True start');axes[0].axvline(rows[i]['k_est'],color='tab:red',ls=':',label='After search')
        axes[0].set(xlabel='Legal window start',ylabel='u mass',title=f'SNR {c["snr"]} dB, fixed seed {c["seed"]}');axes[0].legend(frameon=False)
        im=axes[1].imshow(np.log10(np.maximum(crop,1e-10)),origin='lower',aspect='auto',extent=[-.5,m-.5,lo-.5,hi-.5],vmin=-10,vmax=0,interpolation='nearest',rasterized=True)
        axes[1].set(xlabel='Pulse column',ylabel='Received row',title='Implicit W(u), pre-search crop');fig.colorbar(im,ax=axes[1],label='log10 W (floor for display only)')
        save(fig,f'implicit_W_snr{c["snr"]}')
    bench=json.loads((OUT/'serial_benchmark/summary.json').read_text());primary=[f'{kind}_K{k}' if kind=='direct' else f'{kind}_selected_K{k}' for k in [1,8] for kind in ['direct','one_d','structured']]
    fig,ax=plt.subplots(figsize=(7.2,3.1));ii=np.arange(len(primary))
    for shift,key in [(-.25,'mean'),(0,'p50'),(.25,'p95')]:ax.bar(ii+shift,[1000*bench['pooled'][n]['runtime_seconds'][key] for n in primary],width=.25,label=key)
    ax.set(xticks=ii,xticklabels=['Direct K1','1D K1','W K1','Direct K8','1D K8','W K8'],ylabel='CPU time (ms)',title='Serial validation pilot, n=60; no stage logs');ax.legend(frameon=False);save(fig,'serial_primary_latency')
    write_json(folder/'manifest.json',dict(scope='All SNRs and fixed first seed, no success-case selection. Curves/text vector; only W heatmap layers rasterized. W arrays are small plotting crops, never receiver variables.',figures=manifest))
    print('figure groups',len(manifest))


if __name__=='__main__':main()
