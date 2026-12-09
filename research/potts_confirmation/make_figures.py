import json, numpy as np, collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
# --- report style per matlab-simulation-output-format skill ---
plt.rcParams.update({
 'font.family':'Times New Roman','font.size':10,'mathtext.fontset':'stix',
 'axes.grid':True,'grid.alpha':0.3,'grid.linewidth':0.5,
 'axes.linewidth':0.65,'axes.spines.top':True,'axes.spines.right':True,  # Box on
 'lines.linewidth':1.1,'lines.markersize':3.5,
 'xtick.direction':'in','ytick.direction':'in',
 'legend.frameon':False,'figure.facecolor':'white','axes.facecolor':'white',
})
def panel_labels(fig, axes, labels):
    fig.subplots_adjust(bottom=0.26)
    for a,lab in zip(axes,labels):
        bb=a.get_position()
        fig.text((bb.x0+bb.x1)/2, 0.02, lab, ha='center', va='bottom', fontsize=10)
ROOT=Path('.'); RES=ROOT/'results'/'potts_confirmation'
FIG=ROOT/'manuscript'/'Blind Synchronization and Two-Bit Demodulation of RIS-Assisted Ambient Backscatter LFM Signals via Physics-Guided Candidate Search'/'figures'
FIG.mkdir(exist_ok=True)
summ=json.load(open(RES/'summary.json')); recs=[json.loads(l) for l in open(RES/'records.jsonl')]
SNRS=[-6,-4,-2,0,2,4,6]
COL={'prop':'#d62728','full':'#7f7f7f','expp':'#1f77b4','tv':'#2ca02c','stci_dp':'#ff7f0e','mf':'#9467bd'}
LAB={'prop':'Proposed','full':'Full-delay ref.','expp':'Extreme-point','tv':'Quadratic DP','stci_dp':'STCI+single DP','mf':'Matched filter'}
def series(blk,method,gain='random_phase',fs=4,hold=20,key='acc'):
    return np.array([([r for r in summ if r['block']==blk and r['method']==method and r['gain']==gain and r['snr']==s and r['fs']==fs and r['hold']==hold]+[{'x':np.nan}])[0].get(key,np.nan) for s in SNRS])
def cis(blk,method,key,gain='random_phase'):
    lo=[];hi=[]
    for s in SNRS:
        x=[r for r in summ if r['block']==blk and r['method']==method and r['gain']==gain and r['snr']==s][0]
        c=x.get(key+'_ci',[x.get(key,0),x.get(key,0)]);lo.append(c[0]);hi.append(c[1])
    return np.array(lo),np.array(hi)
def save(fig,name):
    fig.savefig(FIG/name, bbox_inches='tight'); plt.close(fig)

fig,ax=plt.subplots(1,2,figsize=(7.0,2.8))
for m in ['prop','expp','tv','stci_dp','full']:
    for j,key in enumerate(['acc','hit']):
        y=series('main',m,key=key)*(100 if key=='hit' else 1)
        lo,hi=cis('main',m,key)
        if key=='hit': lo,hi=lo*100,hi*100
        ax[j].plot(SNRS,y,'-o',color=COL[m],label=LAB[m])
        ax[j].fill_between(SNRS,lo,hi,color=COL[m],alpha=0.12)
ax[0].set_ylabel('Symbol accuracy (%)');ax[1].set_ylabel('Exact-delay hit (%)')
for a in ax: a.set_xlabel('SNR (dB)');a.set_xticks(SNRS)
ax[1].legend(fontsize=8,loc='lower right')
fig.tight_layout();panel_labels(fig,ax,['(a)','(b)']);save(fig,'performance.pdf')

fig,ax=plt.subplots(figsize=(3.4,2.7))
for m in ['prop','expp','tv','stci_dp']:
    ax.plot(SNRS,series('main',m,key='mae'),'-o',color=COL[m],label=LAB[m])
ax.set_xlabel('SNR (dB)');ax.set_ylabel('Delay MAE (samples)');ax.set_xticks(SNRS);ax.legend(fontsize=8)
fig.tight_layout();save(fig,'delay_mae.pdf')

fig,ax=plt.subplots(figsize=(3.4,2.7))
for m,lab in [('prop','Profiled (proposed)'),('fix43','Fixed beta oracle'),('tv','Quadratic')]:
    blk='main' if m!='fix43' else 'abl_prior'
    y=[([r for r in summ if r['block']==blk and r['method']==m and r['snr']==s and r['gain']=='random_phase']+[{ 'acc':np.nan}])[0]['acc'] for s in [-6,-4,-2]]
    ax.plot([-6,-4,-2],y,'-o',label=lab)
ax.set_xlabel('SNR (dB)');ax.set_ylabel('Accuracy (%)');ax.set_xticks([-6,-4,-2]);ax.legend(fontsize=8)
fig.tight_layout();save(fig,'ablation_prior.pdf')

fig,ax=plt.subplots(1,2,figsize=(7.0,2.8))
for m,lab in [('prop','Proposed'),('fix43','Fixed-beta oracle'),('expp','Extreme-point')]:
    y=[[r for r in summ if r['block']=='invar' and r['method']==m and r['hold']==h and r['fs']==4 and r['snr']==-2][0]['acc'] for h in [10,20,40]]
    ax[0].plot([10,20,40],y,'-o',ms=4,label=lab)
ax[0].set_xlabel('Dwell (samples, fs=4B)');ax[0].set_ylabel('Accuracy (%) at -2 dB');ax[0].set_xticks([10,20,40]);ax[0].legend(fontsize=8)
for m,lab in [('prop','Proposed'),('expp','Extreme-point')]:
    y=[]
    for fs in [2,4,8]:
        x=[r for r in summ if r['block']=='invar' and r['method']==m and r['fs']==fs and r['snr']==-2]
        y.append(x[0]['acc'] if x else np.nan)
    ax[1].plot([2,4,8],y,'-o',ms=4,label=lab)
ax[1].set_xlabel('Sampling rate (xB), dwell 0.5 us');ax[1].set_ylabel('Accuracy (%) at -2 dB');ax[1].set_xticks([2,4,8]);ax[1].legend(fontsize=8)
fig.tight_layout();panel_labels(fig,ax,['(a)','(b)']);save(fig,'invariance.pdf')

fig,ax=plt.subplots(figsize=(3.4,2.7))
main=[r for r in recs if r['block']=='main' and r['gain']=='random_phase']
for m in ['prop','expp','tv','stci_dp','full']:
    rs=[r for r in main if r['method']==m]
    ax.scatter(np.mean([r['time_ms'] for r in rs]),np.mean([r['acc'] for r in rs]),color=COL[m],s=40,label=LAB[m],zorder=3)
ax.set_xscale('log');ax.set_xlabel('Mean runtime (ms, log)');ax.set_ylabel('Pooled accuracy (%)');ax.legend(fontsize=8)
fig.tight_layout();save(fig,'efficiency.pdf')
print('style figures written')
