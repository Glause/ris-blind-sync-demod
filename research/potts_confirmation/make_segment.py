import json, numpy as np, collections
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({
 'font.family':'Times New Roman','font.size':10,'mathtext.fontset':'stix',
 'axes.grid':True,'grid.alpha':0.3,'grid.linewidth':0.5,
 'axes.linewidth':0.65,'axes.spines.top':True,'axes.spines.right':True,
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
TBL=ROOT/'manuscript'/'Blind Synchronization and Two-Bit Demodulation of RIS-Assisted Ambient Backscatter LFM Signals via Physics-Guided Candidate Search'/'tables'
rows=json.load(open(RES/'segment_sweep.json'))
g=collections.defaultdict(list)
for r in rows: g[(r['mode'],r['D'],r['fs'],r['snr'],r['method'])].append(r)
def acc(mode,D,fs,snr,m): 
    v=g[(mode,D,fs,snr,m)]; return np.mean([r['acc'] for r in v])
Ds=[8,10,16,20,32,40,64]
fig,ax=plt.subplots(1,2,figsize=(7.0,2.7))
for snr,col in [(-4,'#d62728'),(-2,'#1f77b4'),(0,'#2ca02c')]:
    ax[0].plot(Ds,[acc('dwell',D,4,snr,'prop') for D in Ds],'-o',ms=3,color=col,label=f'Proposed {snr:+d} dB')
    ax[0].plot(Ds,[acc('dwell',D,4,snr,'expp') for D in Ds],'--s',ms=3,color=col,alpha=0.5,label=f'EXPP {snr:+d} dB')
ax[0].set_xlabel('Samples per segment $D$ ($f_s=4B$)');ax[0].set_ylabel('Accuracy (%)');ax[0].set_xscale('log');ax[0].set_xticks(Ds);ax[0].set_xticklabels([str(d) for d in Ds]);ax[0].set_xticks([],minor=True);ax[0].legend(fontsize=6,ncol=2);
fss=[2,4,8]
for snr,col in [(-4,'#d62728'),(-2,'#1f77b4'),(0,'#2ca02c')]:
    ax[1].plot(fss,[acc('fs',round(0.5e-6*f*10e6),f,snr,'prop') for f in fss],'-o',ms=4,color=col,label=f'Proposed {snr:+d} dB')
    ax[1].plot(fss,[acc('fs',round(0.5e-6*f*10e6),f,snr,'expp') for f in fss],'--s',ms=4,color=col,alpha=0.5,label=f'EXPP {snr:+d} dB')
ax[1].set_xlabel('Sampling rate ($\\times B$), dwell $0.5\\,\\mu$s');ax[1].set_ylabel('Accuracy (%)');ax[1].set_xticks(fss);ax[1].legend(fontsize=6,ncol=2);
fig.tight_layout();panel_labels(fig,ax,['(a) dwell time varied','(b) sampling rate varied']);fig.savefig(FIG/'segment_sweep.pdf',bbox_inches='tight');plt.close(fig)
# table
L=[r'\begin{table}[!t]',r'\centering',r'\caption{Samples-per-segment sweep (accuracy \%, random phase, 100 fresh seeds). Top: dwell time varied at $f_s=4B$. Bottom: sampling rate varied at fixed physical dwell $0.5$\,$\mu$s. Receiver frozen; no $D$ or $f_s$ input.}',r'\label{tab:segment}',r'\begin{tabular}{lcccc}',r'\toprule',r'Setting & Method & $-4$\,dB & $-2$\,dB & $0$\,dB \\',r'\midrule']
for D in [8,16,32,64]:
    for m,lab in [('expp','EXPP'),('prop','Proposed')]:
        L.append(f"$D={D}$ & {lab} & "+" & ".join(f"{acc('dwell',D,4,s,m):.1f}" for s in [-4,-2,0])+r" \\")
for f in [2,8]:
    D=round(0.5e-6*f*10e6)
    for m,lab in [('expp','EXPP'),('prop','Proposed')]:
        L.append(f"$f_s={f}B$ & {lab} & "+" & ".join(f"{acc('fs',D,f,s,m):.1f}" for s in [-4,-2,0])+r" \\")
L+=[r'\bottomrule',r'\end{tabular}',r'\end{table}']
(TBL/'segment_sweep.tex').write_text("\n".join(L),encoding='utf-8')
print('segment figure + table written')
