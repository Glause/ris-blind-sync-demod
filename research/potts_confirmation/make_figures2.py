import json, sys, numpy as np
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
ROOT=Path('.'); sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'sandbox'/'dev'))
from common import case, best_phase_acc, solve_joint, TAES_FINAL_PRESET, build_sliding_matrix
from adaptive import rx
FIG=ROOT/'manuscript'/'Blind Synchronization and Two-Bit Demodulation of RIS-Assisted Ambient Backscatter LFM Signals via Physics-Guided Candidate Search'/'figures'
recs=[json.loads(l) for l in open(ROOT/'results'/'potts_confirmation'/'records.jsonl')]
# find -4dB rp seed: prop hit, expp miss
by={}
for r in recs:
    if r['block']=='main' and r['gain']=='random_phase' and r['snr']==-4:
        by.setdefault(r['seed'],{})[r['method']]=r
seed=None
for s,d in by.items():
    if d.get('prop',{}).get('hit') and not d.get('expp',{}).get('hit'): seed=s;break
c=case(seed,-4,True,1e6); y,x,k0,mt=c['y'],c['x'],c['k0'],c['m_true']; M=len(x)
kp,mp=rx(y,x,adaptive=True)
re=solve_joint(y,x,**TAES_FINAL_PRESET); ke,me=re['k_est'],re['m_est_hard']
Y=build_sliding_matrix(y,M)
def pc(m):
    t=x*m; return np.abs(Y.conj().T@t)/np.linalg.norm(t)
off=np.arange(-40,41)
fig,ax=plt.subplots(1,2,figsize=(7.0,2.7))
for m,k,lab,col in [(mp,kp,'Proposed','#d62728'),(me,ke,'Extreme-point','#1f77b4'),(np.ones(M),int(np.argmax(np.abs(Y.conj().T@x))),'Matched filter','#9467bd')]:
    cc=pc(m); ax[0].plot(off,cc[k0+off]/cc.max(),color=col,label=lab,lw=1)
ax[0].axvline(0,color='k',ls='--',lw=0.8); ax[0].set_xlabel('Delay offset from $k_0$ (samples)');ax[0].set_ylabel('Normalized compression');ax[0].legend(fontsize=7);
# recovered phase sequence
acc,mp_al=best_phase_acc(mp,mt)
ang_t=np.angle(mt); ang_p=np.angle(mp_al)
ax[1].step(np.arange(M),ang_t,where='mid',color='k',lw=1,label='True')
ax[1].step(np.arange(M),ang_p,where='mid',color='#d62728',lw=0.8,alpha=0.8,label='Proposed')
ax[1].set_xlabel('Sample index');ax[1].set_ylabel('Phase (rad)');ax[1].set_yticks([-np.pi,-np.pi/2,0,np.pi/2,np.pi]);ax[1].set_yticklabels(['$-\\pi$','$-\\pi/2$','0','$\\pi/2$','$\\pi$']);ax[1].legend(fontsize=7);ax[1].set_title(f'(b) accuracy {acc:.1f}%')
fig.tight_layout();panel_labels(fig,ax,['(a)','(b)']);fig.savefig(FIG/'single_record.pdf',bbox_inches='tight');plt.close(fig)
print('single_record seed',seed,'prop hit',kp==k0,'expp hit',ke==k0,'acc',acc)

# receiver overview block diagram
fig,ax=plt.subplots(figsize=(7.0,1.8)); ax.set_xlim(0,10);ax.set_ylim(0,2);ax.axis('off')
boxes=[(0.2,'Record y'),(1.9,'STCI prescreen\ntop-P delays'),(4.0,'Exact DP fit\nprofiled reg.\n+ LS gain'),(6.2,'Rank by J\n(discrete)'),(8.2,'Local +/-H\nrecheck')]
for x0,txt in boxes:
    ax.add_patch(plt.Rectangle((x0,0.5),1.5,1.0,fill=True,facecolor='#eef3f8',edgecolor='#1f77b4',lw=1))
    ax.text(x0+0.75,1.0,txt,ha='center',va='center',fontsize=7.5)
for x0 in [1.7,3.8,5.9,7.9]:
    ax.annotate('',xy=(x0+0.2,1.0),xytext=(x0,1.0),arrowprops=dict(arrowstyle='->',color='#333'))
ax.text(9.85,1.0,'(k_hat, m_hat)',ha='center',va='center',fontsize=8)
ax.annotate('',xy=(9.7,1.0),xytext=(9.5,1.0),arrowprops=dict(arrowstyle='->',color='#333'))
fig.tight_layout();fig.savefig(FIG/'receiver_overview.pdf',bbox_inches='tight');plt.close(fig)
print('overview written')

