import json, numpy as np, collections
from pathlib import Path
ROOT=Path('.')
RES=ROOT/'results'/'potts_confirmation'
TBL=ROOT/'manuscript'/'Blind Synchronization and Two-Bit Demodulation of RIS-Assisted Ambient Backscatter LFM Signals via Physics-Guided Candidate Search'/'tables'
recs=[json.loads(l) for l in open(RES/'records.jsonl')]
summ=json.load(open(RES/'summary.json'))
rng=np.random.default_rng(7)
def ci(vals_by_seed):
    seeds=sorted(vals_by_seed); v=np.array([vals_by_seed[s] for s in seeds],float); n=len(seeds)
    idx=rng.integers(0,n,size=(2000,n)); bs=v[idx].mean(1)
    return v.mean(), np.percentile(bs,2.5), np.percentile(bs,97.5)
def fmt(x,lo,hi,pct=True):
    m=100 if pct else 1
    return f"{x*m:.2f} [{lo*m:.2f}, {hi*m:.2f}]"

# ---- main pooled table (random phase) ----
main=[r for r in recs if r['block']=='main' and r['gain']=='random_phase']
methods=['mf','stci_dp','tv','expp','prop','full']
names={'mf':'Matched filter','stci_dp':'STCI + single-window DP','tv':'Quadratic-penalty DP (TV-DP)',
       'expp':'Extreme-point pursuit \\cite{liu2024exppI}','prop':'Proposed (profiled regularizer)','full':'Full-delay reference'}
lines=[r'\begin{table*}[!t]',r'\centering',
 r'\caption{Confirmation cohort, random-phase gain (200 fresh seeds $\times$ 7 SNRs, 1400 records per method). Accuracy is rotation-aligned symbol accuracy; hit is exact-delay recovery; MAE in samples; time is mean per-record runtime under identical parallel load. Brackets are 95\% cluster-bootstrap intervals. The proposed receiver matches the full-delay reference at every SNR (Fig.~\ref{fig:performance}) while running $\sim$17$\times$ faster.}',
 r'\label{tab:main}',r'\begin{tabular}{lcccc}',r'\toprule',
 r'Method & Acc.\ (\%) & Hit (\%) & MAE & Time (ms) \\',r'\midrule']
macro={}
for m in methods:
    rs=[r for r in main if r['method']==m]
    hit={r['seed']:float(r['hit']) for r in rs}; mae={r['seed']:float(r['mae']) for r in rs}
    h,hlo,hhi=ci(hit); ma,malo,mahi=ci(mae)
    tm=np.mean([r['time_ms'] for r in rs])
    if m=='mf':
        accs='---'
    else:
        ac={r['seed']:float(r['acc']) for r in rs}; a,alo,ahi=ci(ac); accs=fmt(a,alo,ahi)
    bold = (m=='prop')
    row=f"{names[m]} & {accs} & {fmt(h,hlo,hhi)} & {fmt(ma,malo,mahi,False)} & {tm:.0f} \\\\"
    lines.append(row)
    if m=='prop': macro['TimeProp']=f"{tm:.0f}"
    if m=='full': macro['TimeFull']=f"{tm:.0f}"
lines+= [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
(TBL/'main_results.tex').write_text("\n".join(lines),encoding='utf-8')

# per-SNR macro for abstract (prop)
for snr,tag in [(-4,'Four'),(-2,'Two')]:
    r=[x for x in summ if x['block']=='main' and x['gain']=='random_phase' and x['snr']==snr and x['method']=='prop'][0]
    macro['HitProp'+tag]=f"{100*r['hit']:.1f}"; macro['AccProp'+tag]=f"{r['acc']:.1f}"

# ---- abl_prior (per SNR, acc) ----
def get(blk,method,snr,fs=4,hold=20):
    for x in summ:
        if x['block']==blk and x['method']==method and x['snr']==snr and x['fs']==fs and x['hold']==hold: return x
    return None
lp=[r'\begin{table}[!t]',r'\centering',r'\caption{Regularizer ablation under the identical candidate search (accuracy \%, random phase). The fixed-$\beta$ row is an oracle reference that is told the dwell; the proposed regularizer is not.}',r'\label{tab:abl_prior}',r'\begin{tabular}{lccc}',r'\toprule',r'Regularizer & $-6$\,dB & $-4$\,dB & $-2$\,dB \\',r'\midrule']
for meth,lab in [('fix43','Fixed $\\beta=4.3$ (oracle)'),('prop','Profiled adaptive (proposed)'),('tv','Quadratic ($\\alpha=6$)')]:
    cells=[]
    for snr in [-6,-4,-2]:
        x=get('abl_prior',meth,snr) if meth=='fix43' else get('main',meth,snr)
        cells.append(f"{x['acc']:.1f}")
    lp.append(f"{lab} & "+" & ".join(cells)+r" \\")
lp+=[r'\bottomrule',r'\end{tabular}',r'\end{table}']
(TBL/'abl_prior.tex').write_text("\n".join(lp),encoding='utf-8')

# ---- abl_align ----
la=[r'\begin{table}[!t]',r'\centering',r'\caption{Demodulation accuracy (\%) at the known true delay, isolating the inner solver and regularizer from search (random phase).}',r'\label{tab:abl_align}',r'\begin{tabular}{lcccc}',r'\toprule',r'Inner solver & $-6$\,dB & $-4$\,dB & $-2$\,dB & $0$\,dB \\',r'\midrule']
for meth,lab in [('align_expp','Extreme-point pursuit'),('align_tv','Quadratic-penalty DP'),('align_prop','Potts DP (proposed)'),('align_hmm_fix','Marginal/MPM (fixed $p$)'),('align_hmm_bw','Marginal/MPM (adaptive)')]:
    cells=[f"{get('abl_align',meth,snr)['acc']:.1f}" for snr in [-6,-4,-2,0]]
    la.append(f"{lab} & "+" & ".join(cells)+r" \\")
la+=[r'\bottomrule',r'\end{tabular}',r'\end{table}']
(TBL/'abl_align.tex').write_text("\n".join(la),encoding='utf-8')

# ---- abl_search ----
ls=[r'\begin{table}[!t]',r'\centering',r'\caption{Search ablation (accuracy \%, random phase): prescreen size $P$ and recheck radius $H$.}',r'\label{tab:abl_search}',r'\begin{tabular}{lcc}',r'\toprule',r'Configuration & $-4$\,dB & $-2$\,dB \\',r'\midrule']
for meth,lab in [('P1H2','$P=1$, $H=2$'),('P16H2','$P=16$, $H=2$'),('P64H0','$P=64$, $H=0$'),('prop','$P=64$, $H=2$ (proposed)'),('P256H2','$P=256$, $H=2$')]:
    cells=[]
    for snr in [-4,-2]:
        x=get('abl_search',meth,snr) if meth!='prop' else get('main','prop',snr)
        cells.append(f"{x['acc']:.1f}")
    ls.append(f"{lab} & "+" & ".join(cells)+r" \\")
ls+=[r'\bottomrule',r'\end{tabular}',r'\end{table}']
(TBL/'abl_search.tex').write_text("\n".join(ls),encoding='utf-8')

# ---- invariance ----
li=[r'\begin{table*}[!t]',r'\centering',r'\caption{Holding-time and sampling-rate invariance (accuracy \%, random phase; receiver frozen, no dwell/rate input). Top: dwell in samples at $f_s=4B$. Bottom: physical dwell $0.5$\,$\mu$s across sampling rates. The fixed-$\beta$ oracle is told the dwell; the proposed regularizer estimates it from data.}',r'\label{tab:invar}',r'\begin{tabular}{llcccc}',r'\toprule',r'Setting & Method & $-6$\,dB & $-4$\,dB & $-2$\,dB & $0$\,dB \\',r'\midrule']
for hold in [10,20,40]:
    for meth,lab in [('expp','EXPP'),('fix43','fixed-$\\beta$ oracle'),('prop','proposed')]:
        cells=[f"{get('invar',meth,snr,4,hold)['acc']:.1f}" for snr in [-6,-4,-2,0]]
        li.append(f"dwell {hold} & {lab} & "+" & ".join(cells)+r" \\")
for fs in [2,4,8]:
    D=round(0.5e-6*fs*10e6)
    for meth,lab in [('expp','EXPP'),('prop','proposed')]:
        x=[get('invar',meth,snr,fs,40) for snr in [-6,-4,-2,0]]
        if all(x):
            cells=[f"{v['acc']:.1f}" for v in x]
            li.append(f"$f_s={fs}B$ & {lab} & "+" & ".join(cells)+r" \\")
li+=[r'\bottomrule',r'\end{tabular}',r'\end{table*}']
(TBL/'invariance.tex').write_text("\n".join(li),encoding='utf-8')

# ---- hmm extension ----
lh=[r'\begin{table}[!t]',r'\centering',r'\caption{MAP-sequence receiver vs.\ marginal-likelihood/MPM extension (accuracy \%, random phase). The marginal receiver selects the delay by summing over sequences.}',r'\label{tab:hmm}',r'\begin{tabular}{lccc}',r'\toprule',r'Receiver & $-6$\,dB & $-4$\,dB & $-2$\,dB \\',r'\midrule']
for meth,lab,blk in [('prop','Proposed MAP/DP','main'),('hmm_fix','Marginal, fixed $p$','hmm'),('hmm_bw','Marginal, Baum--Welch','hmm')]:
    cells=[f"{get(blk,meth,snr)['acc']:.1f}" for snr in [-6,-4,-2]]
    lh.append(f"{lab} & "+" & ".join(cells)+r" \\")
lh+=[r'\bottomrule',r'\end{tabular}',r'\end{table}']
(TBL/'hmm_extension.tex').write_text("\n".join(lh),encoding='utf-8')

json.dump(macro,open(RES/'macros.json','w'),indent=1)
print("tables written; macros=",macro)

