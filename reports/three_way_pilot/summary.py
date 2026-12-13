"""Paired metrics with seed-cluster intervals. Run after evaluate.py and controls.py."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
records = list(map(json.loads,(HERE/'results.jsonl').read_text().splitlines()))
controls = list(map(json.loads,(HERE/'controls.jsonl').read_text().splitlines()))
assert len(records)==120 and len(controls)==192
for r,c in zip(records,controls):
    assert all(r[k]==c[k] for k in ('group','seed','snr','truth','covered'))
    assert r['results']['potts']==c['results']['potts']
    r['results']['markov'] = c['results']['markov']
records.extend(controls[len(records):])
summary = {}
for group in ('dev','fixed','irregular',13,20,31):
    rows = [r for r in records if r['group']==group]
    seeds = sorted(set(r['seed'] for r in rows))
    assert [(r['seed'],r['snr']) for r in rows]==[(s,d) for s in seeds for d in (-6,-4,-2)]
    idx = np.random.default_rng(20261214).integers(len(seeds),size=(5000,len(seeds)))
    methods = {}
    base = np.array([r['results']['potts']['hit'] for r in rows])
    for name in rows[0]['results']:
        data = [r['results'][name] for r in rows]
        hit = np.array([d['hit'] for d in data])
        diff = (hit.astype(float)-base).reshape(-1,3).mean(axis=1)
        ci = np.percentile(100*diff[idx].mean(axis=1),[2.5,97.5])
        methods[name] = dict(hits=int(hit.sum()),by_snr=hit.reshape(-1,3).sum(axis=0).tolist(),
                             rescued=int((hit&~base).sum()),lost=int((base&~hit).sum()),
                             delta_pp_ci=ci.round(2).tolist(),mae=float(np.mean([d['error'] for d in data])),
                             phase_pct=float(np.mean([d['accuracy'] for d in data])))
    summary[str(group)] = dict(n=len(rows),covered=sum(r['covered'] for r in rows),
                               period_matches=sum(r['period']==(group if isinstance(group,int) else 20)
                                                  for r in rows),methods=methods)
(HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

names = ['potts','cv1','cv4','pslr','islr','shape32','shape_all','markov','clock','aligned','renewal','mixture']
labels = ['Potts','CV · 1','CV · 4','PSLR','ISLR','局部波形','完整波形','Markov 求和','未知周期','首段对齐','可变段长','双模型混合']
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11})
fig,axes = plt.subplots(1,2,figsize=(10,5.8),layout='constrained')
for ax,group,title in zip(axes,['fixed','irregular'],['固定周期','不规则更新']):
    vals = [summary[group]['methods'][n]['hits'] for n in names]
    colors = ['#345373']+['#8497ad']*6+['#bd7140']+['#087d73']*4
    bars = ax.barh(labels,vals,color=colors,height=.67)
    ax.bar_label(bars,padding=4)
    ax.axvline(vals[0],ls=':',color='#345373')
    ax.invert_yaxis()
    ax.set(title=title,xlim=(0,53),xlabel='精确命中数（共 48 条）')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
fig.suptitle('同一批 16 个新种子，三个低信噪比条件',fontsize=15)
fig.savefig(HERE/'comparison.png',dpi=160)
