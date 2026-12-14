"""Render the existing TAES figure positions with the fixed-clock results."""
import json
from pathlib import Path

import render_taes as style
import matplotlib.pyplot as plt
import numpy as np
from paper_data import ROOT, SNRS, LABELS, case, Q

PAPER = next(Path('manuscript').glob('*/pc_drlu_draft.tex')).parent
TABLE = PAPER/'tables'


def display_name(method):
    """Map the frozen record key to the manuscript name."""
    return 'SCML' if method == 'Clock' else method


def save(fig,name,*,bbox_inches=None):
    fig.savefig(PAPER/'figures/consolidated'/f'{name}.pdf',bbox_inches=bbox_inches,
                metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def read(name):
    return list(map(json.loads,(ROOT/f'{name}.jsonl').read_text().splitlines()))


def plot(name,x,series,xlabel='SNR (dB)',ylabel='Delay hit (%)',wide=False):
    fig,ax = style.comparison_panel(wide=wide,landscape=True)
    for i,(label,y) in enumerate(series.items()):
        style.trace(ax,i,x,y,label)
    ax.set(xlabel=xlabel,ylabel=ylabel,xticks=x)
    if '%' in ylabel:
        ax.set_ylim(0,105)
    style.inset_legend(ax,columns=2 if len(series)>3 else 1,fontsize=6.3)
    save(fig,name)


def table(name,caption,label,headers,lines,wide=False):
    env = 'table*' if wide else 'table'
    text = [r'\begin{'+env+'}[!t]',r'\centering\footnotesize',r'\caption{'+caption+'}',
            r'\label{tab:'+label+'}',r'\begin{tabular}{l'+'c'*(len(headers)-1)+'}',
            r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
    text.extend(' & '.join(row)+r' \\' for row in lines)
    text.extend([r'\bottomrule',r'\end{tabular}',r'\end{'+env+'}'])
    (TABLE/f'{name}.tex').write_text('\n'.join(text)+'\n')


def representative(row):
    c = case(row['seed'],row['snr'],True)
    data = dict(y=c['y'],x=c['x'],truth=c['m_true'],k_true=c['k0'],methods=LABELS,
                delays=[row['results'][k]['k'] for k in LABELS],
                sequences=[Q[path] for path in row['states']])
    # Fig. 1 is a standalone TikZ schematic, independent of the example record.
    # Run clock_example.py, then pdflatex receiver_overview.tex in figures/consolidated.
    panels = style.plot_validation(data,save,style.COLORS)
    labels = []
    for i,panel in enumerate(panels,1):
        method = panel['method']
        result = row['results'][method]
        assert result['peak']==panel['compression_peak']
        labels.append(rf"\subfloat[{display_name(method)}, $\widehat k={result['k']}$, peak at {result['peak']}, "
                      rf"{result['acc']:.2f}\% state accuracy.]"
                      rf"{{\includegraphics[width=.94\textwidth]{{consolidated/validation_receiver_{i}.pdf}}}}")
    (TABLE/'validation_panels.tex').write_text('\n\\par\n'.join(labels)+'\n')


def delay_and_compression(main, interval):
    panels = [('mae','performance_3','MAE (samples)'),
              ('level','compression_level_snr','True-onset level (dB)'),
              ('peak_hit','compression_peak_hit_snr','Compression peak hit (%)')]
    for metric,filename,ylabel in panels:
        fig,ax = plt.subplots(figsize=(2.65,2.15))
        fig.subplots_adjust(left=.193,right=.974,bottom=.195,top=.965)
        labels = LABELS if metric=='mae' else (*LABELS,'Bare')
        for i,label in enumerate(labels):
            values = []
            for snr in SNRS:
                subset = [r for r in main if r['snr']==snr]
                rows = [r['bare'] if label=='Bare' else r['results'][label] for r in subset]
                if metric=='mae':
                    values.append(interval([dict(seed=r['seed'],mae=v['mae'])
                                            for r,v in zip(subset,rows)],'mae'))
                elif metric=='level':
                    values.append(np.median([v['db'] for v in rows]))
                else:
                    values.append(100*np.mean([v['peak']==r['truth'] for v,r in zip(rows,subset)]))
            if metric=='mae':
                values,lo,hi = np.array(values).T
                ax.fill_between(SNRS,lo,hi,color=style.band_color(style.COLORS[i]),linewidth=0,zorder=0)
            style.trace(ax,i,SNRS,values,display_name(label))
        ax.set(xlabel='SNR (dB)',ylabel=ylabel,xticks=SNRS)
        ax.tick_params(pad=1.6)
        ax.yaxis.labelpad=1.8
        ax.xaxis.labelpad=1.8
        if metric=='peak_hit':
            ax.set_ylim(0,105)
        style.inset_legend(ax,columns=2,fontsize=6.7,upper=metric=="mae")
        save(fig,filename)


def performance(main, interval=style.interval, draws=2000):
    lines = []
    for method in LABELS:
        rows = [dict(seed=r['seed'],**r['results'][method]) for r in main]
        line = ['Proposed SCML' if method == 'Clock' else method]
        for metric in ('hit','mae','acc'):
            mean,low,high = np.array(interval(rows,metric))*(100 if metric=='hit' else 1)
            line.append(f'{mean:.2f} [{low:.2f}, {high:.2f}]')
        lines.append(line)
    seeds = len({r['seed'] for r in main})
    table('main_results',rf'Paired random-phase simulations, {seeds} seeds at seven SNRs. Brackets give pointwise 95\% intervals from {draws:,} seed-cluster bootstrap draws.',
          'main',['Receiver',r'Exact onset (\%)','MAE (samples)',r'State accuracy (\%)'],lines,True)
    for index,metric in enumerate(('acc','hit'),1):
        fig,ax = style.comparison_panel(wide=True)
        for i,label in enumerate(LABELS):
            vals = [interval([dict(seed=r['seed'],**r['results'][label]) for r in main
                                    if r['snr']==snr],metric) for snr in SNRS]
            y,lo,hi = np.array(vals).T*(100 if metric=='hit' else 1)
            ax.fill_between(SNRS,lo,hi,color=style.band_color(style.COLORS[i]),linewidth=0,zorder=0)
            style.trace(ax,i,SNRS,y,'Proposed SCML' if label == 'Clock' else label)
        ax.set(xlabel='SNR (dB)',ylabel=['State accuracy (%)','Delay hit (%)'][index-1],
               xticks=SNRS,ylim=(0,105))
        style.inset_legend(ax,columns=2,fontsize=6.2)
        save(fig,f'performance_{index}')
    delay_and_compression(main,interval)


def controls(main,rows,async_rows,groups,rate_seeds):
    snrs = SNRS[:3]
    def curve(key):
        return [100*np.mean([r[key]==r['truth'] for r in main if r['snr']==d]) for d in snrs]
    def async_curve(key):
        return [100*np.mean([r['results'][key]['hit'] for r in async_rows if r['snr']==d]) for d in snrs]
    plot('optimization_penalty',snrs,{'SCML':curve('clock'),'Renewal':curve('renewal')})
    plot('optimization_topK',snrs,{'P=4':curve('P4'),'P=16':curve('P16'),'P=64':curve('clock')})
    plot('optimization_radius',snrs,{'Unknown offset':async_curve('clock'),'Aligned':async_curve('aligned')})
    periods = [13,20,31]
    rates = [2,4,6,8]
    period_curves = {}
    rate_curves = {}
    for d in snrs:
        period_curves[f'{d} dB'] = [100*np.mean([r['results']['clock']['hit'] for r in async_rows
                                                if r['snr']==d and r['group']==p]) for p in periods]
        rate_curves[f'{d} dB'] = [100*np.mean([r['clock']==r['truth'] for r in rows
                                if r['snr']==d and r['fs']==f and r['seed'] in rate_seeds]) for f in rates]
    plot('efficiency_accuracy',periods,period_curves,'Samples per symbol',wide=True)
    plot('efficiency_coverage',rates,rate_curves,r'Sampling rate $f_s/B$',wide=True)
    lines = []
    for label,subset in zip(['Fixed','Irregular','Async. 13','Async. 20','Async. 31'],groups):
        lines.append([label,str(len(subset))]+[str(sum(r['results'][key]['hit'] for r in subset))
                     for key in ('potts','aligned','clock','renewal')])
    table('persistence_controls','Exact onset counts across three SNRs. The asynchronous rows give the symbol length in samples.',
          'persistence_controls',['Updates','N','Potts','Aligned','SCML','Renewal'],lines)
    lines = []
    per_snr = len(main)//len(SNRS)
    for d in snrs:
        subset = [r for r in main if r['snr']==d]
        hits = sum(r['clock']==r['truth'] for r in subset)
        covered = sum(r['covered'] for r in subset)
        lines.append([str(d),str(covered),str(hits),str(len(subset)-covered),str(covered-hits),str(sum(r['period']==20 for r in subset))])
    table('timing_diagnostics',f'Timing diagnostics, {per_snr} records per SNR. Out and In count misses outside and inside the shortlist. The last column counts correct period estimates.',
          'timing_diagnostics',['dB','Covered','Hits','Out','In',r'$\widehat D=20$'],lines)


if __name__=='__main__':
    rows = read('paper_data')
    main = [r for r in rows if r['fs']==4 and r['seed']!=3000000]
    assert len(main)==112
    with plt.rc_context(style.experiment_style(None)):
        performance(main)
        data = read('results')
        groups = [[r for r in data if r['group']==g] for g in ('fixed','irregular')]
        async_rows = [r for r in read('controls') if isinstance(r['group'],int)]
        groups.extend([[r for r in async_rows if r['group']==d] for d in (13,20,31)])
        controls(main,rows,async_rows,groups,range(6721000,6721008))
        representative(next(r for r in rows if r['seed']==3000000))
