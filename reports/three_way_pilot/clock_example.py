"""Signal diagnostics below the Fig. 1 receiver, using the Fig. 5 record."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from methods import logmean
from pilot import case, noise_var, Q, pulse_compress, shortlist
from ris_blind_sync.experiments.plotting import experiment_style


def profiles():
    records = Path(__file__).with_name('paper_data.jsonl').read_text().splitlines()
    row = next(r for r in map(json.loads, records) if r['seed'] == 3000000)
    c = case(row['seed'],row['snr'],True)
    x, y, t = c['x'], c['y'], c['k0']
    starts = np.sort(shortlist(y,x,1))
    z = y[starts[:,None]+np.arange(len(x))]*x.conj()/np.sqrt(noise_var(y))
    k = row['results']['Potts']['k']
    path = Q[row['states'][1]]
    amplitude = abs(np.mean(z[starts==k]*path.conj()))
    grid = amplitude*np.exp(1j*np.arange(8)*np.pi/16)
    prefix = np.pad(z.cumsum(axis=1),((0,0),(1,0)))
    scores = []
    for d in range(8,49):
        by_offset = []
        for r in range(d):
            bounds = np.unique(np.r_[0,np.arange(r,len(x),d),len(x)])
            u = np.diff(prefix[:,bounds],axis=1)[:,:,None]*grid.conj()
            evidence = np.log((np.cosh(2*u.real)+np.cosh(2*u.imag))/2)
            by_offset.append(evidence.sum(axis=1))
        scores.append(logmean(logmean(np.stack(by_offset),0),1))
    scores = np.stack(scores)
    ranking = logmean(scores,0)
    bare = pulse_compress(y,x)
    assert int(bare.argmax()) == row['bare']['peak']
    assert starts[ranking.argmax()] == row['clock'] == t
    assert scores[:,ranking.argmax()].argmax()+8 == row['period']
    local = abs(starts-t)<=16
    assert np.array_equal(starts[local]-t,np.arange(-16,17))
    return bare[starts[local]]/bare.max(),scores[:,local],ranking[local]


def plot():
    bare,grid,ranking = profiles()
    lag = np.arange(-16,17)
    ink,orange,blue = '#1c364d','#b3491d','#006e75'
    fig = plt.figure(figsize=(7.35,1.61))
    axes = [fig.add_axes([l,.245,w,.58]) for l,w in ((.044,.242),(.363,.235),(.749,.242))]
    left,mid,right = axes
    for ax,title in zip(axes,['(a)  Bare matched filter','(b)  Evidence by period','(c)  Marginal delay score']):
        ax.set(xlim=(-16.5,16.5),xticks=[-16,-8,0,8,16],xlabel=r'Delay offset $k-k_0$ (samples)')
        ax.set_title(title,fontsize=9.6,fontweight='bold',pad=5,color=ink)
        ax.tick_params(top=False,right=False,direction='out',length=2.5,pad=2)
        ax.grid(False)
        ax.xaxis.labelpad=1.5
    for ax,values,color in [(left,bare,orange),(right,ranking-ranking.max(),blue)]:
        ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',linestyle='-',color='#dce3e7',lw=.45)
        ax.axvline(0,color=ink,ls=':',lw=.8)
        ax.plot(lag,values,color=color,lw=1.15)
        peak=values.argmax()
        ax.plot(lag[peak],values[peak],marker='o',ms=4,color=color)
        ax.annotate(f'${lag[peak]}$',(lag[peak],values[peak]),xytext=(7,1),textcoords='offset points',
                    color=color,va='center',fontsize=9)
    left.set(ylim=(0,1.12),yticks=[0,.5,1])
    right.set(ylim=(-45,5),yticks=[-40,-20,0])
    palette = LinearSegmentedColormap.from_list('evidence',
                ['#f3f6f8','#b2d3dc','#5ca4b2','#126677','#0e3448'])
    im = mid.imshow(grid-grid.max(),origin='lower',aspect='auto',extent=(-16.5,16.5,7.5,48.5),
                    cmap=palette,vmin=-60,vmax=0,interpolation='nearest')
    mid.set(yticks=[8,20,32,48],ylabel=r'$D$')
    mid.yaxis.label.set_rotation(0)
    mid.yaxis.labelpad=6
    d,k = np.unravel_index(grid.argmax(),grid.shape)
    mid.scatter([lag[k]],[d+8],marker='o',s=42,facecolor='none',edgecolor=orange,linewidth=1)
    cb = fig.colorbar(im,cax=fig.add_axes([.611,.245,.009,.58]),ticks=[-60,-40,-20,0])
    cb.ax.tick_params(labelsize=7.5,length=2,pad=2,direction='out')
    folder = next(Path('manuscript').glob('*/figures/consolidated'))
    fig.savefig(folder/'clock_example.pdf',dpi=400,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__ == '__main__':
    with plt.rc_context(experiment_style(None)):
        plot()
