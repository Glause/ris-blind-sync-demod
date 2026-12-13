"""Plot all template peaks and the pulse-compression surface for the first seed."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from windows import inputs, TASKS
from pilot import Q, build_sliding_matrix

OUT = Path(__file__).parent
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titlelocation':'left','axes.titleweight':'bold'})
seed = TASKS[0][0]
fig, axes = plt.subplots(3,2,figsize=(12,8.6),width_ratios=[1.2,1],layout='constrained')
for (left,right), snr in zip(axes,(-6,-4,-2)):
    d = np.load(OUT/f'{seed}_{snr}.npz')
    t = int(d['truth'])
    peaks = d['potts_peak']
    k = int(peaks.argmax())
    for ax in (left,right):
        ax.plot(peaks,color='#29539b',lw=1.1)
        ax.axvline(t,color='#008065',ls='--',lw=1.1)
        ax.scatter(t,peaks[t],s=80,facecolors='none',edgecolors='#008065',lw=2,zorder=4)
        ax.scatter(k,peaks[k],s=35,color='#d64b19',zorder=5)
        ax.grid(axis='y',alpha=.22)
    left.set(xlim=(0,len(peaks)-1),ylabel='全记录脉压峰值')
    left.set_title(f'{snr} dB    ·    全部 2,881 个候选起点')
    right.set(xlim=(t-35,t+35))
    right.set_title(f'真实起点 {t}     最大峰模板起点 {k}     真窗排名 {1+sum(peaks>peaks[t])}')
for ax in axes[-1]:
    ax.set_xlabel('模板的拟合起点 k（采样点）')
fig.get_layout_engine().set(wspace=.08)
fig.suptitle('每个时延独立恢复 Potts 序列后，重建模板并在整条记录上取峰值',fontsize=16)
fig.savefig(OUT/'scan.png',dpi=160)
plt.close(fig)

c,_ = inputs(seed,-6)
d = np.load(OUT/f'{seed}_-6.npz')
t = c['k0']
k = int(d['potts_peak'].argmax())
r = int(d['value'].argmax())
idx = np.arange(t-25,t+26)
templates = c['x']*Q[d['potts_states'][idx]]
surface = abs(templates.conj() @ build_sliding_matrix(c['y'],len(c['x'])))
np.testing.assert_allclose(surface.max(axis=1),d['potts_peak'][idx])
fig,(left,right) = plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
extent = [idx[0]-.5,idx[-1]+.5]*2
im = left.imshow(surface[:,idx],extent=extent,origin='lower',cmap='viridis',aspect='auto')
fig.colorbar(im,ax=left,label='脉压幅度')
left.set(xlabel='脉压输出滞后 ℓ',ylabel='模板拟合起点 k',title='−6 dB   ·   真实时延附近的脉压矩阵')
for start,name,color in [(k,'峰值赢家','#c44316'),(t,'真窗拟合','#008065'),(r,'正则赢家','#3558a1')]:
    left.scatter(start,d['potts_lag'][start],s=72,facecolors='none',edgecolors='white')
    right.plot(idx,surface[start-idx[0],idx],label=f'{name} k={start}',color=color)
right.plot(idx,d['oracle'][idx],ls='--',color='#635870',label='已知真实序列')
right.set(xlabel='脉压输出滞后 ℓ',ylabel='脉压幅度',title='同一接收记录，四条参考模板',xlim=(idx[0],idx[-1]))
right.legend(frameon=False,fontsize=9,ncol=2,loc='upper center')
right.set_ylim(0,240)
right.grid(alpha=.2)
fig.get_layout_engine().set(wspace=.12)
fig.savefig(OUT/'matrix.png',dpi=160)
