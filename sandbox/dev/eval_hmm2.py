import os, time, numpy as np
from common import *
from recv import noise_var
import hmm
M=320; NS=int(os.environ.get('NS','30')); P=0.75/float(os.environ.get('HP','20'))
def rx(y,x,mode,T=16,em=4):
    t0=time.perf_counter()
    W=build_sliding_matrix(y,M).T*np.conj(x)[None,:]/np.sqrt(noise_var(y))
    if mode=='grid': ll,g=hmm.screen_phase_grid(W,P,4)
    else:
        g=hmm.init_gain(W); ll,_=hmm.forward_backward(W,g,P,need_post=False)
    t1=time.perf_counter()
    top=np.argsort(ll)[::-1][:T]
    g2,ll2,post=hmm.em_gain(W[top],g[top],P,em)
    b=int(np.argmax(ll2))
    return int(top[b]),Q[np.argmax(post[b],1)],t1-t0,time.perf_counter()-t0
for fmod,hold in ((2e6,10),(1e6,20),(0.5e6,40)):
  for snr in (-6,-4,-2):
    out=[]
    for s in range(NS):
      c=case(DEV_SEED0+500+s,snr,True,fmod)
      k,m,ts,tt=rx(c['y'],c['x'],'grid')
      out.append((k==c['k0'],abs(k-c['k0']),acc(m,c['m_true']),ts,tt))
    a=np.array(out,float)
    print(f'hold {hold} snr {snr}: grid-HMM hit {100*a[:,0].mean():5.1f} MAE {a[:,1].mean():5.2f} acc {a[:,2].mean():5.1f}  screen {1e3*a[:,3].mean():.0f}ms total {1e3*a[:,4].mean():.0f}ms',flush=True)
