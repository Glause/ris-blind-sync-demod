import os, numpy as np
from common import *
from recv import v_screen_polish
NS=int(os.environ.get('NS','30'))
for fmod,hold in ((2e6,10),(1e6,20),(0.5e6,40)):
  for snr in (-6,-4,-2):
    row=[]
    for beta in (3.,5.,7.):
      r=[]
      for s in range(NS):
        c=case(DEV_SEED0+500+s,snr,True,fmod)
        k,m,_,_=v_screen_polish(c['y'],c['x'],beta)
        r.append((k==c['k0'],acc(m,c['m_true'])))
      r=np.array(r,float); row.append(f'b={beta:.0f}: hit {100*r[:,0].mean():5.1f} acc {r[:,1].mean():5.1f}')
    print(f'hold {hold} snr {snr}: '+' | '.join(row),flush=True)
