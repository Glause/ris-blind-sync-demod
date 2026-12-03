import numpy as np
from common import *
from recv import noise_var, v_screen_polish
import hmm
from eval_hmm import P
M=320
for s in range(12):
    c=case(DEV_SEED0+500+s,-2,True); y,x,k0=c['y'],c['x'],c['k0']
    W=build_sliding_matrix(y,M).T*np.conj(x)[None,:]/np.sqrt(noise_var(y))
    g=hmm.init_gain(W); ll,_=hmm.forward_backward(W,g,P,need_post=False)
    idx=np.arange(k0-3,k0+4)
    g2,ll2,_=hmm.em_gain(W[idx],g[idx],P,6)
    kp,_,_,_=v_screen_polish(y,x,3.)
    print(s,'rank k0 in screen',int((ll>ll[k0]).sum()),'EM LL around k0 (rel):',np.round(ll2-ll2[3],1),'|g|',np.round(abs(g2[3]),2),'potts err',kp-k0)
