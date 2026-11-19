"""Fixed record split, three independent initializations and phase controls."""
import argparse,json,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from ris_blind_sync.learning.cnn import CNN1D
from ris_blind_sync.learning.features import build_iq_context
from ris_blind_sync.learning.train import split_record_indices
from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse,expp_1d,m_sign_init
from .engine import solve
from .run import ROOT,HERE,OUT,P,case,write,sha

SELECTED=None
def initialize(selected):
    global SELECTED
    SELECTED=selected
def views(item):
    snr,seed,phase=item;c=case(snr,seed,phase);y,x=c['y'],c['x'];Y=build_sliding_matrix(y,len(x));k=stci_coarse(Y,x)
    _,raw=expp_1d(Y,x,m_sign_init(Y[:,k],x),k,len(x)//2,30)
    _,delay,score=SELECTED.split('__');result=solve(y,x,delay,score,trace=False)
    centers=[raw,result['k']];labels=[int(np.clip(c['k_true']-z,-8,8))+8 for z in centers]
    return np.stack([build_iq_context(y,x,z) for z in centers]),labels,dict(seed=seed,snr=snr,phase=phase,centers=centers,k_true=c['k_true'])

def prepare():
    selected=json.loads((OUT/'validation_selection.json').read_text())['selected']
    folder=OUT/'cnn_datasets';folder.mkdir(exist_ok=False)
    for phase in P['phase_conditions']:
        jobs=[(snr,20000+i*600+j,phase) for i,snr in enumerate([-4,-2,0,2]) for j in range(600)]
        with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(selected,)) as pool:rs=list(pool.map(views,jobs,chunksize=1))
        train,val=split_record_indices(2400,0)
        with (folder/f'{phase}.npz').open('xb') as f:np.savez_compressed(f,features=np.stack([r[0] for r in rs]),labels=np.array([r[1] for r in rs]),train_ids=train,val_ids=val)
        write(folder/f'{phase}.records.json',[r[2] for r in rs]);print('dataset prepared',phase,flush=True)

def train():
    folder=OUT/'cnn_training';folder.mkdir(exist_ok=False)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    device=torch.device('cuda:1' if torch.cuda.is_available() and torch.cuda.device_count()>1 else 'cuda:0' if torch.cuda.is_available() else 'cpu')
    for phase in P['phase_conditions']:
        with np.load(OUT/f'cnn_datasets/{phase}.npz') as a:f=a['features'];labels=a['labels'];tr=a['train_ids'];va=a['val_ids']
        for seed in [0,1,2]:
            name=phase+f'_init{seed}';run=folder/name;run.mkdir(exist_ok=False)
            torch.manual_seed(seed);np.random.seed(seed)
            ds=TensorDataset(torch.from_numpy(f[tr].reshape(-1,2,321)),torch.from_numpy(labels[tr].reshape(-1)))
            dl=DataLoader(ds,batch_size=64,shuffle=True);vl=DataLoader(TensorDataset(torch.from_numpy(f[va].reshape(-1,2,321)),torch.from_numpy(labels[va].reshape(-1))),batch_size=256)
            model=CNN1D().to(device)
            # Input 321 -> pool2 ->160 -> pool2 ->80. AdaptiveMaxPool(16)
            # is exactly nonoverlapping MaxPool(kernel=5,stride=5), including
            # first-index ties; the latter has a deterministic CUDA backward.
            model.conv[-1]=nn.MaxPool1d(5,stride=5)
            opt=torch.optim.Adam(model.parameters(),lr=.001);best=-1.;best_epoch=None;best_state=None;history=[]
            with (run/'epochs.jsonl').open('x') as log:
                for epoch in range(15):
                    model.train();total=0.
                    for x,y in dl:
                        x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(x),y);loss.backward();opt.step();total+=loss.item()*len(y)
                    model.eval();pred=[]
                    with torch.inference_mode():
                        for x,_ in vl:pred.append(model(x.to(device)).argmax(1).cpu().numpy())
                    p=np.concatenate(pred);acc=float(np.mean(p==labels[va].reshape(-1)))
                    row=dict(epoch=epoch+1,loss=total/len(ds),validation_accuracy=acc);history.append(row);log.write(json.dumps(row)+'\n')
                    if acc>best:best=acc;best_epoch=epoch+1;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                torch.save(best_state,run/'checkpoint.pth')
            write(run/'summary.json',dict(initialization_seed=seed,split_seed=0,train_record_ids=tr.tolist(),validation_record_ids=va.tolist(),best_epoch=best_epoch,best_validation_accuracy=best,
                epochs=15,device=str(device),pooling='exact fixed-80-input equivalent MaxPool5 for deterministic CUDA backward',dataset_sha256=sha(OUT/f'cnn_datasets/{phase}.npz'),checkpoint_sha256=sha(run/'checkpoint.pth'),history=history))
            print('CNN trained',name,best,best_epoch,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('task',choices=['prepare','train']);a=ap.parse_args();prepare() if a.task=='prepare' else train()
