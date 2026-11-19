"""Controlled centre-supervision comparison on the original record partition."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from ..learning.cnn import CNN1D
from ..provenance import environment, sha256
from .taes_extension import ROOT, PROTOCOL_PATH, OUT


def run(mode):
    started=perf_counter()
    protocol=json.loads(PROTOCOL_PATH.read_text())['cnn_ablation']
    torch.set_num_threads(1); torch.manual_seed(0); np.random.seed(0)
    torch.use_deterministic_algorithms(True)
    source=ROOT/'checkpoints/cnn_record_split_seed0_training/dataset.npz'
    with np.load(source) as data:
        features,labels=data['features'],data['labels']
        train_ids,val_ids=data['train_record_ids'],data['validation_record_ids']
    selected=[0,0] if mode=='raw' else [1,1] if mode=='mathematical' else [0,1]
    train_x=features[train_ids][:,selected].reshape(-1,2,321)
    train_y=labels[train_ids][:,selected].reshape(-1)
    val_x=features[val_ids].reshape(-1,2,321); val_y=labels[val_ids].reshape(-1)
    train_loader=DataLoader(TensorDataset(torch.from_numpy(train_x),torch.from_numpy(train_y)),batch_size=64,shuffle=True)
    val_loader=DataLoader(TensorDataset(torch.from_numpy(val_x),torch.from_numpy(val_y)),batch_size=256)
    model=CNN1D(); optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    criterion=nn.CrossEntropyLoss(); best=-1.; history=[]
    folder=ROOT/f'checkpoints/centre_ablation_{mode}'; folder.mkdir(parents=True,exist_ok=True)
    provenance=environment()
    for epoch in range(15):
        model.train(); total=0.
        for x,y in train_loader:
            optimizer.zero_grad(set_to_none=True); loss=criterion(model(x),y)
            loss.backward(); optimizer.step(); total+=loss.item()*len(y)
        model.eval(); predictions=[]
        with torch.inference_mode():
            for x,_ in val_loader:
                predictions.append(model(x).argmax(1).numpy())
        pred=np.concatenate(predictions).reshape(-1,2); truth=labels[val_ids]
        acc=float(np.mean(pred==truth))
        row={'epoch':epoch+1,'training_loss':total/len(train_y),'validation_accuracy':acc,
             'validation_offset_mae':float(np.mean(abs(pred-truth))),
             'validation_math_accuracy':float(np.mean(pred[:,1]==truth[:,1]))}
        history.append(row); print(mode,json.dumps(row),flush=True)
        if acc>best:
            best=acc; selected_epoch=epoch+1
            best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            np.savez_compressed(folder/'validation.npz',record_ids=val_ids,prediction=pred,label=truth)
    checkpoint=folder/'best.pth'; torch.save(best_state,checkpoint)
    if mode=='mixture':
        old=torch.load(ROOT/'checkpoints/cnn_record_split_seed0.pth',weights_only=True,map_location='cpu')
        assert all(torch.equal(old[key],value) for key,value in best_state.items()),'Mixture training must exactly reproduce the frozen checkpoint tensors'
    summary={'mode':mode,'provenance':provenance,'protocol':protocol,'protocol_sha256':sha256(PROTOCOL_PATH),
             'source_dataset_sha256':sha256(source),'training_record_ids':train_ids.tolist(),
             'validation_record_ids':val_ids.tolist(),'training_view_indices':selected,
             'checkpoint_sha256':sha256(checkpoint),'best_epoch':selected_epoch,
             'best_validation_accuracy':best,'history':history,'elapsed_seconds':perf_counter()-started}
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('saved',checkpoint,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('mode',choices=('raw','mathematical','mixture'))
    run(parser.parse_args().mode)
